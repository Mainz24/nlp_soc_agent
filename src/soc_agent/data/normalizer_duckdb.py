"""DuckDB SQL transformations for schema evolution, typing, and ATT&CK weak-label enrichment.

Implements R09 & R02.1:
- Adds ``recording_id`` (Mordor recording ID or relative ``.evtx`` path in ``EVTX-ATTACK-SAMPLES``).
- Extracts ``label_technique`` in strict 3-tier priority order:
  (1) Event field (``label_technique`` / ``mitre_attack_technique`` / ``technique`` / ``technique_id``),
  (2) Mordor YAML metadata (``attack_mappings``),
  (3) ``EVTX-ATTACK-SAMPLES`` folder structure and filename.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union, cast

import duckdb
import pyarrow as pa
import yaml

try:
    from duckdb.func import ARROW
except ImportError:
    try:
        from duckdb.functional import ARROW  # type: ignore[no-redef]
    except ImportError:
        ARROW = "arrow"  # type: ignore[assignment]

from soc_agent.labeling.tactic_mapper import normalize_tactic_name

logger = logging.getLogger("nlp_soc.normalizer_duckdb")

SOC_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "nlp-soc-agent")

DEFAULT_LABEL_MAP: Dict[str, Dict[str, str]] = {
    "T1059.001": {"tactic": "T01", "name": "PowerShell"},
    "T1059": {"tactic": "T01", "name": "Command and Scripting Interpreter"},
    "T1053.005": {"tactic": "T02", "name": "Scheduled Task"},
    "T1053": {"tactic": "T02", "name": "Scheduled Task/Job"},
    "T1543.003": {"tactic": "T03", "name": "Windows Service"},
    "T1078": {"tactic": "T05", "name": "Valid Accounts"},
    "T1003": {"tactic": "T06", "name": "OS Credential Dumping"},
    "T1003.001": {"tactic": "T06", "name": "LSASS Memory"},
    "T1082": {"tactic": "T07", "name": "System Information Discovery"},
    "T1016": {"tactic": "T07", "name": "System Network Configuration Discovery"},
    "T1049": {"tactic": "T07", "name": "System Network Connections Discovery"},
    "T1021.001": {"tactic": "T08", "name": "Remote Desktop Protocol"},
    "T1041": {"tactic": "T10", "name": "Exfiltration Over C2 Channel"},
    "T1486": {"tactic": "T14", "name": "Data Encrypted for Impact"},
}

_TECHNIQUE_ID_RE = re.compile(r"(?<![A-Za-z0-9])(T\d{4}(?:[._]\d{3})?)(?![0-9])", re.IGNORECASE)

_EVTX_KEYWORD_TO_TECHNIQUE: Tuple[Tuple[str, str], ...] = (
    ("dcsync", "T1003.006"),
    ("lsass", "T1003.001"),
    ("mimikatz", "T1003.001"),
    ("kerberoast", "T1558.003"),
    ("powershell", "T1059.001"),
    ("pwsh", "T1059.001"),
    ("psexec", "T1021.002"),
    ("rdp", "T1021.001"),
    ("tsclient", "T1021.001"),
    ("wmi", "T1047"),
    ("schtask", "T1053.005"),
    ("scheduled_task", "T1053.005"),
    ("rundll32", "T1218.011"),
    ("regsvr32", "T1218.010"),
    ("mshta", "T1218.005"),
    ("certutil", "T1140"),
    ("bitsadmin", "T1197"),
    ("vssadmin", "T1490"),
    ("wbadmin", "T1490"),
    ("wevtutil", "T1070.001"),
    ("clear_log", "T1070.001"),
    ("eventlog_clear", "T1070.001"),
    ("amsi", "T1562.001"),
    ("defender", "T1562.001"),
    ("inject", "T1055"),
    ("hollow", "T1055"),
    ("runkey", "T1547.001"),
    ("autorun", "T1547.001"),
    ("uac", "T1548.002"),
    ("service", "T1543.003"),
    ("whoami", "T1033"),
)

_TACTIC_FALLBACK_TECHNIQUE: Dict[str, str] = {
    "reconnaissance": "T1592",
    "resource-development": "T1583",
    "initial-access": "T1190",
    "execution": "T1059",
    "persistence": "T1547",
    "privilege-escalation": "T1548",
    "defense-evasion": "T1055",
    "credential-access": "T1003",
    "discovery": "T1082",
    "lateral-movement": "T1021",
    "collection": "T1560",
    "command-and-control": "T1071",
    "exfiltration": "T1041",
    "impact": "T1486",
}


def _canonicalize_technique_id(raw_tech: Optional[str]) -> Optional[str]:
    """Normalize ``T1059_001`` or ``t1059.001`` into canonical ``T1059.001``."""
    if not raw_tech:
        return None
    cleaned = raw_tech.strip().upper().replace("_", ".")
    match = _TECHNIQUE_ID_RE.search(cleaned)
    if match:
        return match.group(1).upper().replace("_", ".")
    return None


def parse_mordor_yaml(yaml_path: Union[str, Path]) -> Dict[str, Any]:
    """Parse an OTRF Security-Datasets (Mordor) YAML metadata file (R02.1).

    Extracts ``recording_id`` (from ``id`` or filename stem), normalized
    ``attack_mappings`` (combining ``technique`` + ``sub-technique`` and mapping
    TA IDs / tactic names), and referenced data file stems from ``files``.
    """
    p = Path(yaml_path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {
            "recording_id": p.stem,
            "technique": None,
            "tactic": None,
            "mappings": [],
            "file_stems": [p.stem.lower()],
        }

    recording_id = str(raw.get("id") or p.stem).strip()

    # Check if YAML path itself sits in a tactic directory (e.g. .../credential_access/host/...)
    folder_tactic: Optional[str] = None
    for part in reversed(p.parent.parts):
        cand = normalize_tactic_name(part)
        if cand is not None:
            folder_tactic = cand
            break

    raw_mappings = raw.get("attack_mappings") or []
    if isinstance(raw_mappings, dict):
        raw_mappings = [raw_mappings]

    parsed_mappings: List[Dict[str, Optional[str]]] = []
    for entry in raw_mappings:
        if not isinstance(entry, dict):
            continue
        base_tech = str(entry.get("technique") or "").strip().upper()
        sub_tech = entry.get("sub-technique")
        if sub_tech is None:
            sub_tech = entry.get("sub_technique")

        full_tech: Optional[str] = None
        if base_tech:
            if sub_tech is not None and str(sub_tech).strip() and str(sub_tech).strip().lower() != "none":
                sub_str = str(sub_tech).strip().upper().lstrip(".")
                if sub_str.startswith("T"):
                    full_tech = _canonicalize_technique_id(sub_str) or sub_str
                elif "." in base_tech:
                    full_tech = _canonicalize_technique_id(base_tech) or base_tech
                else:
                    if sub_str.isdigit():
                        sub_str = sub_str.zfill(3)
                    full_tech = f"{base_tech}.{sub_str}"
            else:
                full_tech = _canonicalize_technique_id(base_tech) or base_tech

        raw_tactics = entry.get("tactics")
        if raw_tactics is None and entry.get("tactic") is not None:
            raw_tactics = [entry.get("tactic")]
        elif isinstance(raw_tactics, str):
            raw_tactics = [raw_tactics]

        entry_tactic: Optional[str] = None
        if isinstance(raw_tactics, list):
            for t_item in raw_tactics:
                norm_t = normalize_tactic_name(str(t_item))
                if norm_t is not None:
                    entry_tactic = norm_t
                    break

        if full_tech or entry_tactic:
            parsed_mappings.append(
                {
                    "technique": full_tech,
                    "tactic": entry_tactic or folder_tactic,
                }
            )

    chosen_tech: Optional[str] = None
    chosen_tactic: Optional[str] = folder_tactic
    if parsed_mappings:
        # Prefer mapping matching the YAML's folder tactic when multiple mappings exist
        matched = (
            [m for m in parsed_mappings if m["tactic"] == folder_tactic and m["technique"]]
            if folder_tactic
            else []
        )
        primary = matched[0] if matched else parsed_mappings[0]
        chosen_tech = primary["technique"]
        chosen_tactic = primary["tactic"] or folder_tactic

    file_stems: List[str] = [p.stem.lower()]
    if recording_id:
        file_stems.append(recording_id.lower())
    files_section = raw.get("files") or []
    if isinstance(files_section, list):
        for f_entry in files_section:
            if isinstance(f_entry, dict):
                for key in ("link", "path", "file", "name"):
                    val = f_entry.get(key)
                    if isinstance(val, str) and val.strip():
                        fname = Path(val.strip().replace("\\", "/")).name
                        # Strip multi-part extensions like .json.zip or .tar.gz
                        stem_clean = re.sub(
                            r"\.(?:zip|tar\.gz|tgz|gz|json|ndjson|parquet|pq|evtx)+$",
                            "",
                            fname,
                            flags=re.IGNORECASE,
                        )
                        if stem_clean:
                            file_stems.append(stem_clean.lower())

    return {
        "recording_id": recording_id,
        "technique": chosen_tech,
        "tactic": chosen_tactic,
        "mappings": parsed_mappings,
        "file_stems": sorted(set(file_stems)),
    }


def extract_evtx_path_metadata(
    path_or_rel: Union[str, Path],
    root_dir: Optional[Union[str, Path]] = None,
    preserve_evtx_suffix: bool = False,
) -> Dict[str, Optional[str]]:
    """Extract ``recording_id``, ``technique``, and ``tactic`` from an EVTX-ATTACK-SAMPLES path."""
    raw_str = str(path_or_rel).strip().replace("\\", "/")
    if not raw_str:
        return {"recording_id": None, "technique": None, "tactic": None}

    p = Path(raw_str)
    rel_posix = p.as_posix()

    # Strip up to EVTX-ATTACK-SAMPLES/ when present
    lower_parts = [part.lower() for part in p.parts]
    has_evtx_repo_marker = False
    for idx, part_low in enumerate(lower_parts):
        if "evtx-attack-samples" in part_low or "evtx_attack_samples" in part_low:
            has_evtx_repo_marker = True
            if idx + 1 < len(p.parts):
                rel_posix = Path(*p.parts[idx + 1 :]).as_posix()
            break
    else:
        if root_dir is not None:
            try:
                rel_posix = p.resolve().relative_to(Path(root_dir).resolve()).as_posix()
            except Exception:
                rel_posix = p.name

    if preserve_evtx_suffix and Path(rel_posix).suffix.lower() in (".parquet", ".pq", ".ndjson", ".json"):
        rel_posix = Path(rel_posix).with_suffix(".evtx").as_posix()

    rel_parts = Path(rel_posix).parts
    folder_tactic: Optional[str] = None
    # Inspect directory segments (excluding filename first, then filename stem only for technique)
    for seg in rel_parts[:-1]:
        norm_t = normalize_tactic_name(seg)
        if norm_t is not None:
            folder_tactic = norm_t
            break
    if folder_tactic is None:
        for seg in reversed(p.parts[:-1]):
            norm_t = normalize_tactic_name(seg)
            if norm_t is not None:
                folder_tactic = norm_t
                break

    # 1. Explicit Txxxx(.xxx) in filename or immediate parent folders
    technique: Optional[str] = None
    search_targets = [Path(rel_posix).name, rel_posix]
    for target_str in search_targets:
        match = _TECHNIQUE_ID_RE.search(target_str)
        if match:
            technique = match.group(1).upper().replace("_", ".")
            break

    # 2. Keyword heuristics ONLY when inside an EVTX-ATTACK-SAMPLES / ATT&CK tactic context or .evtx file
    is_evtx_context = (
        has_evtx_repo_marker
        or folder_tactic is not None
        or raw_str.lower().endswith(".evtx")
    )
    if technique is None and is_evtx_context:
        lower_rel = rel_posix.lower()
        for kw, mapped_tech in _EVTX_KEYWORD_TO_TECHNIQUE:
            if kw in lower_rel:
                technique = mapped_tech
                break

    # 3. Tactic folder fallback technique when inside a recognized tactic directory
    if technique is None and folder_tactic is not None:
        technique = _TACTIC_FALLBACK_TECHNIQUE.get(folder_tactic)

    recording_id: str
    if is_evtx_context and "/" in rel_posix:
        recording_id = rel_posix
    elif root_dir is not None and "/" in rel_posix:
        recording_id = rel_posix
    elif raw_str.lower().endswith(".evtx"):
        recording_id = rel_posix
    else:
        recording_id = p.stem

    return {
        "recording_id": recording_id,
        "technique": technique,
        "tactic": folder_tactic,
    }


def _discover_yaml_index(search_root: Path) -> List[Dict[str, Any]]:
    """Discover Mordor YAML files in ``search_root`` (and immediate parent if single file)."""
    yaml_paths: List[Path] = []
    if search_root.is_dir():
        yaml_paths.extend(sorted(search_root.rglob("*.yaml")))
        yaml_paths.extend(sorted(search_root.rglob("*.yml")))
    elif search_root.is_file():
        for ext in (".yaml", ".yml"):
            sibling = search_root.with_suffix(ext)
            if sibling.is_file():
                yaml_paths.append(sibling)
        for cand in sorted(search_root.parent.glob("*.yaml")) + sorted(
            search_root.parent.glob("*.yml")
        ):
            if cand not in yaml_paths:
                yaml_paths.append(cand)

    parsed_list: List[Dict[str, Any]] = []
    for yp in yaml_paths:
        try:
            meta = parse_mordor_yaml(yp)
            if meta.get("mappings") or "attack_mappings" in yp.read_text(encoding="utf-8"):
                meta["yaml_path"] = yp
                parsed_list.append(meta)
        except Exception as exc:
            logger.debug("Skipping non-Mordor YAML %s: %s", yp, exc)
    return parsed_list


def _match_yaml_for_data_file(
    data_file: Path,
    yaml_entries: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Match a telemetry data file against discovered Mordor YAML entries."""
    if not yaml_entries:
        return None

    clean_stem = re.sub(
        r"\.(?:json|ndjson|parquet|pq|evtx)+$",
        "",
        data_file.name,
        flags=re.IGNORECASE,
    ).lower()

    # 1. Exact stem / linked file match
    for entry in yaml_entries:
        stems = entry.get("file_stems") or []
        if clean_stem in stems or any(
            s and (clean_stem.startswith(s) or s.startswith(clean_stem))
            for s in stems
            if len(s) >= 6
        ):
            return entry

    # 2. Same-directory single Mordor YAML metadata file (e.g. recording.yaml + events.ndjson)
    same_dir = [
        entry
        for entry in yaml_entries
        if isinstance(entry.get("yaml_path"), Path)
        and entry["yaml_path"].parent.resolve() == data_file.parent.resolve()
    ]
    if len(same_dir) == 1:
        return same_dir[0]

    return None


def uuid5_soc(content: str) -> str:
    """Generates deterministic UUID v5 from normalized event content."""
    return str(uuid.uuid5(SOC_NAMESPACE, content or ""))


def uuid5_soc_arrow(col: pa.Array) -> pa.Array:
    """Arrow-vectorized UUID v5 computation for high-throughput batch execution."""
    out = [str(uuid.uuid5(SOC_NAMESPACE, v.as_py() or "")) for v in col]
    return pa.array(out, type=pa.string())


def _evtx_rec_arrow(col: pa.Array) -> pa.Array:
    out: List[Optional[str]] = []
    for v in col:
        s = v.as_py()
        if not s:
            out.append(None)
        else:
            out.append(extract_evtx_path_metadata(str(s))["recording_id"])
    return pa.array(out, type=pa.string())


def _evtx_tech_arrow(col: pa.Array) -> pa.Array:
    out: List[Optional[str]] = []
    for v in col:
        s = v.as_py()
        if not s:
            out.append(None)
        else:
            out.append(extract_evtx_path_metadata(str(s))["technique"])
    return pa.array(out, type=pa.string())


def _evtx_tactic_arrow(col: pa.Array) -> pa.Array:
    out: List[Optional[str]] = []
    for v in col:
        s = v.as_py()
        if not s:
            out.append(None)
        else:
            out.append(extract_evtx_path_metadata(str(s))["tactic"])
    return pa.array(out, type=pa.string())


def load_label_map(label_map_path: Optional[Union[str, Path]] = None) -> Dict[str, Dict[str, str]]:
    """Loads ATT&CK technique-to-tactic mapping from JSON file or default map."""
    candidates: List[Path] = []
    if label_map_path:
        candidates.append(Path(label_map_path))
    candidates.extend(
        [
            Path("tests/fixtures/label_map.json"),
            Path("configs/data/label_map.json"),
        ]
    )

    for p in candidates:
        if p.is_file():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # Distinguish technique enrichment dicts from classification label2id maps
                if isinstance(data, dict) and "label2id" not in data:
                    first_val = next(iter(data.values()), None)
                    if first_val is None or isinstance(first_val, dict):
                        logger.info("Loaded label map from %s (%d entries)", p, len(data))
                        return cast(Dict[str, Dict[str, str]], data)
            except Exception as e:
                logger.warning("Failed to load label map from %s: %s", p, e)

    logger.info("Using embedded default label map (%d entries)", len(DEFAULT_LABEL_MAP))
    return DEFAULT_LABEL_MAP.copy()


class DuckDBNormalizer:
    """In-process DuckDB engine executing SQL transformations for telemetry normalization."""

    def __init__(
        self,
        label_map: Optional[Dict[str, Dict[str, str]]] = None,
        memory_limit_mb: float = 500.0,
    ) -> None:
        self.memory_limit_mb = memory_limit_mb
        self.con = duckdb.connect(":memory:")
        self.con.execute(f"SET max_memory = '{int(memory_limit_mb)}MB'")
        self.con.execute("SET enable_progress_bar = false")
        self.con.execute("SET threads = 2")
        self.con.create_function("uuid5_soc", uuid5_soc_arrow, ["VARCHAR"], "VARCHAR", type=ARROW)
        self.con.create_function("evtx_rec_udf", _evtx_rec_arrow, ["VARCHAR"], "VARCHAR", type=ARROW)
        self.con.create_function("evtx_tech_udf", _evtx_tech_arrow, ["VARCHAR"], "VARCHAR", type=ARROW)
        self.con.create_function("evtx_tactic_udf", _evtx_tactic_arrow, ["VARCHAR"], "VARCHAR", type=ARROW)

        self.label_map = label_map if label_map is not None else load_label_map()
        self._init_label_map_table()

    def _init_label_map_table(self) -> None:
        """Registers label_map table in DuckDB for relational ATT&CK enrichment."""
        self.con.execute(
            """
            CREATE OR REPLACE TABLE label_map (
                technique VARCHAR PRIMARY KEY,
                tactic VARCHAR,
                name VARCHAR
            )
            """
        )
        records = [
            (tech, info.get("tactic", ""), info.get("name", ""))
            for tech, info in self.label_map.items()
            if isinstance(info, dict)
        ]
        if records:
            self.con.executemany(
                "INSERT INTO label_map VALUES (?, ?, ?)",
                records,
            )

    def _register_file_metadata(
        self,
        data_files: List[Path],
        root_dir: Optional[Path] = None,
        original_evtx_map: Optional[Dict[str, Path]] = None,
    ) -> None:
        """Register per-file Mordor YAML & EVTX path weak-label metadata in DuckDB."""
        self.con.execute(
            """
            CREATE OR REPLACE TABLE file_weak_meta (
                source_file_norm VARCHAR PRIMARY KEY,
                recording_id VARCHAR,
                yaml_technique VARCHAR,
                yaml_tactic VARCHAR,
                evtx_technique VARCHAR,
                evtx_tactic VARCHAR
            )
            """
        )
        search_root = root_dir if root_dir is not None else (data_files[0] if data_files else None)
        yaml_entries = _discover_yaml_index(search_root) if search_root is not None else []

        rows: List[Tuple[str, Optional[str], Optional[str], Optional[str], Optional[str], Optional[str]]] = []
        for df_path in data_files:
            norm_key = df_path.resolve().as_posix()
            raw_posix_key = df_path.as_posix()
            orig_evtx = (original_evtx_map or {}).get(norm_key)

            yaml_hit = _match_yaml_for_data_file(df_path, yaml_entries)
            evtx_target = orig_evtx if orig_evtx is not None else df_path
            evtx_meta = extract_evtx_path_metadata(
                evtx_target,
                root_dir=root_dir,
                preserve_evtx_suffix=(orig_evtx is not None),
            )

            rec_id = (
                yaml_hit["recording_id"]
                if yaml_hit and yaml_hit.get("recording_id")
                else (evtx_meta["recording_id"] or df_path.stem)
            )
            yaml_tech = yaml_hit["technique"] if yaml_hit else None
            yaml_tactic = yaml_hit["tactic"] if yaml_hit else None
            evtx_tech = evtx_meta["technique"]
            evtx_tactic = evtx_meta["tactic"]

            rows.append((norm_key, rec_id, yaml_tech, yaml_tactic, evtx_tech, evtx_tactic))
            if raw_posix_key != norm_key:
                rows.append((raw_posix_key, rec_id, yaml_tech, yaml_tactic, evtx_tech, evtx_tactic))

        if rows:
            self.con.executemany(
                "INSERT OR REPLACE INTO file_weak_meta VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )

    def _build_sql(
        self,
        input_source: Union[str, Path, pa.Table],
        chunk_limit: Optional[int] = None,
    ) -> str:
        """Constructs sanitized DuckDB SQL query with schema detection and 3-tier weak labeling."""
        has_source_filename_col = False
        default_recording_literal = "'in_memory_table'"

        if isinstance(input_source, pa.Table):
            self.con.register("input_arrow_table", input_source)
            read_expr = "input_arrow_table"
            self._register_file_metadata([])
        else:
            path_obj = Path(input_source)
            if not path_obj.exists():
                raise FileNotFoundError(f"Input source path does not exist: {path_obj}")

            data_files: List[Path] = []
            original_evtx_map: Dict[str, Path] = {}
            root_for_meta: Optional[Path] = None

            if path_obj.is_dir():
                root_for_meta = path_obj
                parquets = sorted(path_obj.rglob("*.parquet")) + sorted(path_obj.rglob("*.pq"))
                ndjsons = sorted(path_obj.rglob("*.ndjson")) + [
                    p
                    for p in sorted(path_obj.rglob("*.json"))
                    if p.name != "dataset-metadata.json"
                    and "metadata" not in p.parts
                ]
                evtxs = sorted(path_obj.rglob("*.evtx"))

                if parquets:
                    data_files = parquets
                    file_list_sql = ", ".join(
                        "'" + p.resolve().as_posix().replace("'", "''") + "'" for p in data_files
                    )
                    read_expr = (
                        f"read_parquet([{file_list_sql}], union_by_name=true, filename='_duckdb_src_file')"
                    )
                    has_source_filename_col = True
                elif ndjsons:
                    data_files = ndjsons
                    file_list_sql = ", ".join(
                        "'" + p.resolve().as_posix().replace("'", "''") + "'" for p in data_files
                    )
                    read_expr = (
                        f"read_json_auto([{file_list_sql}], union_by_name=true, filename='_duckdb_src_file')"
                    )
                    has_source_filename_col = True
                elif evtxs:
                    raise ValueError(
                        f"Directory {path_obj} contains raw binary EVTX files ({len(evtxs)} files). "
                        "Direct raw binary EVTX parsing is not natively supported by DuckDB. "
                        "Please provide converted Parquet or NDJSON extracts (e.g. evtx_attack_samples.parquet)."
                    )
                else:
                    raise FileNotFoundError(
                        f"No parquet or ndjson files found in directory {path_obj}"
                    )
            elif path_obj.suffix.lower() in (".parquet", ".pq"):
                data_files = [path_obj]
                safe_path = path_obj.resolve().as_posix().replace("'", "''")
                read_expr = f"read_parquet('{safe_path}', filename='_duckdb_src_file')"
                has_source_filename_col = True
            elif path_obj.suffix.lower() in (".ndjson", ".json"):
                data_files = [path_obj]
                safe_path = path_obj.resolve().as_posix().replace("'", "''")
                read_expr = f"read_json_auto('{safe_path}', filename='_duckdb_src_file')"
                has_source_filename_col = True
            elif path_obj.suffix.lower() == ".evtx":
                fallback_candidates = [
                    path_obj.with_suffix(".parquet"),
                    path_obj.with_suffix(".ndjson"),
                    path_obj.with_suffix(".json"),
                ]
                chosen_fb = next((fb for fb in fallback_candidates if fb.exists()), None)
                if chosen_fb is not None:
                    logger.info("Using converted extract fallback for EVTX file: %s", chosen_fb)
                    data_files = [chosen_fb]
                    original_evtx_map[chosen_fb.resolve().as_posix()] = path_obj
                    safe_path = chosen_fb.resolve().as_posix().replace("'", "''")
                    if chosen_fb.suffix.lower() == ".parquet":
                        read_expr = f"read_parquet('{safe_path}', filename='_duckdb_src_file')"
                    else:
                        read_expr = f"read_json_auto('{safe_path}', filename='_duckdb_src_file')"
                    has_source_filename_col = True
                else:
                    raise ValueError(
                        f"Direct raw binary EVTX parsing is not natively supported for '{path_obj}'. "
                        "Please provide a converted Parquet or NDJSON extract (e.g. evtx_attack_samples.parquet)."
                    )
            else:
                data_files = [path_obj]
                safe_path = path_obj.resolve().as_posix().replace("'", "''")
                read_expr = f"read_json_auto('{safe_path}', filename='_duckdb_src_file')"
                has_source_filename_col = True

            self._register_file_metadata(
                data_files=data_files,
                root_dir=root_for_meta,
                original_evtx_map=original_evtx_map,
            )
            default_rec = path_obj.stem.replace("'", "''")
            default_recording_literal = f"'{default_rec}'"

        # Inspect schema dynamically
        desc = self.con.execute(f"DESCRIBE SELECT * FROM {read_expr} LIMIT 0").fetchall()
        cols = {row[0]: row[1].upper() for row in desc}
        has_event_data_struct = "@event_data" in cols and "STRUCT" in cols["@event_data"]
        has_eventdata_struct = "EventData" in cols and "STRUCT" in cols["EventData"]

        event_data_keys_present: set[str] = set()
        if has_event_data_struct:
            event_data_keys_present = {
                k.lower() for k in re.findall(r"\"?(\w+)\"?\s+\w+", cols["@event_data"])
            }

        eventdata_keys_present: set[str] = set()
        if has_eventdata_struct:
            eventdata_keys_present = {
                k.lower() for k in re.findall(r"\"?(\w+)\"?\s+\w+", cols["EventData"])
            }

        def has_any_field(field_candidates: List[str], event_data_keys: List[str]) -> bool:
            if any(col in cols for col in field_candidates):
                return True
            if has_event_data_struct and any(
                edk.lower() in event_data_keys_present for edk in event_data_keys
            ):
                return True
            if has_eventdata_struct and any(
                edk.lower() in eventdata_keys_present for edk in event_data_keys
            ):
                return True
            return False

        def field_expr(
            field_candidates: List[str],
            event_data_keys: List[str],
            default: str = "NULL",
        ) -> str:
            sub_exprs = []
            for col in field_candidates:
                if col in cols:
                    sub_exprs.append(f'NULLIF(TRIM(CAST("{col}" AS VARCHAR)), \'\')')
            if has_event_data_struct:
                for edk in event_data_keys:
                    if edk.lower() in event_data_keys_present:
                        sub_exprs.append(
                            f'NULLIF(TRIM(CAST("@event_data"[\'{edk}\'] AS VARCHAR)), \'\')'
                        )
            if has_eventdata_struct:
                for edk in event_data_keys:
                    if edk.lower() in eventdata_keys_present:
                        sub_exprs.append(
                            f'NULLIF(TRIM(CAST("EventData"[\'{edk}\'] AS VARCHAR)), \'\')'
                        )
            if not sub_exprs:
                return default
            return f"COALESCE({', '.join(sub_exprs)}, {default})"

        ts_source = field_expr(
            ["ts", "@timestamp", "TimeCreated", "UtcTime", "timestamp"],
            ["TimeCreated", "UtcTime"],
            default="'1970-01-01 00:00:00'",
        )
        host_source = field_expr(
            ["host", "Computer", "Hostname", "SourceHostname"],
            ["SourceHostname", "Computer"],
            default="''",
        )
        image_source = field_expr(
            ["image", "Image", "process_image", "NewProcessName"],
            ["Image", "NewProcessName"],
            default="''",
        )
        cmdline_source = field_expr(
            ["cmdline", "CommandLine", "command_line"],
            ["CommandLine"],
            default="''",
        )
        parent_image_source = field_expr(
            ["parent_image", "ParentImage", "parent_process_image", "ParentProcessName"],
            ["ParentImage", "ParentProcessName"],
            default="''",
        )
        hashes_source = field_expr(
            ["hashes", "Hashes", "hashes_raw"],
            ["Hashes"],
            default="NULL",
        )
        src_ip_source = field_expr(
            ["src_ip", "SourceIp", "SourceIpAddress", "source_ip", "IpAddress"],
            ["SourceIp", "SourceIpAddress", "IpAddress"],
            default="NULL",
        )
        dst_ip_source = field_expr(
            ["dst_ip", "DestinationIp", "DestinationIpAddress", "destination_ip"],
            ["DestinationIp", "DestinationIpAddress"],
            default="NULL",
        )
        session_source = field_expr(
            ["session_id", "ProcessGuid", "SourceProcessGuid", "session"],
            ["ProcessGuid", "SourceProcessGuid"],
            default="NULL",
        )
        # Tier 1: Explicit event-level technique & tactic fields
        event_tech_source = field_expr(
            ["label_technique", "mitre_attack_technique", "technique", "technique_id"],
            ["mitre_attack_technique", "technique", "technique_id"],
            default="NULL",
        )
        event_tactic_source = field_expr(
            ["label_tactic", "mitre_attack_tactic", "tactic"],
            ["mitre_attack_tactic", "tactic"],
            default="NULL",
        )
        # Optional per-row recording / EVTX path fields
        row_rec_source = field_expr(
            ["recording_id"],
            ["recording_id"],
            default="NULL",
        )
        row_path_source = field_expr(
            ["evtx_path", "source_file", "file_path", "filepath", "source_path"],
            ["evtx_path", "source_file"],
            default="NULL",
        )

        # Optional telemetry context columns for informative EventID & benign process tree filtering
        has_event_code = has_any_field(
            ["EventID", "event_code", "EventCode", "winlog_event_id"],
            ["EventID", "EventCode"],
        )
        has_channel = has_any_field(
            ["Channel", "channel", "log_name"],
            ["Channel"],
        )
        has_parent_guid = has_any_field(
            ["ParentProcessGuid", "parent_process_guid"],
            ["ParentProcessGuid"],
        )

        extra_raw_selects: List[str] = []
        extra_enriched_selects: List[str] = []
        extra_final_selects: List[str] = []

        if has_event_code:
            ec_expr = field_expr(
                ["EventID", "event_code", "EventCode", "winlog_event_id"],
                ["EventID", "EventCode"],
                default="NULL",
            )
            extra_raw_selects.append(f"CAST({ec_expr} AS VARCHAR) AS event_code")
            extra_enriched_selects.append("r.event_code")
            extra_final_selects.append("event_code")

        if has_channel:
            ch_expr = field_expr(["Channel", "channel", "log_name"], ["Channel"], default="NULL")
            extra_raw_selects.append(f"CAST({ch_expr} AS VARCHAR) AS channel")
            extra_enriched_selects.append("r.channel")
            extra_final_selects.append("channel")

        if has_parent_guid:
            pg_expr = field_expr(
                ["ParentProcessGuid", "parent_process_guid"],
                ["ParentProcessGuid"],
                default="NULL",
            )
            extra_raw_selects.append(f"CAST({pg_expr} AS VARCHAR) AS parent_process_guid")
            extra_enriched_selects.append("r.parent_process_guid")
            extra_final_selects.append("parent_process_guid")

        src_file_expr = (
            "REPLACE(CAST(\"_duckdb_src_file\" AS VARCHAR), '\\\\', '/')"
            if has_source_filename_col and "_duckdb_src_file" in cols
            else "NULL"
        )

        extra_raw_sql = (",\n                " + ",\n                ".join(extra_raw_selects)) if extra_raw_selects else ""
        extra_enriched_sql = (",\n                " + ",\n                ".join(extra_enriched_selects)) if extra_enriched_selects else ""
        extra_final_sql = (",\n            " + ",\n            ".join(extra_final_selects)) if extra_final_selects else ""

        limit_clause = f"LIMIT {chunk_limit}" if chunk_limit else ""

        sql = f"""
        WITH raw_stage AS (
            SELECT
                try_cast({ts_source} AS TIMESTAMP) AS ts,
                LOWER(REPLACE(TRIM(CAST({host_source} AS VARCHAR)), '\\\\', '/')) AS host,
                LOWER(REPLACE(TRIM(CAST({image_source} AS VARCHAR)), '\\\\', '/')) AS image,
                TRIM(CAST({cmdline_source} AS VARCHAR)) AS cmdline,
                LOWER(REPLACE(TRIM(CAST({parent_image_source} AS VARCHAR)), '\\\\', '/')) AS parent_image,
                CAST({hashes_source} AS VARCHAR) AS hashes_raw,
                NULLIF(TRIM(CAST({src_ip_source} AS VARCHAR)), '') AS src_ip,
                NULLIF(TRIM(CAST({dst_ip_source} AS VARCHAR)), '') AS dst_ip,
                NULLIF(TRIM(CAST({session_source} AS VARCHAR)), '') AS session_raw,
                NULLIF(TRIM(CAST({event_tech_source} AS VARCHAR)), '') AS event_technique_raw,
                NULLIF(TRIM(CAST({event_tactic_source} AS VARCHAR)), '') AS event_tactic_raw,
                NULLIF(TRIM(CAST({row_rec_source} AS VARCHAR)), '') AS row_recording_id_raw,
                NULLIF(TRIM(CAST({row_path_source} AS VARCHAR)), '') AS row_evtx_path_raw,
                {src_file_expr} AS src_file_norm{extra_raw_sql}
            FROM {read_expr}
            {limit_clause}
        ),
        weak_stage AS (
            SELECT
                r.*,
                COALESCE(
                    r.row_recording_id_raw,
                    fm.recording_id,
                    evtx_rec_udf(r.row_evtx_path_raw),
                    {default_recording_literal}
                ) AS recording_id,
                -- R02.1 3-tier priority: (1) event field, (2) Mordor YAML, (3) EVTX path/filename
                COALESCE(
                    r.event_technique_raw,
                    fm.yaml_technique,
                    evtx_tech_udf(r.row_evtx_path_raw),
                    fm.evtx_technique
                ) AS label_technique_raw,
                COALESCE(
                    r.event_tactic_raw,
                    fm.yaml_tactic,
                    evtx_tactic_udf(r.row_evtx_path_raw),
                    fm.evtx_tactic
                ) AS label_tactic_raw
            FROM raw_stage r
            LEFT JOIN file_weak_meta fm ON r.src_file_norm = fm.source_file_norm
        ),
        enriched AS (
            SELECT
                r.ts,
                r.host,
                r.image,
                r.cmdline,
                r.parent_image,
                r.hashes_raw,
                r.src_ip,
                r.dst_ip,
                CASE
                    WHEN r.session_raw IS NOT NULL AND r.session_raw != '' THEN
                        CASE
                            WHEN r.session_raw LIKE CONCAT(r.host, '_%') THEN r.session_raw
                            ELSE CONCAT(r.host, '_', r.session_raw)
                        END
                    ELSE CONCAT(r.host, '_session_0')
                END AS session_id,
                COALESCE(r.label_technique_raw, lm.technique, lm_parent.technique) AS label_technique,
                COALESCE(r.label_tactic_raw, lm.tactic, lm_parent.tactic) AS label_tactic,
                r.recording_id,
                uuid5_soc(CONCAT(
                    r.host, '|',
                    r.image, '|',
                    r.cmdline, '|',
                    CAST(COALESCE(r.ts, '1970-01-01 00:00:00') AS VARCHAR)
                )) AS event_id{extra_enriched_sql}
            FROM weak_stage r
            LEFT JOIN label_map lm ON r.label_technique_raw = lm.technique
            LEFT JOIN label_map lm_parent ON (
                lm.technique IS NULL
                AND split_part(r.label_technique_raw, '.', 1) = lm_parent.technique
            )
        )
        SELECT
            event_id,
            ts,
            host,
            image,
            cmdline,
            parent_image,
            hashes_raw,
            src_ip,
            dst_ip,
            session_id,
            label_tactic,
            label_technique,
            recording_id{extra_final_sql}
        FROM enriched
        ORDER BY ts ASC, event_id ASC
        """
        return sql

    def extract_reader(
        self,
        input_source: Union[str, Path, pa.Table],
        batch_size: int = 50000,
        chunk_limit: Optional[int] = None,
    ) -> pa.RecordBatchReader:
        """Executes SQL transformations over input source and yields streaming Arrow RecordBatchReader."""
        sql = self._build_sql(input_source, chunk_limit=chunk_limit)
        logger.debug("Executing DuckDB normalization SQL stream:\n%s", sql)
        return self.con.execute(sql).to_arrow_reader(batch_size=batch_size)

    def extract_table(
        self,
        input_source: Union[str, Path, pa.Table],
        chunk_limit: Optional[int] = None,
        batch_size: int = 50000,
    ) -> pa.Table:
        """Executes SQL transformations over input source and yields Arrow Table."""
        reader = self.extract_reader(input_source, batch_size=batch_size, chunk_limit=chunk_limit)
        batches = list(reader)
        if batches:
            table = pa.Table.from_batches(batches, schema=reader.schema)
        else:
            table = pa.Table.from_batches([], schema=reader.schema)
        logger.info("DuckDB transformed %d events", table.num_rows)
        return table
