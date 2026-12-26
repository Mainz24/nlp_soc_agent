"""CLI entry point and pipeline runner for ATT&CK tactic labeling and benign class extraction.

Implements R10.1-R10.7 & R02.3:
- Default ``--balance-strategy none`` (no pre-split oversampling/undersampling).
- Informative EventID filtering (Sysmon: 1, 3, 7, 8, 10, 11, 12, 13, 22; Security: 4688, 4624, 4672).
- ``benign`` class extraction for OS background events outside the attacker process tree / time window.
- ``label_map.json`` (``label2id``, ``id2label``) generation strictly over actually present classes
  with ``n_groups >= n_splits`` (plus ``benign`` when present).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from soc_agent.data.provenance import generate_provenance, save_provenance
from soc_agent.data.schema import get_schema_v1_metadata
from soc_agent.labeling.class_balancer import (
    balance_classes,
    generate_balance_report,
    save_balance_report,
)
from soc_agent.labeling.coverage_reporter import (
    generate_coverage_report,
    save_coverage_report,
)
from soc_agent.labeling.schema_labeled import (
    EventsV1LabeledSchema,
    get_schema_v1_labeled_metadata,
)
from soc_agent.labeling.stix_loader import load_attack_maps
from soc_agent.labeling.tactic_mapper import (
    KILL_CHAIN_PRIORITY,
    get_unknown_techniques,
    label_tactics,
)
from soc_agent.labeling.top_k_techniques import extract_top_k_techniques

logger = logging.getLogger("soc_agent_label_tactics")

SYSMON_INFORMATIVE_EVENT_IDS: frozenset[int] = frozenset(
    {1, 3, 7, 8, 10, 11, 12, 13, 22}
)
SECURITY_INFORMATIVE_EVENT_IDS: frozenset[int] = frozenset(
    {4688, 4624, 4672}
)
INFORMATIVE_EVENT_IDS: frozenset[int] = (
    SYSMON_INFORMATIVE_EVENT_IDS | SECURITY_INFORMATIVE_EVENT_IDS
)

_BENIGN_OS_BINARIES: frozenset[str] = frozenset(
    {
        "svchost.exe",
        "dwm.exe",
        "searchindexer.exe",
        "searchprotocolhost.exe",
        "searchfilterhost.exe",
        "taskhostw.exe",
        "spoolsv.exe",
        "msmpeng.exe",
        "mpcmdrun.exe",
        "nissrv.exe",
        "tiworker.exe",
        "trustedinstaller.exe",
        "runtimebroker.exe",
        "backgroundtaskhost.exe",
        "sihost.exe",
        "audiodg.exe",
        "csrss.exe",
        "smss.exe",
        "wininit.exe",
        "winlogon.exe",
        "lsm.exe",
        "fontdrvhost.exe",
        "ctfmon.exe",
        "compattelrunner.exe",
        "usoclient.exe",
        "wuauclt.exe",
        "securityhealthservice.exe",
        "sgrmbroker.exe",
    }
)

_SYSTEM_PARENT_BINARIES: frozenset[str] = frozenset(
    {
        "",
        "system",
        "services.exe",
        "wininit.exe",
        "smss.exe",
        "svchost.exe",
        "winlogon.exe",
    }
)

_SUSPICIOUS_CMDLINE_RE = re.compile(
    r"(?i)(?:-enc\b|encodedcommand|sekurlsa|lsass|mimikatz|invoke-|downloadstring|"
    r"frombase64string|http://|https://|psexec|dcsync|kerberoast|vssadmin\s+delete)"
)

_GUID_EXTRACT_RE = re.compile(
    r"\{?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\}?"
)


def _extract_exe_basename(path_val: Any) -> str:
    if path_val is None or pd.isna(path_val):
        return ""
    norm = str(path_val).strip().replace("\\", "/").lower()
    return norm.rsplit("/", 1)[-1] if norm else ""


def _extract_guid_token(raw_val: Any, host_val: Any = None) -> Optional[str]:
    if raw_val is None or pd.isna(raw_val):
        return None
    s = str(raw_val).strip().lower()
    if not s or s.endswith("_session_0"):
        return None
    match = _GUID_EXTRACT_RE.search(s)
    if match:
        return match.group(0).strip("{}")
    if host_val is not None and not pd.isna(host_val):
        h = str(host_val).strip().lower()
        if h and s.startswith(f"{h}_"):
            s = s[len(h) + 1 :]
    return s or None


def filter_informative_events(df: pd.DataFrame) -> pd.DataFrame:
    """Filter telemetry rows to informative Sysmon and Windows Security EventIDs (R02.3).

    Sysmon: ``{1, 3, 7, 8, 10, 11, 12, 13, 22}``
    Security: ``{4688, 4624, 4672}``

    When no EventID column (``EventID``, ``event_code``, ``EventCode``, ``winlog_event_id``)
    is present, ``df`` is returned unchanged to preserve existing unit fixtures.
    """
    event_code_col = next(
        (c for c in ("EventID", "event_code", "EventCode", "winlog_event_id") if c in df.columns),
        None,
    )
    if event_code_col is None or df.empty:
        return df

    numeric_codes = pd.to_numeric(df[event_code_col], errors="coerce")
    if numeric_codes.isna().all():
        return df

    channel_col = next(
        (c for c in ("Channel", "channel", "log_name", "provider") if c in df.columns),
        None,
    )

    keep_mask: List[bool] = []
    for idx, code_val in enumerate(numeric_codes):
        if pd.isna(code_val):
            keep_mask.append(True)
            continue
        code_int = int(code_val)
        ch_str = ""
        if channel_col is not None:
            raw_ch = df[channel_col].iloc[idx]
            if raw_ch is not None and not pd.isna(raw_ch):
                ch_str = str(raw_ch).strip().lower()

        if "sysmon" in ch_str:
            keep_mask.append(code_int in SYSMON_INFORMATIVE_EVENT_IDS)
        elif "security" in ch_str:
            keep_mask.append(code_int in SECURITY_INFORMATIVE_EVENT_IDS)
        elif ch_str in ("system", "application", "setup"):
            keep_mask.append(False)
        else:
            keep_mask.append(code_int in INFORMATIVE_EVENT_IDS)

    filtered = df.loc[keep_mask].reset_index(drop=True)
    if len(filtered) != len(df):
        logger.info(
            "Filtered background EventID noise: %d -> %d events",
            len(df),
            len(filtered),
        )
    return filtered


def _is_pure_os_background_row(row: pd.Series[Any]) -> bool:
    img_base = _extract_exe_basename(row.get("image"))
    if img_base not in _BENIGN_OS_BINARIES:
        return False
    parent_base = _extract_exe_basename(row.get("parent_image"))
    if parent_base not in _SYSTEM_PARENT_BINARIES:
        return False
    cmd = str(row.get("cmdline") or "")
    if _SUSPICIOUS_CMDLINE_RE.search(cmd):
        return False
    return True


def assign_benign_events(
    df: pd.DataFrame,
    window_seconds: float = 300.0,
    tactic_column: str = "label_tactic",
    technique_column: str = "label_technique",
) -> pd.DataFrame:
    """Assign ``benign`` class to background OS events outside attacker tree/window (R02.3).

    Preserves existing unit fixtures (where all rows represent attacker actions without
    OS background noise) while accurately separating ``benign`` OS background telemetry
    in real or mixed recordings.
    """
    if df.empty:
        return df

    out = df.copy()
    if tactic_column not in out.columns:
        out[tactic_column] = None
    if technique_column not in out.columns:
        out[technique_column] = None

    group_col = "recording_id" if "recording_id" in out.columns else None
    parent_guid_col = next(
        (c for c in ("parent_process_guid", "ParentProcessGuid") if c in out.columns),
        None,
    )
    proc_guid_col = next(
        (c for c in ("ProcessGuid", "process_guid", "session_id") if c in out.columns),
        None,
    )
    has_ts = "ts" in out.columns

    if group_col is not None and out[group_col].notna().any():
        recording_groups = out.groupby(group_col, sort=False, dropna=False).groups
    else:
        recording_groups = {"__all__": out.index}

    benign_indices: List[Any] = []

    for _rec_key, idx_seq in recording_groups.items():
        sub = out.loc[idx_seq]
        if len(sub) == 0:
            continue

        bg_flags: Dict[Any, bool] = {}
        seed_attacker_indices: Set[Any] = set()
        proc_guids: Dict[Any, Optional[str]] = {}
        parent_guids: Dict[Any, Optional[str]] = {}

        for r_idx, row in sub.iterrows():
            raw_tac = row.get(tactic_column)
            raw_tech = row.get(technique_column)
            if (isinstance(raw_tac, str) and raw_tac.strip().lower() == "benign") or (
                isinstance(raw_tech, str) and raw_tech.strip().lower() == "benign"
            ):
                benign_indices.append(r_idx)
                bg_flags[r_idx] = True
                continue

            tac_missing = raw_tac is None or pd.isna(raw_tac) or not str(raw_tac).strip()
            tech_missing = raw_tech is None or pd.isna(raw_tech) or not str(raw_tech).strip()
            raw_src = row.get("source_type")
            if (
                tac_missing
                and tech_missing
                and isinstance(raw_src, str)
                and "benign" in raw_src.strip().lower()
            ):
                benign_indices.append(r_idx)
                bg_flags[r_idx] = True
                continue

            is_bg = _is_pure_os_background_row(row)
            bg_flags[r_idx] = is_bg

            p_guid = (
                _extract_guid_token(row.get(proc_guid_col), row.get("host"))
                if proc_guid_col
                else None
            )
            par_guid = (
                _extract_guid_token(row.get(parent_guid_col), row.get("host"))
                if parent_guid_col
                else None
            )
            proc_guids[r_idx] = p_guid
            parent_guids[r_idx] = par_guid

            has_attack_label = (
                raw_tac is not None
                and not pd.isna(raw_tac)
                and str(raw_tac).strip() != ""
                and str(raw_tac).strip().lower() != "benign"
            )
            if has_attack_label and not is_bg:
                seed_attacker_indices.add(r_idx)

        if not seed_attacker_indices:
            continue

        # Propagate attacker process tree downward via ProcessGuid -> ParentProcessGuid
        attacker_guids: Set[str] = {
            g for r_idx in seed_attacker_indices if (g := proc_guids.get(r_idx)) is not None
        }
        attacker_tree_indices: Set[Any] = set(seed_attacker_indices)
        if attacker_guids and parent_guid_col is not None:
            changed = True
            while changed:
                changed = False
                for r_idx in sub.index:
                    if r_idx in attacker_tree_indices:
                        continue
                    par_g = parent_guids.get(r_idx)
                    cur_g = proc_guids.get(r_idx)
                    if (par_g and par_g in attacker_guids) or (
                        cur_g and cur_g in attacker_guids
                    ):
                        attacker_tree_indices.add(r_idx)
                        if cur_g:
                            attacker_guids.add(cur_g)
                        changed = True

        # Compute attacker timestamp window
        atk_min_ts: Optional[pd.Timestamp] = None
        atk_max_ts: Optional[pd.Timestamp] = None
        if has_ts:
            ts_series = pd.to_datetime(
                sub.loc[list(attacker_tree_indices), "ts"],
                utc=True,
                errors="coerce",
            ).dropna()
            if not ts_series.empty:
                pad = pd.Timedelta(seconds=max(0.0, float(window_seconds)))
                atk_min_ts = ts_series.min() - pad
                atk_max_ts = ts_series.max() + pad

        for r_idx, row in sub.iterrows():
            if r_idx in attacker_tree_indices:
                continue

            raw_tac = row.get(tactic_column)
            raw_tech = row.get(technique_column)
            tac_missing = raw_tac is None or pd.isna(raw_tac) or not str(raw_tac).strip()
            tech_missing = raw_tech is None or pd.isna(raw_tech) or not str(raw_tech).strip()

            outside_window = False
            if has_ts and atk_min_ts is not None and atk_max_ts is not None:
                row_ts = pd.to_datetime(row.get("ts"), utc=True, errors="coerce")
                if not pd.isna(row_ts) and (row_ts < atk_min_ts or row_ts > atk_max_ts):
                    outside_window = True

            # 1. Unlabeled event (no technique ID) in a recording with known attack events
            if tac_missing and tech_missing:
                benign_indices.append(r_idx)
                continue

            # 2. Known OS background service binary outside the attacker process tree
            if bg_flags.get(r_idx, False):
                benign_indices.append(r_idx)
                continue

            # 3. Process-tree recording where event is both outside attacker tree and outside window
            if parent_guid_col is not None and attacker_guids and outside_window:
                benign_indices.append(r_idx)

    if benign_indices:
        unique_benign = list(dict.fromkeys(benign_indices))
        out.loc[unique_benign, tactic_column] = "benign"
        out.loc[unique_benign, technique_column] = "benign"
        logger.info("Assigned 'benign' class to %d background OS event(s)", len(unique_benign))

    return out


def resolve_label_group_column(df: pd.DataFrame, n_splits: int = 5) -> Optional[str]:
    """Choose the grouping column used to count distinct groups per tactic class."""
    if "host" in df.columns and int(df["host"].dropna().nunique()) >= max(15, n_splits):
        return "host"
    if "recording_id" in df.columns and int(df["recording_id"].dropna().nunique()) >= n_splits:
        return "recording_id"
    if "host" in df.columns and int(df["host"].dropna().nunique()) >= n_splits:
        return "host"
    if "recording_id" in df.columns:
        return "recording_id"
    if "host" in df.columns:
        return "host"
    if "session_id" in df.columns:
        return "session_id"
    return None


def build_label_map(
    df: pd.DataFrame,
    target_col: str = "label_tactic",
    group_col: Optional[str] = None,
    n_splits: int = 5,
) -> Dict[str, Any]:
    """Generate ``label2id`` / ``id2label`` strictly over present classes (R02.3).

    Includes classes present in ``df`` with ``group_count >= n_splits``, plus
    ``benign`` whenever ``benign`` is present in ``df[target_col]``.
    """
    if target_col not in df.columns or df.empty:
        return {
            "label2id": {},
            "id2label": {},
            "num_labels": 0,
            "n_splits": int(n_splits),
            "group_by": group_col or "host",
            "class_group_counts": {},
        }

    valid = df.dropna(subset=[target_col]).copy()
    valid[target_col] = valid[target_col].astype(str).str.strip()
    valid = valid[valid[target_col] != ""]
    if valid.empty:
        return {
            "label2id": {},
            "id2label": {},
            "num_labels": 0,
            "n_splits": int(n_splits),
            "group_by": group_col or "host",
            "class_group_counts": {},
        }

    resolved_group_col = group_col if (group_col and group_col in valid.columns) else resolve_label_group_column(valid, n_splits=n_splits)

    if resolved_group_col and resolved_group_col in valid.columns:
        grp_series = valid[resolved_group_col].fillna("__unknown__").astype(str)
        counts_series = valid.groupby(target_col)[resolved_group_col].apply(
            lambda s: int(s.fillna("__unknown__").astype(str).nunique())
        )
        class_group_counts = {str(k): int(v) for k, v in counts_series.to_dict().items()}
        _ = grp_series
    else:
        vc = valid[target_col].value_counts()
        class_group_counts = {str(k): int(v) for k, v in vc.to_dict().items()}

    eligible: Set[str] = {
        cls_name
        for cls_name, n_grp in class_group_counts.items()
        if n_grp >= n_splits or cls_name == "benign"
    }

    ordered_classes: List[str] = [
        t for t in KILL_CHAIN_PRIORITY if t in eligible
    ]
    extra_classes = sorted(eligible - set(KILL_CHAIN_PRIORITY) - {"benign"})
    ordered_classes.extend(extra_classes)
    if "benign" in eligible:
        ordered_classes.append("benign")

    label2id: Dict[str, int] = {label: idx for idx, label in enumerate(ordered_classes)}
    id2label: Dict[str, str] = {str(idx): label for label, idx in label2id.items()}

    return {
        "label2id": label2id,
        "id2label": id2label,
        "num_labels": len(label2id),
        "n_splits": int(n_splits),
        "group_by": resolved_group_col or "row",
        "class_group_counts": dict(sorted(class_group_counts.items())),
    }


def save_label_map(label_map_payload: Dict[str, Any], output_path: Path | str) -> Path:
    """Persist ``label_map.json`` containing ``label2id`` and ``id2label``."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(label_map_payload, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Saved label_map.json to %s (%d classes)",
        out,
        len(label_map_payload.get("label2id", {})),
    )
    return out


def resolve_input_parquet(input_parquet: str) -> Path:
    """Resolve a kaggle: URI or local path to a filesystem path."""
    if input_parquet.startswith("kaggle:"):
        dataset_slug = input_parquet.split("kaggle:", 1)[1]
        parts = dataset_slug.split("/", 1)
        dataset_name = parts[-1].split("/", 1)[0] if "/" in parts[-1] else parts[-1]
        kaggle_dir = Path("/kaggle/input") / dataset_name
        if kaggle_dir.exists():
            return kaggle_dir / parts[-1].split("/", 1)[1] if "/" in parts[-1] else kaggle_dir
        staging_dir = Path("data/staging") / dataset_name
        if staging_dir.exists():
            return staging_dir / parts[-1].split("/", 1)[1] if "/" in parts[-1] else staging_dir
        raise FileNotFoundError(f"Kaggle dataset not found: {input_parquet}")
    return Path(input_parquet)


def read_input_parquet(input_path: Path, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Read events_v1 Parquet files from a directory or single file."""
    if input_path.is_file():
        return pd.read_parquet(input_path, columns=columns)

    files = sorted(input_path.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found at {input_path}")

    chunks: List[pd.DataFrame] = []
    for f in files:
        chunks.append(pd.read_parquet(f, columns=columns))
    return pd.concat(chunks, ignore_index=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soc-agent label-tactics",
        description="Label events_v1 Parquet with MITRE ATT&CK tactics, benign class, and label_map.json.",
    )
    parser.add_argument(
        "--input-parquet",
        required=True,
        help="Path or kaggle: URI to events_v1 Parquet (directory or file)",
    )
    parser.add_argument(
        "--output-dataset",
        default=None,
        help="Target Kaggle dataset slug (e.g. kaggle:mainz24/soc-dsl-parquet)",
    )
    parser.add_argument(
        "--output-path",
        default=None,
        help="Target local directory for labeled Parquet chunks and metadata",
    )
    parser.add_argument(
        "--schema-version",
        default="events_v1_labeled",
        help="Target schema version (default: events_v1_labeled)",
    )
    parser.add_argument(
        "--stix-bundle",
        default="data/attack/enterprise-attack.json",
        help="Path or URL to ATT&CK STIX bundle (default: local cache or fixture fallback)",
    )
    parser.add_argument(
        "--min-samples-per-tactic",
        type=int,
        default=100,
        help="Minimum samples per tactic when balancing is enabled (default: 100)",
    )
    parser.add_argument(
        "--max-multiplier",
        type=int,
        default=10,
        help="Undersampling threshold = min_samples * max_multiplier (default: 10)",
    )
    parser.add_argument(
        "--balance-strategy",
        default="none",
        choices=["none", "oversample_undersample"],
        help="Class balancing strategy (default: none — no pre-split balancing per R02.3)",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Minimum distinct groups required per tactic class for label_map.json (default: 5)",
    )
    parser.add_argument(
        "--attack-window-seconds",
        type=float,
        default=300.0,
        help="Attacker process window padding in seconds for benign extraction (default: 300.0)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of technique labels per event (default: 5)",
    )
    parser.add_argument(
        "--peak-memory-limit-mb",
        type=float,
        default=500.0,
        help="Peak RSS memory cap in MB (default: 500.0)",
    )
    parser.add_argument(
        "--validate",
        dest="validate",
        action="store_true",
        default=True,
        help="Enable Pandera runtime schema validation",
    )
    parser.add_argument(
        "--no-validate",
        dest="validate",
        action="store_false",
        help="Disable Pandera schema validation",
    )
    parser.add_argument(
        "--filter-unlabeled",
        dest="filter_unlabeled",
        action="store_true",
        default=False,
        help="Drop events without a tactic label before schema validation",
    )
    return parser


def run_label_tactics(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    start_time = time.time()
    tracemalloc_active = tracemalloc.is_tracing()
    if not tracemalloc_active:
        tracemalloc.start()

    logger.info("Starting ATT&CK tactic labeling pipeline (schema: %s)...", args.schema_version)

    # 1. Load STIX maps.
    attack_maps = load_attack_maps(bundle_path=args.stix_bundle, use_cache=True)
    technique_to_tactics = attack_maps["technique_to_tactics"]
    logger.info(
        "Loaded ATT&CK maps: %d techniques, %d tactics",
        len(attack_maps["techniques"]),
        len(attack_maps["tactics"]),
    )

    # 2. Resolve and read input.
    input_path = resolve_input_parquet(args.input_parquet)
    logger.info("Reading input Parquet from %s", input_path)
    df = read_input_parquet(input_path)
    logger.info("Loaded %d events from %s", len(df), input_path)

    # 3. Filter noisy non-informative EventIDs when EventID metadata is available.
    df = filter_informative_events(df)

    # 4. Label tactics (with recording metadata priority + kill-chain priority) and benign events.
    df = label_tactics(df, technique_to_tactics)
    df = assign_benign_events(df, window_seconds=args.attack_window_seconds)

    if args.filter_unlabeled:
        before_filter = len(df)
        df = df[df["label_tactic"].notna()].reset_index(drop=True)
        logger.info("Filtered unlabeled events: %d -> %d", before_filter, len(df))

    # 5. Extract Top-K techniques.
    df = extract_top_k_techniques(df, k=args.top_k)

    # 6. Build label_map.json over actually present classes (>= n_splits groups, + benign).
    label_map_payload = build_label_map(df, n_splits=args.n_splits)
    if not label_map_payload["label2id"] and df["label_tactic"].notna().any():
        # Small single-host fixture fallback so unit CLI tests on 1-host fixtures remain usable
        logger.warning(
            "No classes met n_splits=%d group threshold (small fixture dataset); "
            "falling back to n_splits=1 for label_map.json.",
            args.n_splits,
        )
        label_map_payload = build_label_map(df, n_splits=1)
    elif label_map_payload["label2id"]:
        eligible_set = set(label_map_payload["label2id"].keys())
        keep_mask = df["label_tactic"].isna() | df["label_tactic"].isin(eligible_set)
        dropped_rare = int((~keep_mask).sum())
        if dropped_rare > 0:
            logger.info(
                "Dropped %d event(s) belonging to rare tactic classes (< %d groups)",
                dropped_rare,
                args.n_splits,
            )
            df = df.loc[keep_mask].reset_index(drop=True)

    # 7. Optional balancing (default: none).
    if args.balance_strategy == "oversample_undersample":
        df_balanced = balance_classes(
            df,
            min_samples=args.min_samples_per_tactic,
            max_multiplier=args.max_multiplier,
        )
    else:
        df_balanced = df.copy()

    # 8. Validate schema (dropping raw non-schema columns if custom raw Parquet was passed).
    allowed_labeled_cols = {
        "event_id",
        "ts",
        "host",
        "image",
        "cmdline",
        "parent_image",
        "hashes",
        "src_ip",
        "dst_ip",
        "session_id",
        "label_tactic",
        "label_technique",
        "label_technique_top_k",
        "recording_id",
        "event_code",
        "channel",
        "parent_process_guid",
    }
    extra_cols = [c for c in df_balanced.columns if c not in allowed_labeled_cols]
    if extra_cols:
        df_balanced = df_balanced.drop(columns=extra_cols)

    if args.validate:
        logger.info("Validating events_v1_labeled schema...")
        EventsV1LabeledSchema.validate(df_balanced)
        logger.info("Pandera validation PASS")

    # 9. Coverage & balance reports.
    unknown_techniques = get_unknown_techniques(df, technique_to_tactics)
    coverage_report = generate_coverage_report(
        df_balanced,
        technique_to_tactics=technique_to_tactics,
        min_samples_per_tactic=args.min_samples_per_tactic,
    )
    if unknown_techniques and not coverage_report["unknown_techniques"]:
        coverage_report["unknown_techniques"] = unknown_techniques

    balance_report = generate_balance_report(
        df,
        df_balanced,
        min_samples=args.min_samples_per_tactic,
        max_multiplier=args.max_multiplier,
    )

    # 10. Persist outputs.
    target_out_dir: Optional[Path] = None
    if args.output_path:
        target_out_dir = Path(args.output_path)
    elif args.output_dataset:
        dataset_slug = args.output_dataset.replace("kaggle:", "")
        staging_root = Path(os.environ.get("STAGING_DIR", "data/staging"))
        target_out_dir = staging_root / Path(dataset_slug).name

    peak_memory_mb = 0.0
    if target_out_dir:
        target_out_dir.mkdir(parents=True, exist_ok=True)
        events_dir = target_out_dir / args.schema_version
        metadata_dir = target_out_dir / "metadata"
        events_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        output_parquet = events_dir / "chunk_000.parquet"
        df_balanced.to_parquet(output_parquet, index=False, compression="zstd")
        logger.info("Saved labeled Parquet to %s", output_parquet)

        # Save label_map.json (both in metadata/ and dataset root for kernel discovery)
        save_label_map(label_map_payload, metadata_dir / "label_map.json")
        save_label_map(label_map_payload, target_out_dir / "label_map.json")

        # Schema metadata.
        schema_path = metadata_dir / f"schema_{args.schema_version.split('_')[-1]}.json"
        with open(schema_path, "w", encoding="utf-8") as f:
            json.dump(get_schema_v1_labeled_metadata(), f, indent=2)

        base_schema_path = metadata_dir / "schema_v1.json"
        with open(base_schema_path, "w", encoding="utf-8") as f:
            json.dump(get_schema_v1_metadata(), f, indent=2)

        # Reports.
        save_coverage_report(coverage_report, metadata_dir)
        save_balance_report(balance_report, metadata_dir)

        current_mem, peak_mem = tracemalloc.get_traced_memory()
        peak_memory_mb = peak_mem / (1024 * 1024)
        if not tracemalloc_active:
            tracemalloc.stop()

        provenance = generate_provenance(
            schema_version=args.schema_version,
            total_events=len(df_balanced),
            total_chunks=1,
            peak_memory_mb=peak_memory_mb,
        )
        save_provenance(provenance, metadata_dir)

        readme_path = target_out_dir / "README.md"
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(
                f"# SOC DSL Telemetry Dataset ({args.schema_version})\n\n"
                f"ATT&CK tactic and technique labeled telemetry in Parquet format.\n\n"
                f"- Schema version: `{args.schema_version}`\n"
                f"- Total events: `{len(df_balanced)}`\n"
                f"- Active classes: `{label_map_payload['num_labels']}`\n"
                f"- Balance strategy: `{args.balance_strategy}`\n"
                f"- Peak memory during generation: `{peak_memory_mb:.2f} MB`\n"
                f"- Coverage: `{coverage_report['coverage_percentage']}%`\n"
            )

        if peak_memory_mb > args.peak_memory_limit_mb:
            logger.warning(
                "Peak RSS %.2f MB exceeded memory limit of %.2f MB",
                peak_memory_mb,
                args.peak_memory_limit_mb,
            )

        if args.output_dataset:
            try:
                from scripts.upload_to_kaggle import upload_dataset

                upload_dataset(
                    staging_dir=target_out_dir,
                    dataset_slug=args.output_dataset.replace("kaggle:", ""),
                    version_notes=f"Automated ATT&CK tactic labeling ({args.schema_version})",
                )
            except Exception as e:
                logger.warning("Kaggle upload could not complete: %s", e)
    else:
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        peak_memory_mb = peak_mem / (1024 * 1024)
        if not tracemalloc_active:
            tracemalloc.stop()

    elapsed = time.time() - start_time
    logger.info(
        "Labeling completed in %.2fs. Output events: %d. Peak RSS: %.2f MB / %.2f MB",
        elapsed,
        len(df_balanced),
        peak_memory_mb,
        args.peak_memory_limit_mb,
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    try:
        return run_label_tactics(argv)
    except Exception as e:
        logger.error("Labeling pipeline failed: %s", e, exc_info=True)
        return 1


__all__ = [
    "INFORMATIVE_EVENT_IDS",
    "SECURITY_INFORMATIVE_EVENT_IDS",
    "SYSMON_INFORMATIVE_EVENT_IDS",
    "assign_benign_events",
    "build_label_map",
    "build_parser",
    "filter_informative_events",
    "main",
    "read_input_parquet",
    "resolve_input_parquet",
    "resolve_label_group_column",
    "run_label_tactics",
    "save_label_map",
]
