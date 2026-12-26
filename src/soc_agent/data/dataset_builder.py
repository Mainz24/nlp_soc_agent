"""Reproducible end-to-end corpus builder from Mordor & EVTX-ATTACK-SAMPLES (R03.3).

Orchestrates:
1. Telemetry normalization via DuckDB + Polars (``recording_id`` + 3-tier weak labeling).
2. Informative EventID filtering (Sysmon 1,3,7,8,10,11,12,13,22; Security 4688,4624,4672).
3. Single-label tactic resolution (recording metadata priority -> kill-chain priority) + ``benign``.
4. Active ``label_map.json`` generation (present classes with ``>= n_splits`` groups + ``benign``).
5. High-entropy-normalized DSL serialization (``<GUID>``, ``<PID>``, ``<TS>``, ``<TEMP>``, no label leakage).
6. ``StratifiedGroupKFold`` by ``host`` (fallback ``recording_id``) + zero-leakage verification.
7. Export of ``tactics_v1.parquet``, ``metadata/fold_manifest.json``, ``metadata/data_quality.json``,
   and ``metadata/weak_label_audit_sample.csv``.
"""

from __future__ import annotations

import io
import json
import logging
import tempfile
import time
import tracemalloc
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import requests

from soc_agent.data.normalizer_duckdb import DuckDBNormalizer, load_label_map
from soc_agent.data.normalizer_polars import PolarsStreamNormalizer
from soc_agent.data.provenance import generate_provenance, save_provenance
from soc_agent.labeling.coverage_reporter import (
    generate_coverage_report,
    save_coverage_report,
)
from soc_agent.labeling.stix_loader import load_attack_maps
from soc_agent.labeling.tactic_mapper import label_tactics
from soc_agent.labeling.top_k_techniques import extract_top_k_techniques
from soc_agent.serialization import (
    DEFAULT_MAX_TOKENS,
    EventV1,
    serialize_event,
)
from soc_agent.splitting import (
    assign_folds,
    build_fold_manifest,
    export_manifest,
    resolve_effective_group_by,
    save_data_quality_artifacts,
    verify_no_group_leakage,
)

logger = logging.getLogger("soc_agent.data.dataset_builder")

OTRF_GITHUB_API_TREE_URL = (
    "https://api.github.com/repos/OTRF/Security-Datasets/git/trees/master?recursive=1"
)
OTRF_RAW_BASE_URL = "https://raw.githubusercontent.com/OTRF/Security-Datasets/master"


def _download_public_mordor_subset(
    temp_root: Path,
    max_recordings: int = 40,
    timeout: int = 60,
) -> Path:
    """Download public OTRF Mordor YAML metadata + JSON zip extracts into a temporary dir.

    Operates inside ``temp_root`` so zero raw ``.zip`` archives ever touch the repository
    workspace (preserving ADR-002 / ``scripts/footprint_guard.py``).
    """
    mordor_dir = temp_root / "mordor_public"
    mordor_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Querying OTRF Security-Datasets repository tree...")
    resp = requests.get(OTRF_GITHUB_API_TREE_URL, timeout=timeout)
    resp.raise_for_status()
    tree_items = resp.json().get("tree", [])

    yaml_paths = [
        item["path"]
        for item in tree_items
        if isinstance(item, dict)
        and str(item.get("path", "")).startswith("datasets/atomic/windows/")
        and str(item.get("path", "")).endswith((".yaml", ".yml"))
    ]
    if not yaml_paths:
        raise RuntimeError("No atomic Windows Mordor YAML files discovered from OTRF GitHub tree.")

    downloaded = 0
    import yaml

    for rel_yaml in yaml_paths:
        if downloaded >= max_recordings:
            break
        yaml_url = f"{OTRF_RAW_BASE_URL}/{rel_yaml}"
        try:
            y_resp = requests.get(yaml_url, timeout=timeout)
            if y_resp.status_code != 200:
                continue
            y_text = y_resp.text
            y_doc = yaml.safe_load(y_text)
            if not isinstance(y_doc, dict) or not y_doc.get("attack_mappings"):
                continue

            files_list = y_doc.get("files") or []
            zip_url = None
            for f_entry in files_list:
                if isinstance(f_entry, dict):
                    link = str(f_entry.get("link") or "")
                    if link.endswith(".zip") and ("host" in str(f_entry.get("type", "")).lower() or not zip_url):
                        zip_url = link
            if not zip_url:
                continue

            z_resp = requests.get(zip_url, timeout=timeout)
            if z_resp.status_code != 200:
                continue

            rec_subdir = mordor_dir / Path(rel_yaml).parent.relative_to("datasets/atomic/windows") / Path(rel_yaml).stem
            rec_subdir.mkdir(parents=True, exist_ok=True)
            (rec_subdir / Path(rel_yaml).name).write_text(y_text, encoding="utf-8")

            with zipfile.ZipFile(io.BytesIO(z_resp.content)) as zf:
                for member in zf.namelist():
                    if member.lower().endswith((".json", ".ndjson")):
                        target_json = rec_subdir / Path(member).with_suffix(".ndjson").name
                        target_json.write_bytes(zf.read(member))
                        downloaded += 1
                        break
        except Exception as exc:
            logger.debug("Skipping Mordor recording %s: %s", rel_yaml, exc)
            continue

    if downloaded == 0:
        raise RuntimeError("Could not download any Mordor JSON recordings from public OTRF links.")

    logger.info("Downloaded %d public Mordor recordings into temporary staging", downloaded)
    return mordor_dir


def build_dataset(
    input_sources: Optional[Sequence[str | Path]] = None,
    output_dir: str | Path = "data/staging/soc-dsl-parquet",
    n_splits: int = 5,
    group_by: str = "host",
    seed: int = 42,
    stix_bundle: str | Path = "data/attack/enterprise-attack.json",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    attack_window_seconds: float = 300.0,
    download_public: bool = False,
    max_public_recordings: int = 40,
    peak_memory_limit_mb: float = 500.0,
    kaggle_dataset_slug: str = "mainz24/soc-dsl-parquet",
) -> Dict[str, Any]:
    """Execute the end-to-end corpus assembly pipeline and write artifacts to ``output_dir``."""
    start_time = time.time()
    tracemalloc_active = tracemalloc.is_tracing()
    if not tracemalloc_active:
        tracemalloc.start()

    out_root = Path(output_dir)
    metadata_dir = out_root / "metadata"
    out_root.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    resolved_sources: List[Path] = []
    if input_sources:
        for src in input_sources:
            p = Path(src)
            if not p.exists():
                raise FileNotFoundError(f"Input source does not exist: {p}")
            resolved_sources.append(p)
    else:
        default_raw = Path("data/raw")
        if default_raw.is_dir() and any(default_raw.iterdir()):
            resolved_sources.append(default_raw)

    with tempfile.TemporaryDirectory(prefix="soc_build_dataset_") as tmp_dir:
        if not resolved_sources:
            if download_public:
                pub_dir = _download_public_mordor_subset(
                    Path(tmp_dir),
                    max_recordings=max_public_recordings,
                )
                resolved_sources.append(pub_dir)
            else:
                raise ValueError(
                    "No --input-source provided and data/raw is empty. "
                    "Provide --input-source <path> or pass --download-public to fetch OTRF Mordor."
                )

        # 1. Normalize all sources via DuckDB + Polars
        enrichment_map = load_label_map()
        duck_engine = DuckDBNormalizer(
            label_map=enrichment_map,
            memory_limit_mb=peak_memory_limit_mb,
        )
        polars_engine = PolarsStreamNormalizer(memory_limit_mb=peak_memory_limit_mb)

        dfs: List[pd.DataFrame] = []
        for src_path in resolved_sources:
            logger.info("Normalizing telemetry source: %s", src_path)
            reader = duck_engine.extract_reader(src_path, batch_size=50000)
            for batch in reader:
                if batch.num_rows == 0:
                    continue
                lazy_b = polars_engine.transform_table_to_lazy(batch)
                dfs.append(polars_engine.to_pandas_dataframe(lazy_b))

        if not dfs:
            raise ValueError(f"Zero events extracted from input sources: {resolved_sources}")

        df = pd.concat(dfs, ignore_index=True)

    logger.info("Normalized %d raw events across %d source(s)", len(df), len(resolved_sources))

    # 2. Filter informative EventIDs (Sysmon & Security)
    from soc_agent.labeling.runner import (
        assign_benign_events,
        build_label_map,
        filter_informative_events,
        save_label_map,
    )

    df = filter_informative_events(df)
    if df.empty:
        raise ValueError("Zero events remain after informative EventID filtering.")

    # 3. Single-label tactic resolution + benign extraction + Top-K techniques
    attack_maps = load_attack_maps(bundle_path=stix_bundle, use_cache=True)
    technique_to_tactics = attack_maps["technique_to_tactics"]

    df = label_tactics(df, technique_to_tactics)
    df = assign_benign_events(df, window_seconds=attack_window_seconds)
    df = df[df["label_tactic"].notna()].reset_index(drop=True)
    if df.empty:
        raise ValueError("Zero labeled events remain after ATT&CK tactic & benign assignment.")

    df = extract_top_k_techniques(df, k=5)

    # 4. Build active label_map.json (only present classes with >= n_splits groups, + benign)
    label_map_payload = build_label_map(df, target_col="label_tactic", n_splits=n_splits)
    if not label_map_payload["label2id"]:
        raise ValueError(
            f"No tactic classes have >= {n_splits} distinct groups. "
            f"Observed group counts: {label_map_payload.get('class_group_counts')}"
        )

    active_classes = set(label_map_payload["label2id"].keys())
    df = df[df["label_tactic"].isin(active_classes)].reset_index(drop=True)
    # Recompute label_map after rare-class filtering to record exact counts
    label_map_payload = build_label_map(df, target_col="label_tactic", n_splits=n_splits)
    label2id: Dict[str, int] = label_map_payload["label2id"]
    df["label_id"] = df["label_tactic"].map(label2id).astype(int)

    # 5. Deterministic high-entropy-normalized DSL serialization (no timestamp/label leakage!)
    texts: List[str] = []
    for row_dict in df.to_dict(orient="records"):
        row_for_ev = {k: v for k, v in row_dict.items() if k != "label_id"}
        ev = EventV1.from_parquet_row(row_for_ev)
        texts.append(
            serialize_event(
                ev,
                max_tokens=max_tokens,
                mask_timestamp=True,
                include_labels=False,
            )
        )
    df["text"] = texts

    # 6. StratifiedGroupKFold (host, fallback recording_id) + zero-leakage verification
    effective_group_by = resolve_effective_group_by(
        df,
        n_splits=n_splits,
        group_by=group_by,
        target_col="label_tactic",
        seed=seed,
    )
    df_folds = assign_folds(
        df,
        n_splits=n_splits,
        group_by=effective_group_by,
        target_col="label_tactic",
        seed=seed,
    )
    verify_no_group_leakage(df_folds, group_by=effective_group_by)

    manifest = build_fold_manifest(
        df_folds,
        group_by=effective_group_by,
        target_col="label_tactic",
        seed=seed,
    )
    manifest_path = metadata_dir / "fold_manifest.json"
    export_manifest(manifest, manifest_path)

    # 7. Save label_map.json, data_quality.json, weak_label_audit_sample.csv, tactics_v1.parquet
    save_label_map(label_map_payload, metadata_dir / "label_map.json")
    save_label_map(label_map_payload, out_root / "label_map.json")

    quality_report, quality_path, audit_csv_path = save_data_quality_artifacts(
        df_folds,
        metadata_dir=metadata_dir,
        max_audit_samples=100,
        seed=seed,
        group_by=effective_group_by,
    )

    coverage_report = generate_coverage_report(
        df_folds,
        technique_to_tactics=technique_to_tactics,
        min_samples_per_tactic=n_splits,
    )
    save_coverage_report(coverage_report, metadata_dir)

    tactics_parquet_path = out_root / "tactics_v1.parquet"
    df_folds.to_parquet(tactics_parquet_path, index=False, compression="zstd")

    _cur_mem, peak_mem = tracemalloc.get_traced_memory()
    peak_memory_mb = peak_mem / (1024 * 1024)
    if not tracemalloc_active:
        tracemalloc.stop()

    provenance = generate_provenance(
        schema_version="tactics_v1",
        total_events=len(df_folds),
        total_chunks=1,
        peak_memory_mb=peak_memory_mb,
    )
    save_provenance(provenance, metadata_dir)

    dataset_meta_path = out_root / "dataset-metadata.json"
    dataset_meta_path.write_text(
        json.dumps(
            {
                "title": "SOC DSL Parquet Telemetry",
                "id": kaggle_dataset_slug,
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    elapsed = time.time() - start_time
    logger.info(
        "Built dataset at %s: %d events, %d classes, group_by=%s (%.2fs, peak=%.2f MB)",
        tactics_parquet_path,
        len(df_folds),
        len(label2id),
        effective_group_by,
        elapsed,
        peak_memory_mb,
    )

    return {
        "parquet_path": tactics_parquet_path,
        "label_map_path": metadata_dir / "label_map.json",
        "manifest_path": manifest_path,
        "quality_path": quality_path,
        "audit_csv_path": audit_csv_path,
        "total_events": len(df_folds),
        "num_labels": len(label2id),
        "effective_group_by": effective_group_by,
        "quality_report": quality_report,
    }
