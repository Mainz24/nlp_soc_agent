"""Orchestrator for raw telemetry normalization to events_v1 Parquet schema.

Integrates DuckDB SQL transformations, Polars Lazy streaming sink, Pandera runtime validation,
and Kaggle Dataset metadata generation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import tracemalloc
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd
import polars as pl

from soc_agent.data.kaggle_source import KaggleDatasetSource
from soc_agent.data.normalizer_duckdb import DuckDBNormalizer, load_label_map
from soc_agent.data.normalizer_polars import PolarsStreamNormalizer
from soc_agent.data.provenance import generate_provenance, save_provenance
from soc_agent.data.schema import EventsV1Schema, get_schema_v1_metadata

logger = logging.getLogger("nlp_soc.normalizer")


_CORE_HASH_COLUMNS = (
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
)


def compute_parquet_hash(df_or_path: Union[pd.DataFrame, pl.DataFrame, str, Path]) -> str:
    """Computes deterministic SHA-256 hash for golden-file verification."""
    if isinstance(df_or_path, (str, Path)):
        p = Path(df_or_path)
        if p.is_file():
            data = p.read_bytes()
            return f"sha256:{hashlib.sha256(data).hexdigest()}"
        raise FileNotFoundError(f"File not found: {df_or_path}")

    if hasattr(df_or_path, "to_pandas"):
        df: pd.DataFrame = df_or_path.to_pandas()
    else:
        df = df_or_path

    cols_to_hash = (
        sorted(_CORE_HASH_COLUMNS)
        if set(_CORE_HASH_COLUMNS).issubset(set(df.columns))
        else sorted(df.columns)
    )
    hasher = hashlib.sha256()
    for col in cols_to_hash:
        hasher.update(col.encode("utf-8"))
        for val in df[col]:
            if val is None or pd.isna(val):
                hasher.update(b"<NULL>")
            elif isinstance(val, (dict, list)):
                hasher.update(json.dumps(val, sort_keys=True).encode("utf-8"))
            elif hasattr(val, "isoformat"):
                hasher.update(val.isoformat().encode("utf-8"))
            else:
                hasher.update(str(val).encode("utf-8"))
    return f"sha256:{hasher.hexdigest()}"


def resolve_input_source(input_source: Union[str, Path]) -> Union[Path, str]:
    """Resolves Kaggle URI or local path to filesystem path."""
    source_str = str(input_source)
    if source_str.startswith("kaggle:"):
        dataset_slug = source_str.split("kaggle:", 1)[1]
        parts = dataset_slug.split("/", 1)
        dataset_name = parts[-1]
        _ = KaggleDatasetSource(dataset_name=dataset_name)
        kaggle_dir = Path("/kaggle/input") / dataset_name
        if kaggle_dir.exists():
            return kaggle_dir
        staging_dir = Path("data/staging") / dataset_name
        if staging_dir.exists():
            return staging_dir
        return staging_dir
    return Path(input_source)


def normalise(
    input_source: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    output_dataset: Optional[str] = None,
    schema_version: str = "events_v1",
    peak_memory_limit_mb: float = 500.0,
    validate: bool = True,
    chunk_size: int = 50000,
    label_map_path: Optional[Union[str, Path]] = None,
    filter_unlabeled: bool = False,
) -> pd.DataFrame:
    """Normalizes raw telemetry into unified Parquet events_v1 schema.

    Args:
        input_source: File/dir path or kaggle:<slug> URI
        output_path: Optional local destination directory for chunked output
        output_dataset: Optional Kaggle dataset slug (e.g. kaggle:mainz24/soc-dsl-parquet)
        schema_version: Target schema version (default: events_v1)
        peak_memory_limit_mb: Invariant memory cap (default: 500 MB)
        validate: Enable Pandera runtime validation
        chunk_size: Events per Parquet chunk
        label_map_path: Optional custom path to label_map.json
        filter_unlabeled: Whether to filter out events without label_tactic

    Returns:
        pd.DataFrame: Normalized telemetry conforming to EventsV1Schema
    """
    start_time = time.time()
    tracemalloc_active = tracemalloc.is_tracing()
    if not tracemalloc_active:
        tracemalloc.start()

    resolved_input = resolve_input_source(input_source)
    logger.info("Starting normalisation for %s (schema: %s)", resolved_input, schema_version)

    # 1. Load label map
    label_map = load_label_map(label_map_path)

    # 2. Setup DuckDB and Polars engines (memory-bounded)
    duckdb_engine = DuckDBNormalizer(
        label_map=label_map,
        memory_limit_mb=peak_memory_limit_mb,
    )
    polars_engine = PolarsStreamNormalizer(memory_limit_mb=peak_memory_limit_mb)
    reader = duckdb_engine.extract_reader(resolved_input, batch_size=chunk_size)

    # 3. Determine output destination
    target_out_dir: Optional[Path] = None
    if output_path:
        target_out_dir = Path(output_path)
    elif output_dataset:
        dataset_slug = output_dataset.replace("kaggle:", "")
        staging_root = Path(os.environ.get("STAGING_DIR", "data/staging"))
        target_out_dir = staging_root / Path(dataset_slug).name

    target_columns = [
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
        "recording_id",
    ]

    # 4. Stream and process telemetry data
    if target_out_dir:
        target_out_dir.mkdir(parents=True, exist_ok=True)
        events_dir = target_out_dir / schema_version
        metadata_dir = target_out_dir / "metadata"
        events_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        chunk_files: List[Path] = []
        chunk_idx = 0
        total_events = 0
        first_chunk: Optional[pd.DataFrame] = None
        accumulated_chunks: List[pd.DataFrame] = []

        for batch in reader:
            if batch.num_rows == 0:
                continue
            lazy_batch = polars_engine.transform_table_to_lazy(batch, filter_unlabeled=filter_unlabeled)
            chunk_df = polars_engine.to_pandas_dataframe(lazy_batch)
            if len(chunk_df) == 0:
                continue

            if chunk_idx == 0:
                first_chunk = chunk_df
                if validate:
                    logger.info("Validating initial chunk against %s schema", schema_version)
                    try:
                        EventsV1Schema.validate(chunk_df)
                        logger.info("Pandera validation PASS: initial chunk (%d events) conforms to %s", len(chunk_df), schema_version)
                    except Exception as e:
                        logger.error("Pandera validation error: %s", e)
                        raise

            chunk_file = events_dir / f"chunk_{chunk_idx:03d}.parquet"
            chunk_df.to_parquet(chunk_file, index=False, compression="zstd")
            chunk_files.append(chunk_file)
            total_events += len(chunk_df)
            if total_events <= 10000:
                accumulated_chunks.append(chunk_df)
            chunk_idx += 1

        if chunk_idx == 0:
            logger.warning("No events found to sink in %s", resolved_input)
            df = pd.DataFrame(columns=target_columns)
        elif accumulated_chunks and total_events <= 10000:
            df = pd.concat(accumulated_chunks, ignore_index=True)
        else:
            df = first_chunk if first_chunk is not None else pd.DataFrame(columns=target_columns)

        # Measure peak memory
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        peak_memory_mb = peak_mem / (1024 * 1024)
        if not tracemalloc_active:
            tracemalloc.stop()

        # Write metadata/schema_v1.json
        schema_path = metadata_dir / f"schema_{schema_version.split('_')[-1]}.json"
        with open(schema_path, "w", encoding="utf-8") as f:
            json.dump(get_schema_v1_metadata(), f, indent=2)

        # Write metadata/label_map.json
        label_map_path_out = metadata_dir / "label_map.json"
        with open(label_map_path_out, "w", encoding="utf-8") as f:
            json.dump(label_map, f, indent=2)

        # Write metadata/provenance.json
        prov = generate_provenance(
            schema_version=schema_version,
            total_events=total_events,
            total_chunks=len(chunk_files),
            peak_memory_mb=peak_memory_mb,
        )
        save_provenance(prov, metadata_dir)

        # Write README.md
        readme_path = target_out_dir / "README.md"
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(
                f"# SOC DSL Telemetry Dataset ({schema_version})\n\n"
                f"Normalized Windows Sysmon & EVTX telemetry transformed into standard Parquet format.\n\n"
                f"- Schema version: `{schema_version}`\n"
                f"- Total events: `{total_events}`\n"
                f"- Total chunks: `{len(chunk_files)}`\n"
                f"- Peak memory during generation: `{peak_memory_mb:.2f} MB`\n"
            )

        logger.info(
            "Persisted normalized dataset at %s (%d chunks, %d events). Peak memory: %.2f MB",
            target_out_dir,
            len(chunk_files),
            total_events,
            peak_memory_mb,
        )

        if peak_memory_mb > peak_memory_limit_mb:
            logger.warning(
                "Peak RSS %.2f MB exceeded memory limit of %.2f MB",
                peak_memory_mb,
                peak_memory_limit_mb,
            )

        # Handle Kaggle upload if requested
        if output_dataset:
            try:
                from scripts.upload_to_kaggle import upload_dataset
                upload_dataset(
                    staging_dir=target_out_dir,
                    dataset_slug=output_dataset.replace("kaggle:", ""),
                )
            except Exception as e:
                logger.warning("Kaggle upload could not complete: %s", e)

        return df

    else:
        batches_df: List[pd.DataFrame] = []
        for idx, batch in enumerate(reader):
            if batch.num_rows == 0:
                continue
            lazy_batch = polars_engine.transform_table_to_lazy(batch, filter_unlabeled=filter_unlabeled)
            chunk_df = polars_engine.to_pandas_dataframe(lazy_batch)
            if idx == 0 and validate:
                logger.info("Validating sample against %s schema", schema_version)
                try:
                    EventsV1Schema.validate(chunk_df)
                    logger.info("Pandera validation PASS: initial sample (%d events) conforms to %s", len(chunk_df), schema_version)
                except Exception as e:
                    logger.error("Pandera validation error: %s", e)
                    raise
            batches_df.append(chunk_df)

        if batches_df:
            df = pd.concat(batches_df, ignore_index=True)
        else:
            df = pd.DataFrame(columns=target_columns)

        current_mem, peak_mem = tracemalloc.get_traced_memory()
        peak_memory_mb = peak_mem / (1024 * 1024)
        if not tracemalloc_active:
            tracemalloc.stop()

        logger.info(
            "Normalisation completed in %.2fs. Total events: %d. Peak RSS: %.2f MB / %.2f MB",
            time.time() - start_time,
            len(df),
            peak_memory_mb,
            peak_memory_limit_mb,
        )

        if peak_memory_mb > peak_memory_limit_mb:
            logger.warning(
                "Peak RSS %.2f MB exceeded memory limit of %.2f MB",
                peak_memory_mb,
                peak_memory_limit_mb,
            )

        return df
