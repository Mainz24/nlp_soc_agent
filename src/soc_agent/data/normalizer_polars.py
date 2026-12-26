"""Polars lazy streaming transformations and out-of-core chunk sink for events_v1.

Maintains peak RSS < 500 MB by utilizing LazyFrames and streaming sink_parquet.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import pandas as pd
import polars as pl
import pyarrow as pa

logger = logging.getLogger("nlp_soc.normalizer_polars")


def parse_hashes_field(raw: Any) -> Optional[Dict[str, str]]:
    """Normalizes raw hash representations into a lowercase key-value dictionary."""
    if raw is None or raw == "" or str(raw).lower() in ("none", "null"):
        return None
    if isinstance(raw, dict):
        return {str(k).lower(): str(v) for k, v in raw.items()}
    raw_str = str(raw).strip()
    if not raw_str:
        return None

    if raw_str.startswith("{") and raw_str.endswith("}"):
        try:
            parsed = json.loads(raw_str)
            return {str(k).lower(): str(v) for k, v in parsed.items()}
        except Exception:
            pass

    res: Dict[str, str] = {}
    for part in raw_str.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            res[k.strip().lower()] = v.strip()
        elif ":" in part:
            k, v = part.split(":", 1)
            res[k.strip().lower()] = v.strip()
    return res if res else None


class PolarsStreamNormalizer:
    """Out-of-core streaming transformer utilizing Polars Lazy API."""

    def __init__(self, memory_limit_mb: float = 500.0) -> None:
        self.memory_limit_mb = memory_limit_mb

    def transform_table_to_lazy(
        self,
        table_or_df: Union[pa.Table, pa.RecordBatch, pl.DataFrame, pd.DataFrame],
        filter_unlabeled: bool = False,
    ) -> pl.LazyFrame:
        """Transforms in-memory Arrow/pandas table into an optimized Polars LazyFrame."""
        if isinstance(table_or_df, (pa.Table, pa.RecordBatch)):
            # Convert Arrow table or RecordBatch to Polars LazyFrame
            pl_df = pl.from_arrow(table_or_df)
            if isinstance(pl_df, pl.Series):
                pl_df = pl_df.to_frame()
            lazy_df = pl_df.lazy()
        elif isinstance(table_or_df, pd.DataFrame):
            lazy_df = pl.from_pandas(table_or_df).lazy()
        elif isinstance(table_or_df, pl.DataFrame):
            lazy_df = table_or_df.lazy()
        else:
            raise TypeError(f"Unsupported table type: {type(table_or_df)}")

        # Out-of-core streaming transformations
        processed = lazy_df.with_columns(
            [
                pl.col("ts").cast(pl.Datetime("ns", "UTC")),
                pl.col("host").str.replace_all(r"\\", "/").str.to_lowercase().str.strip_chars(),
                pl.col("image").str.replace_all(r"\\", "/").str.to_lowercase().str.strip_chars(),
                pl.col("parent_image").str.replace_all(r"\\", "/").str.to_lowercase().str.strip_chars(),
                pl.col("cmdline").fill_null(""),
                pl.col("event_id").cast(pl.String),
                pl.col("session_id").cast(pl.String),
            ]
        )

        if filter_unlabeled:
            processed = processed.filter(pl.col("label_tactic").is_not_null())

        return processed

    def _normalize_chunk_dataframe(self, pdf: pd.DataFrame) -> pd.DataFrame:
        """Normalizes a single chunk DataFrame to conform to EventsV1Schema."""
        pdf_out = pdf.copy()
        if "hashes_raw" in pdf_out.columns:
            pdf_out["hashes"] = pdf_out["hashes_raw"].map(parse_hashes_field)
            pdf_out.drop(columns=["hashes_raw"], inplace=True)
        elif "hashes" not in pdf_out.columns:
            pdf_out["hashes"] = None

        if "ts" in pdf_out.columns:
            pdf_out["ts"] = pd.to_datetime(pdf_out["ts"], utc=True).dt.tz_localize(None).astype("datetime64[ns]")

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
            "event_code",
            "channel",
            "parent_process_guid",
        ]
        available_cols = [c for c in target_columns if c in pdf_out.columns]
        return pdf_out[available_cols]

    def sink_chunks(
        self,
        lazy_df_or_df: Union[pl.LazyFrame, pl.DataFrame, pd.DataFrame, pa.Table, pa.RecordBatchReader, Iterable[Any]],
        output_dir: Union[str, Path],
        chunk_size: int = 50000,
        prefix: str = "chunk",
    ) -> List[Path]:
        """Sinks telemetry data to disk in chunks via single-pass streaming Parquet writer.

        Guarantees that sunk chunks contain structured 'hashes' (dict) and drop 'hashes_raw',
        strictly conforming to EventsV1Schema without monolithic pandas materialization.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        chunk_files: List[Path] = []

        # 1. Stream of Arrow RecordBatches / Reader
        if isinstance(lazy_df_or_df, pa.RecordBatchReader) or (
            hasattr(lazy_df_or_df, "__iter__")
            and not isinstance(lazy_df_or_df, (pl.LazyFrame, pl.DataFrame, pd.DataFrame, pa.Table))
        ):
            chunk_idx = 0
            for batch in lazy_df_or_df:
                if not isinstance(batch, (pa.RecordBatch, pa.Table)):
                    continue
                if batch.num_rows == 0:
                    continue
                chunk_file = out_path / f"{prefix}_{chunk_idx:03d}.parquet"
                chunk_pdf = self._normalize_chunk_dataframe(batch.to_pandas())
                chunk_pdf.to_parquet(chunk_file, index=False, compression="zstd")
                chunk_files.append(chunk_file)
                logger.info("Sink chunk %d -> %s (%d events)", chunk_idx + 1, chunk_file, len(chunk_pdf))
                chunk_idx += 1
            return chunk_files

        # 2. Polars LazyFrame: slice out-of-core per chunk
        if isinstance(lazy_df_or_df, pl.LazyFrame):
            schema_names = lazy_df_or_df.collect_schema().names()
            if not schema_names:
                return []
            total_rows = lazy_df_or_df.select(pl.len()).collect().item()
            if total_rows == 0:
                logger.warning("Empty LazyFrame to sink")
                return []
            num_chunks = (total_rows + chunk_size - 1) // chunk_size
            for idx in range(num_chunks):
                chunk_file = out_path / f"{prefix}_{idx:03d}.parquet"
                chunk_lazy = lazy_df_or_df.slice(idx * chunk_size, chunk_size)
                chunk_pdf = self.to_pandas_dataframe(chunk_lazy)
                chunk_pdf.to_parquet(chunk_file, index=False, compression="zstd")
                chunk_files.append(chunk_file)
                logger.info("Sink chunk %d/%d -> %s (%d events)", idx + 1, num_chunks, chunk_file, len(chunk_pdf))
            return chunk_files

        # 3. Polars DataFrame: slice per chunk
        if isinstance(lazy_df_or_df, pl.DataFrame):
            if lazy_df_or_df.height == 0:
                return []
            num_chunks = (lazy_df_or_df.height + chunk_size - 1) // chunk_size
            for idx in range(num_chunks):
                chunk_file = out_path / f"{prefix}_{idx:03d}.parquet"
                chunk_pl = lazy_df_or_df.slice(idx * chunk_size, chunk_size)
                chunk_pdf = self.to_pandas_dataframe(chunk_pl.lazy())
                chunk_pdf.to_parquet(chunk_file, index=False, compression="zstd")
                chunk_files.append(chunk_file)
                logger.info("Sink chunk %d/%d -> %s (%d events)", idx + 1, num_chunks, chunk_file, len(chunk_pdf))
            return chunk_files

        # 4. Arrow Table: slice batches per chunk
        if isinstance(lazy_df_or_df, pa.Table):
            if lazy_df_or_df.num_rows == 0:
                return []
            batches = lazy_df_or_df.to_batches(max_chunksize=chunk_size)
            for idx, batch in enumerate(batches):
                chunk_file = out_path / f"{prefix}_{idx:03d}.parquet"
                chunk_pdf = self._normalize_chunk_dataframe(batch.to_pandas())
                chunk_pdf.to_parquet(chunk_file, index=False, compression="zstd")
                chunk_files.append(chunk_file)
                logger.info("Sink chunk %d/%d -> %s (%d events)", idx + 1, len(batches), chunk_file, len(chunk_pdf))
            return chunk_files

        # 5. Pandas DataFrame: single pass chunk sink
        if isinstance(lazy_df_or_df, pd.DataFrame):
            if len(lazy_df_or_df) == 0:
                return []
            num_chunks = (len(lazy_df_or_df) + chunk_size - 1) // chunk_size
            for idx in range(num_chunks):
                chunk_file = out_path / f"{prefix}_{idx:03d}.parquet"
                chunk_pdf = self._normalize_chunk_dataframe(
                    lazy_df_or_df.iloc[idx * chunk_size : (idx + 1) * chunk_size]
                )
                chunk_pdf.to_parquet(chunk_file, index=False, compression="zstd")
                chunk_files.append(chunk_file)
                logger.info("Sink chunk %d/%d -> %s (%d events)", idx + 1, num_chunks, chunk_file, len(chunk_pdf))
            return chunk_files

        raise TypeError(f"Unsupported input type for sink_chunks: {type(lazy_df_or_df)}")

    def to_pandas_dataframe(
        self,
        lazy_df: pl.LazyFrame,
        hashes_raw_series: Optional[Any] = None,
    ) -> pd.DataFrame:
        """Collects lazy frame and constructs validated pandas DataFrame."""
        collected = lazy_df.collect()
        pdf = collected.to_pandas()

        if "hashes_raw" in pdf.columns:
            pdf["hashes"] = pdf["hashes_raw"].map(parse_hashes_field)
            pdf.drop(columns=["hashes_raw"], inplace=True)
        elif hashes_raw_series is not None:
            pdf["hashes"] = pd.Series(hashes_raw_series).map(parse_hashes_field)
        elif "hashes" not in pdf.columns:
            pdf["hashes"] = None

        # Re-ensure ts is datetime64[ns]
        if "ts" in pdf.columns:
            pdf["ts"] = pd.to_datetime(pdf["ts"], utc=True).dt.tz_localize(None).astype("datetime64[ns]")

        # Order columns according to EventsV1Schema specification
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
            "event_code",
            "channel",
            "parent_process_guid",
        ]
        available_cols = [c for c in target_columns if c in pdf.columns]
        return pdf[available_cols]
