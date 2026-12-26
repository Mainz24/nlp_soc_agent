"""Kaggle Dataset Ingestion Loader for Compute Plane (Kaggle / Colab).

Enables reading Parquet data mounted under /kaggle/input/<dataset_name>/ or from
a local staging fallback directory without requiring VPN access to Garage S3.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterator, List, Optional

logger = logging.getLogger("nlp_soc.kaggle_source")

DEFAULT_DATASET_NAME = "soc-telemetry-parquet"
DEFAULT_STAGING_DIR = "data/staging"
DEFAULT_KAGGLE_INPUT_DIR = "/kaggle/input"


def resolve_compute_plane_dataset_path(
    dataset_name: str = DEFAULT_DATASET_NAME,
    filename: str = "tactics_v1.parquet",
    staging_fallback_dir: str | Path = DEFAULT_STAGING_DIR,
    kaggle_input_root: str | Path = DEFAULT_KAGGLE_INPUT_DIR,
) -> Path:
    """Resolves the dataset path on the Compute Plane (Kaggle/Colab).

    Because Garage S3 is on the private VPN (10.20.0.6:3900), Kaggle batch runners
    mount the dataset directly via Kaggle Datasets (/kaggle/input/...) without VPN egress.
    Falls back to local staging directory if not running in Kaggle mount.
    """
    kaggle_mount = Path(kaggle_input_root) / dataset_name / filename
    if kaggle_mount.exists():
        logger.info("Detected Kaggle Dataset mount: %s", kaggle_mount)
        return kaggle_mount

    # Check direct filename in staging directory
    staging_dir = Path(staging_fallback_dir)
    candidate_1 = staging_dir / filename
    if candidate_1.exists():
        logger.info("Using local staging path: %s", candidate_1)
        return candidate_1

    # Check nested dataset_name in staging directory
    candidate_2 = staging_dir / dataset_name / filename
    if candidate_2.exists():
        logger.info("Using nested local staging path: %s", candidate_2)
        return candidate_2

    # Default fallback
    logger.info("Target dataset not found; falling back to: %s", candidate_1)
    return candidate_1


class KaggleDatasetSource:
    """Ingestion loader reading Parquet data from mounted Kaggle Datasets or staging."""

    def __init__(
        self,
        dataset_name: str = DEFAULT_DATASET_NAME,
        staging_dir: str | Path = DEFAULT_STAGING_DIR,
        kaggle_input_root: str | Path = DEFAULT_KAGGLE_INPUT_DIR,
    ) -> None:
        self.dataset_name = dataset_name
        self.staging_dir = Path(staging_dir)
        self.kaggle_input_root = Path(kaggle_input_root)

    def is_kaggle_mounted(self, filename: Optional[str] = None) -> bool:
        """Returns True if running under Kaggle environment with mounted dataset."""
        dataset_dir = self.kaggle_input_root / self.dataset_name
        if filename:
            return (dataset_dir / filename).exists()
        return dataset_dir.is_dir()

    def resolve_path(self, filename: str, must_exist: bool = False) -> Path:
        """Resolves file path to mounted Kaggle directory or local staging directory."""
        resolved = resolve_compute_plane_dataset_path(
            dataset_name=self.dataset_name,
            filename=filename,
            staging_fallback_dir=self.staging_dir,
            kaggle_input_root=self.kaggle_input_root,
        )
        if must_exist and not resolved.exists():
            raise FileNotFoundError(
                f"Dataset file '{filename}' could not be found at Kaggle mount "
                f"({self.kaggle_input_root / self.dataset_name / filename}) or local staging ({self.staging_dir / filename})."
            )
        return resolved

    def iter_parquet_batches(
        self,
        filename: str,
        batch_size: int = 10000,
        columns: Optional[List[str]] = None,
    ) -> Iterator[Any]:
        """Streams PyArrow RecordBatches from resolved Parquet file.

        Ensures low memory footprint (< 500 MB peak RSS) when reading large datasets.
        """
        import pyarrow.parquet as pq

        path = self.resolve_path(filename, must_exist=True)
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
            yield batch

    def iter_parquet_dataframes(
        self,
        filename: str,
        batch_size: int = 10000,
        columns: Optional[List[str]] = None,
    ) -> Iterator[Any]:
        """Streams pandas DataFrames from resolved Parquet file."""
        for batch in self.iter_parquet_batches(
            filename=filename,
            batch_size=batch_size,
            columns=columns,
        ):
            yield batch.to_pandas()

    def read_dataframe(
        self,
        filename: str,
        columns: Optional[List[str]] = None,
    ) -> Any:
        """Reads complete Parquet dataset as pandas DataFrame."""
        import pandas as pd

        path = self.resolve_path(filename, must_exist=True)
        return pd.read_parquet(path, columns=columns)
