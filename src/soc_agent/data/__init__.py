"""Data loading and ingestion abstractions for NLP SOC Agent."""

from __future__ import annotations

from typing import Any

from soc_agent.data.kaggle_source import (
    KaggleDatasetSource,
    resolve_compute_plane_dataset_path,
)

__all__ = [
    "GarageS3Source",
    "S3RangeReader",
    "get_garage_s3_client",
    "fetch_dataset_from_garage",
    "KaggleDatasetSource",
    "resolve_compute_plane_dataset_path",
    "build_dataset",
    "parse_mordor_yaml",
    "extract_evtx_path_metadata",
]


def __getattr__(name: str) -> Any:
    if name == "build_dataset":
        from soc_agent.data.dataset_builder import build_dataset

        return build_dataset
    if name in ("extract_evtx_path_metadata", "parse_mordor_yaml"):
        from soc_agent.data import normalizer_duckdb

        return getattr(normalizer_duckdb, name)
    if name in (
        "GarageS3Source",
        "S3RangeReader",
        "fetch_dataset_from_garage",
        "get_garage_s3_client",
    ):
        from soc_agent.data import s3_client

        return getattr(s3_client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
