"""Tests for R08: KaggleDatasetSource compute-plane ingestion and S3-to-Kaggle staging bridge."""

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.sync_garage_to_kaggle_dataset import (
    generate_kaggle_metadata,
)
from scripts.sync_garage_to_kaggle_dataset import (
    main as sync_cli_main,
)
from soc_agent.data.kaggle_source import (
    KaggleDatasetSource,
    resolve_compute_plane_dataset_path,
)


@pytest.fixture
def sample_parquet_file(tmp_path: Path):
    """Creates a local fixture Parquet file."""
    file_path = tmp_path / "tactics_v1.parquet"
    df = pd.DataFrame(
        [{"id": i, "tactic": f"TA000{i % 5}", "msg": f"event {i}"} for i in range(120)]
    )
    table = pa.Table.from_pandas(df)
    pq.write_table(table, file_path, row_group_size=40)
    return file_path


def test_r08_kaggle_mount_resolution_precedence(tmp_path: Path, sample_parquet_file: Path):
    """Asserts that /kaggle/input/<dataset>/... takes precedence over local staging."""
    fake_kaggle_root = tmp_path / "kaggle_input"
    fake_staging_root = tmp_path / "staging"

    kaggle_dataset_dir = fake_kaggle_root / "soc-telemetry-parquet"
    kaggle_dataset_dir.mkdir(parents=True)
    fake_kaggle_file = kaggle_dataset_dir / "tactics_v1.parquet"
    fake_kaggle_file.write_bytes(sample_parquet_file.read_bytes())

    staging_file = fake_staging_root / "tactics_v1.parquet"
    fake_staging_root.mkdir(parents=True)
    staging_file.write_bytes(b"staging_dummy_bytes")

    source = KaggleDatasetSource(
        dataset_name="soc-telemetry-parquet",
        staging_dir=fake_staging_root,
        kaggle_input_root=fake_kaggle_root,
    )

    resolved = source.resolve_path("tactics_v1.parquet")
    assert resolved == fake_kaggle_file
    assert source.is_kaggle_mounted("tactics_v1.parquet")


def test_r08_fallback_to_local_staging(tmp_path: Path, sample_parquet_file: Path):
    """Asserts that if Kaggle input does not exist, loader resolves to staging directory."""
    empty_kaggle_root = tmp_path / "non_existent_kaggle"
    staging_root = tmp_path / "staging"
    staging_root.mkdir(parents=True)
    staged_file = staging_root / "tactics_v1.parquet"
    staged_file.write_bytes(sample_parquet_file.read_bytes())

    source = KaggleDatasetSource(
        dataset_name="soc-telemetry-parquet",
        staging_dir=staging_root,
        kaggle_input_root=empty_kaggle_root,
    )

    assert not source.is_kaggle_mounted()
    resolved = source.resolve_path("tactics_v1.parquet")
    assert resolved == staged_file

    # Also test module-level helper function directly
    helper_resolved = resolve_compute_plane_dataset_path(
        dataset_name="soc-telemetry-parquet",
        filename="tactics_v1.parquet",
        staging_fallback_dir=staging_root,
        kaggle_input_root=empty_kaggle_root,
    )
    assert helper_resolved == staged_file


def test_r08_kaggle_source_parquet_streaming(tmp_path: Path, sample_parquet_file: Path):
    """Asserts that KaggleDatasetSource streams Parquet in batches without VPN requirement."""
    staging_root = tmp_path / "staging"
    staging_root.mkdir(parents=True)
    staged_file = staging_root / "tactics_v1.parquet"
    staged_file.write_bytes(sample_parquet_file.read_bytes())

    source = KaggleDatasetSource(
        dataset_name="soc-telemetry-parquet",
        staging_dir=staging_root,
        kaggle_input_root=tmp_path / "no_kaggle",
    )

    # 1. Batch streaming
    batches = list(source.iter_parquet_batches("tactics_v1.parquet", batch_size=50))
    assert len(batches) == 3
    assert sum(len(b) for b in batches) == 120

    # 2. DataFrame iteration
    dfs = list(source.iter_parquet_dataframes("tactics_v1.parquet", batch_size=60))
    assert len(dfs) == 2
    assert isinstance(dfs[0], pd.DataFrame)
    assert len(dfs[0]) == 60

    # 3. Full DataFrame load
    full_df = source.read_dataframe("tactics_v1.parquet")
    assert len(full_df) == 120
    assert "tactic" in full_df.columns


def test_r08_missing_file_raises_not_found(tmp_path: Path):
    """Asserts that resolve_path raises FileNotFoundError when must_exist=True and file is absent."""
    source = KaggleDatasetSource(
        dataset_name="soc-telemetry-parquet",
        staging_dir=tmp_path / "staging",
        kaggle_input_root=tmp_path / "kaggle",
    )
    with pytest.raises(FileNotFoundError):
        source.resolve_path("non_existent.parquet", must_exist=True)


def test_r08_generate_kaggle_metadata(tmp_path: Path):
    """Asserts that generate_kaggle_metadata outputs a valid dataset-metadata.json file."""
    staging_dir = tmp_path / "staging_meta"
    meta_path = generate_kaggle_metadata(
        staging_dir=staging_dir,
        owner_slug="mainz24",
        dataset_name="soc-telemetry-parquet",
        title="SOC Telemetry Parquet Dataset",
    )
    assert meta_path.exists()
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["id"] == "mainz24/soc-telemetry-parquet"
    assert meta["title"] == "SOC Telemetry Parquet Dataset"
    assert meta["licenses"] == [{"name": "CC0-1.0"}]


def test_r08_sync_cli_dry_run(tmp_path: Path):
    """Asserts that scripts/sync_garage_to_kaggle_dataset.py runs cleanly in dry-run mode."""
    staging_dir = tmp_path / "cli_staging"
    rc = sync_cli_main(
        [
            "--staging-dir",
            str(staging_dir),
            "--dataset-name",
            "soc-telemetry-parquet",
            "--key",
            "processed/tactics_v1.parquet",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert (staging_dir / "dataset-metadata.json").exists()
