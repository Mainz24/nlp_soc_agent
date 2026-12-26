"""Integration tests for end-to-end normalisation pipeline (R09)."""

import json
from pathlib import Path

from scripts.normalise import main as normalise_cli_main
from soc_agent.data import normalizer
from soc_agent.data.schema import EventsV1Schema


def test_r09_full_pipeline():
    """End-to-end: Mordor fixture → normalise → validate → assert content."""
    mordor_fixture = "tests/fixtures/mordor_sample.ndjson"
    output_df = normalizer.normalise(mordor_fixture)

    # Validate schema
    EventsV1Schema.validate(output_df)

    # Check content
    assert len(output_df) == 100  # 100 events in fixture
    assert output_df["label_tactic"].notna().all()  # All labeled
    assert output_df["event_id"].is_unique  # Unique event IDs
    assert (output_df["session_id"].str.len() > 0).all()


def test_r09_evtx_samples_pipeline():
    """End-to-end: EVTX fixture → normalise → validate → assert content."""
    evtx_fixture = "tests/fixtures/evtx_attack_samples.parquet"
    output_df = normalizer.normalise(evtx_fixture)

    EventsV1Schema.validate(output_df)
    assert len(output_df) == 50
    assert output_df["event_id"].is_unique
    assert output_df["label_tactic"].notna().all()


def test_r09_pipeline_chunked_output_and_provenance(tmp_path: Path):
    """Asserts that chunked sinking produces expected files, schema, and provenance metadata."""
    mordor_fixture = "tests/fixtures/mordor_sample.ndjson"
    out_dir = tmp_path / "normalized_dataset"

    normalizer.normalise(
        input_source=mordor_fixture,
        output_path=out_dir,
        schema_version="events_v1",
        chunk_size=30,
        validate=True,
    )

    # 1. Chunks
    events_dir = out_dir / "events_v1"
    assert events_dir.is_dir()
    chunk_files = sorted(events_dir.glob("chunk_*.parquet"))
    assert len(chunk_files) == 4  # 100 events / 30 = 4 chunks (30, 30, 30, 10)

    import pandas as pd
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
    reconstructed_rows = 0
    for chunk_file in chunk_files:
        chunk_df = pd.read_parquet(chunk_file)
        EventsV1Schema.validate(chunk_df)
        assert list(chunk_df.columns) == target_columns
        assert "hashes_raw" not in chunk_df.columns
        reconstructed_rows += len(chunk_df)
    assert reconstructed_rows == 100

    # 2. Metadata files
    meta_dir = out_dir / "metadata"
    assert meta_dir.is_dir()
    assert (meta_dir / "schema_v1.json").is_file()
    assert (meta_dir / "label_map.json").is_file()
    assert (meta_dir / "provenance.json").is_file()

    # 3. Readme
    readme = out_dir / "README.md"
    assert readme.is_file()
    assert "events_v1" in readme.read_text(encoding="utf-8")

    # 4. Verify provenance content
    with open(meta_dir / "provenance.json", "r", encoding="utf-8") as f:
        prov = json.load(f)
    assert prov["schema_version"] == "events_v1"
    assert prov["total_events"] == 100
    assert prov["total_chunks"] == 4
    assert "source_datasets" in prov
    assert "git_commit" in prov


def test_r09_cli_invocation_dry_run(tmp_path: Path, monkeypatch):
    """Asserts that scripts/normalise.py runs cleanly from CLI without live upload."""
    monkeypatch.delenv("DATA_OUTPUT_DATASET", raising=False)
    called = []

    def _stub_upload(*args, **kwargs):
        called.append((args, kwargs))
        return True

    monkeypatch.setattr("scripts.upload_to_kaggle.upload_dataset", _stub_upload)

    out_dir = tmp_path / "cli_output"
    rc = normalise_cli_main(
        [
            "--input-source",
            "tests/fixtures/mordor_sample.ndjson",
            "--output-path",
            str(out_dir),
            "--output-dataset",
            "",
            "--schema-version",
            "events_v1",
            "--chunk-size",
            "50",
            "--validate",
        ]
    )
    assert rc == 0
    assert (out_dir / "events_v1" / "chunk_000.parquet").exists()
    assert called == []


def test_r09_cli_hydra_config_invocation(tmp_path: Path, monkeypatch):
    """Asserts that scripts/normalise.py successfully loads defaults from Hydra normaliser.yaml."""
    monkeypatch.delenv("DATA_OUTPUT_DATASET", raising=False)
    called = []

    def _stub_upload(*args, **kwargs):
        called.append((args, kwargs))
        return True

    monkeypatch.setattr("scripts.upload_to_kaggle.upload_dataset", _stub_upload)

    out_dir = tmp_path / "cli_hydra_out"
    rc = normalise_cli_main(
        [
            "--config-name",
            "normaliser",
            "--input-source",
            "tests/fixtures/mordor_sample.ndjson",
            "--output-path",
            str(out_dir),
            "--output-dataset",
            "",
            "--chunk-size",
            "25",
        ]
    )
    assert rc == 0
    assert (out_dir / "events_v1" / "chunk_000.parquet").exists()
    assert (out_dir / "events_v1" / "chunk_003.parquet").exists()
    assert (out_dir / "metadata" / "provenance.json").exists()
    assert called == []


def test_r09_cli_hydra_normaliser_does_not_upload_by_default(tmp_path: Path, monkeypatch):
    """Regression: Hydra normaliser config must not invoke upload_dataset when DATA_OUTPUT_DATASET is empty."""
    monkeypatch.setenv("DATA_OUTPUT_DATASET", "")
    called = []

    def _stub_upload(*args, **kwargs):
        called.append((args, kwargs))
        return True

    monkeypatch.setattr("scripts.upload_to_kaggle.upload_dataset", _stub_upload)

    out_dir = tmp_path / "cli_hydra_no_upload"
    rc = normalise_cli_main(
        [
            "--config-name",
            "normaliser",
            "--input-source",
            "tests/fixtures/mordor_sample.ndjson",
            "--output-path",
            str(out_dir),
            "--chunk-size",
            "50",
        ]
    )
    assert rc == 0
    assert (out_dir / "events_v1" / "chunk_000.parquet").exists()
    assert called == []
