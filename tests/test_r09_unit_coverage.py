"""Unit tests maximizing coverage for normalizer.py, normalizer_duckdb.py, and upload_to_kaggle.py."""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from scripts.upload_to_kaggle import generate_dataset_metadata, upload_dataset
from scripts.upload_to_kaggle import main as upload_cli_main
from soc_agent.data import normalizer
from soc_agent.data.normalizer import compute_parquet_hash, resolve_input_source
from soc_agent.data.normalizer_duckdb import DuckDBNormalizer, load_label_map, uuid5_soc
from soc_agent.data.normalizer_polars import parse_hashes_field


def test_compute_parquet_hash_file_and_errors(tmp_path: Path):
    """Test compute_parquet_hash with file path, Polars DataFrame, and missing file."""
    test_parquet = tmp_path / "test.parquet"
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    df.to_parquet(test_parquet)

    h_file = compute_parquet_hash(test_parquet)
    assert h_file.startswith("sha256:")

    # Polars dataframe
    pldf = pl.DataFrame(df)
    h_pl = compute_parquet_hash(pldf)
    assert h_pl.startswith("sha256:")

    # Non-existent file
    with pytest.raises(FileNotFoundError):
        compute_parquet_hash(tmp_path / "non_existent.parquet")


def test_resolve_input_source_kaggle_and_local(tmp_path: Path):
    """Test resolve_input_source for kaggle: URI and local paths."""
    resolved_local = resolve_input_source(tmp_path / "file.ndjson")
    assert resolved_local == tmp_path / "file.ndjson"

    resolved_kaggle = resolve_input_source("kaggle:mainz24/soc-telemetry-raw")
    assert "soc-telemetry-raw" in str(resolved_kaggle)


def test_normalise_with_output_dataset_and_upload_mock(tmp_path: Path):
    """Test normalise when output_dataset is provided, verifying packaging and upload hook."""
    input_fixture = "tests/fixtures/mordor_sample.ndjson"
    target_dataset = "kaggle:mainz24/soc-dsl-parquet"

    out_dir = tmp_path / "soc-dsl-parquet"
    with patch("scripts.upload_to_kaggle.upload_dataset", return_value=True) as mock_upload:
        df = normalizer.normalise(
            input_source=input_fixture,
            output_path=out_dir,
            output_dataset=target_dataset,
            schema_version="events_v1",
            chunk_size=50,
            validate=True,
        )
        assert len(df) == 100
        assert mock_upload.called


def test_normalise_peak_memory_warning(tmp_path: Path):
    """Test normalise logs warning when peak memory exceeds limit."""
    input_fixture = "tests/fixtures/mordor_sample.ndjson"
    with patch("tracemalloc.get_traced_memory", return_value=(0, 600 * 1024 * 1024)):
        with patch("soc_agent.data.normalizer.logger.warning") as mock_warn:
            normalizer.normalise(
                input_source=input_fixture,
                peak_memory_limit_mb=500.0,
                validate=False,
            )
            assert any("exceeded memory limit" in str(call) for call in mock_warn.call_args_list)


def test_normalise_validation_error_raises():
    """Test normalise raises when validation fails."""
    with patch("soc_agent.data.normalizer.EventsV1Schema.validate", side_effect=ValueError("Schema violated")):
        with pytest.raises(ValueError, match="Schema violated"):
            normalizer.normalise("tests/fixtures/mordor_sample.ndjson", validate=True)


def test_duckdb_normalizer_uuid5_empty():
    """Test uuid5_soc with empty and None content."""
    assert uuid5_soc("") != ""
    assert uuid5_soc(None) != ""


def test_load_label_map_corrupted_file(tmp_path: Path):
    """Test load_label_map falls back when JSON file is invalid."""
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("invalid-json{", encoding="utf-8")
    loaded = load_label_map(bad_json)
    assert len(loaded) > 0
    assert "T1059.001" in loaded


def test_duckdb_extract_from_arrow_table():
    """Test DuckDBNormalizer when input is already a pyarrow.Table."""
    nd = DuckDBNormalizer()
    arrow_in = pa.Table.from_pydict({
        "host": ["srv1"],
        "image": ["cmd.exe"],
        "cmdline": ["dir"],
        "parent_image": ["explorer.exe"],
        "ts": ["2026-10-14 12:00:00"],
        "hashes": ["MD5=111"],
        "session_id": ["sess1"],
        "mitre_attack_technique": ["T1059.001"],
    })
    table_out = nd.extract_table(arrow_in)
    assert table_out.num_rows == 1
    assert "event_id" in table_out.column_names


def test_duckdb_extract_from_directories(tmp_path: Path):
    """Test DuckDBNormalizer handling directories with parquet, ndjson, or empty."""
    nd = DuckDBNormalizer()

    # 1. Directory with parquet
    dir_pq = tmp_path / "dir_parquet"
    dir_pq.mkdir()
    df = pd.DataFrame({
        "Computer": ["host1"],
        "Image": ["cmd.exe"],
        "CommandLine": ["echo 1"],
        "ParentImage": ["explorer.exe"],
        "TimeCreated": ["2026-10-14 12:00:00"],
    })
    df.to_parquet(dir_pq / "data.parquet")
    res_pq = nd.extract_table(dir_pq)
    assert res_pq.num_rows == 1

    # 2. Directory with ndjson
    dir_nd = tmp_path / "dir_ndjson"
    dir_nd.mkdir()
    (dir_nd / "data.ndjson").write_text('{"Computer": "host2", "ts": "2026-10-14 12:00:00"}\n', encoding="utf-8")
    res_nd = nd.extract_table(dir_nd)
    assert res_nd.num_rows == 1

    # 3. Empty directory
    dir_empty = tmp_path / "dir_empty"
    dir_empty.mkdir()
    with pytest.raises(FileNotFoundError):
        nd.extract_table(dir_empty)


def test_parse_hashes_edge_cases():
    """Test parse_hashes_field for diverse string and dictionary formats."""
    assert parse_hashes_field(None) is None
    assert parse_hashes_field("") is None
    assert parse_hashes_field("none") is None
    assert parse_hashes_field("null") is None
    assert parse_hashes_field({"MD5": "abc"}) == {"md5": "abc"}
    assert parse_hashes_field('{"SHA256": "xyz"}') == {"sha256": "xyz"}
    assert parse_hashes_field("MD5:123,SHA256:456") == {"md5": "123", "sha256": "456"}
    assert parse_hashes_field("invalid_format_without_delimiter") is None


def test_upload_to_kaggle_module(tmp_path: Path):
    """Test upload_to_kaggle helpers, dry-run, and metadata generation."""
    staging = tmp_path / "staging_kaggle"
    meta_p = generate_dataset_metadata(staging, "mainz24/soc-dsl-parquet", "SOC DSL Parquet")
    assert meta_p.exists()

    # Dry-run
    ok = upload_dataset(staging, "mainz24/soc-dsl-parquet", dry_run=True)
    assert ok is True

    # Missing directory
    fail = upload_dataset(tmp_path / "non_existent_staging", dry_run=False)
    assert fail is False

    # CLI main dry run
    rc = upload_cli_main(["--staging-dir", str(staging), "--dataset-slug", "mainz24/soc-dsl-parquet", "--dry-run"])
    assert rc == 0


def test_upload_dataset_refuses_live_upload_in_pytest(tmp_path: Path, monkeypatch):
    """Safety guard: upload_dataset refuses live upload under pytest unless explicitly opted in."""
    staging = tmp_path / "staging_guard"
    staging.mkdir()
    (staging / "chunk_000.parquet").write_bytes(b"PAR1")

    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/test_r09_unit_coverage.py::test_guard")
    monkeypatch.delenv("SOC_ALLOW_LIVE_UPLOAD_IN_TESTS", raising=False)

    with patch("scripts.upload_to_kaggle.subprocess.run") as mock_run:
        ok = upload_dataset(staging, "x/y", dry_run=False)
        assert ok is False
        mock_run.assert_not_called()


def test_coverage_edge_cases(tmp_path: Path):
    """Test edge cases across normalizer, duckdb, polars, schema, and provenance."""
    from soc_agent.data.normalizer_polars import PolarsStreamNormalizer
    from soc_agent.data.provenance import get_git_commit
    from soc_agent.data.schema import validate_events_v1

    # 1. normalizer_polars: filter_unlabeled, empty frame, unsupported type, colon hash
    polars_eng = PolarsStreamNormalizer()
    df_sample = pd.DataFrame({
        "event_id": ["e1", "e2"],
        "ts": [pd.Timestamp.now(), pd.Timestamp.now()],
        "host": ["H1", "H2"],
        "image": ["I1", "I2"],
        "cmdline": ["c1", "c2"],
        "parent_image": ["p1", "p2"],
        "session_id": ["s1", "s2"],
        "label_tactic": ["T01", None],
    })
    lazy_filtered = polars_eng.transform_table_to_lazy(df_sample, filter_unlabeled=True)
    res_filtered = polars_eng.to_pandas_dataframe(lazy_filtered)
    assert len(res_filtered) == 1

    # Empty frame sink
    empty_lazy = pl.DataFrame({"a": []}).lazy()
    assert polars_eng.sink_chunks(empty_lazy, tmp_path / "empty_out") == []

    # Unsupported table type
    with pytest.raises(TypeError):
        polars_eng.transform_table_to_lazy("invalid_type")  # type: ignore

    # schema.py: invalid object type & validate_events_v1 helper
    with pytest.raises(TypeError):
        validate_events_v1([1, 2, 3])

    # provenance.py: git commit fallback
    with patch("subprocess.check_output", side_effect=Exception("no git")):
        commit = get_git_commit()
        assert commit == "5778549"

    # normalizer.py: kaggle dirs existing
    with patch("pathlib.Path.exists", return_value=True):
        assert "soc-telemetry-raw" in str(resolve_input_source("kaggle:mainz24/soc-telemetry-raw"))

    # normalizer.py: upload failure warning
    with patch("scripts.upload_to_kaggle.upload_dataset", side_effect=Exception("network down")):
        normalizer.normalise(
            "tests/fixtures/mordor_sample.ndjson",
            output_path=tmp_path / "ds",
            output_dataset="kaggle:test/ds",
        )
