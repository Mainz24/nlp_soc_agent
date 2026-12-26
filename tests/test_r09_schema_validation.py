"""Unit tests for R09.1 and R09.4: events_v1 Pandera schema validation."""

from pathlib import Path

import pandas as pd
import pandera as pa
import pytest

from soc_agent.data.schema import EventsV1Schema, get_schema_v1_metadata


def load_fixture(path: str | Path) -> pd.DataFrame:
    """Loads Parquet or NDJSON test fixture into pandas DataFrame."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Fixture not found: {p}")
    if p.suffix in (".parquet", ".pq"):
        return pd.read_parquet(p)
    elif p.suffix in (".ndjson", ".json"):
        return pd.read_json(p, lines=True)
    raise ValueError(f"Unsupported fixture format: {p.suffix}")


def test_r09_schema_validation():
    """Validate events_v1 schema with pandera."""
    fixture_df = load_fixture("tests/fixtures/events_v1_sample.parquet")
    validated = EventsV1Schema.validate(fixture_df)
    assert validated is not None
    assert len(validated) == len(fixture_df)


def test_r09_schema_column_specifications():
    """Verify all R09.1 mandatory column types and metadata."""
    fixture_df = load_fixture("tests/fixtures/events_v1_sample.parquet")
    validated = EventsV1Schema.validate(fixture_df)

    expected_columns = [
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
    ]
    for col in expected_columns:
        assert col in validated.columns, f"Missing required column: {col}"

    assert pd.api.types.is_datetime64_any_dtype(validated["ts"])
    assert pd.api.types.is_string_dtype(validated["event_id"])
    assert pd.api.types.is_string_dtype(validated["host"])
    assert pd.api.types.is_string_dtype(validated["image"])
    assert pd.api.types.is_string_dtype(validated["cmdline"])
    assert pd.api.types.is_string_dtype(validated["parent_image"])
    assert pd.api.types.is_string_dtype(validated["session_id"])


def test_r09_schema_fail_fast_on_invalid_data():
    """Asserts fail-fast schema rejection when required columns or types violate events_v1."""
    fixture_df = load_fixture("tests/fixtures/events_v1_sample.parquet")

    # Missing mandatory column
    invalid_df_missing = fixture_df.drop(columns=["event_id"])
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        EventsV1Schema.validate(invalid_df_missing)

    # Invalid timestamp type
    invalid_df_ts = fixture_df.copy()
    invalid_df_ts["ts"] = "invalid_timestamp_string"
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        EventsV1Schema.validate(invalid_df_ts)

    # Extra unexpected column (strict=True)
    invalid_df_extra = fixture_df.copy()
    invalid_df_extra["unregistered_rogue_col"] = 1234
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        EventsV1Schema.validate(invalid_df_extra)


def test_r09_schema_metadata_export():
    """Asserts that schema metadata contains all 12 R09 columns."""
    meta = get_schema_v1_metadata()
    assert meta["schema_version"] == "events_v1"
    cols = meta["columns"]
    assert len(cols) == 12
    assert "event_id" in cols
    assert "session_id" in cols
    assert "label_tactic" in cols
