"""Unit tests for R10.6: events_v1_labeled Pandera schema validation."""

import pandas as pd
import pandera as pa
import pytest

from soc_agent.labeling.schema_labeled import (
    EventsV1LabeledSchema,
    get_schema_v1_labeled_metadata,
)


def _valid_labeled_df() -> pd.DataFrame:
    """Return a minimal valid events_v1_labeled DataFrame."""
    df = pd.DataFrame(
        {
            "event_id": ["e1", "e2"],
            "ts": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "host": ["h1", "h2"],
            "image": ["i1", "i2"],
            "cmdline": ["c1", "c2"],
            "parent_image": ["p1", "p2"],
            "hashes": [None, None],
            "src_ip": [None, None],
            "dst_ip": [None, None],
            "session_id": ["s1", "s2"],
            "label_tactic": ["execution", "persistence"],
            "label_technique": ["T1059.001", "T1156"],
            "label_technique_top_k": [["T1059.001"], ["T1156"]],
        }
    )
    return df


def test_r10_schema_validation_passes():
    """Valid labeled events conform to EventsV1LabeledSchema."""
    df = _valid_labeled_df()
    validated = EventsV1LabeledSchema.validate(df)
    assert validated is not None
    assert len(validated) == len(df)


def test_r10_schema_rejects_null_tactic():
    """Null primary tactic violates the labeled schema."""
    df = _valid_labeled_df()
    df.loc[0, "label_tactic"] = None
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        EventsV1LabeledSchema.validate(df)


def test_r10_schema_rejects_null_technique():
    """Null primary technique violates the labeled schema."""
    df = _valid_labeled_df()
    df.loc[0, "label_technique"] = None
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        EventsV1LabeledSchema.validate(df)


def test_r10_schema_rejects_invalid_top_k():
    """Top-K values that are not list[str] are rejected."""
    df = _valid_labeled_df()
    df.loc[0, "label_technique_top_k"] = "not-a-list"
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        EventsV1LabeledSchema.validate(df)


def test_r10_schema_rejects_extra_column():
    """Strict schema rejects unexpected columns."""
    df = _valid_labeled_df()
    df["rogue"] = 123
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        EventsV1LabeledSchema.validate(df)


def test_r10_schema_metadata_export():
    """Schema metadata contains the three new labeled columns."""
    meta = get_schema_v1_labeled_metadata()
    assert meta["schema_version"] == "events_v1_labeled"
    cols = meta["columns"]
    assert "label_tactic" in cols
    assert "label_technique" in cols
    assert "label_technique_top_k" in cols
    assert len(cols) == 13  # 12 base columns updated + top_k added
