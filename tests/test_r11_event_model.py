"""Tests for R11.1: EventV1 Pydantic model."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest
from pydantic import ValidationError

from soc_agent.serialization import EventV1


def _minimal_row(overrides: dict | None = None) -> dict:
    row = {
        "event_id": "3cb4c8ac-c6f3-5629-91d3-5926512e4f8c",
        "ts": datetime(2026, 10, 14, 12, 0, 0, tzinfo=timezone.utc),
        "host": "Workstation01",
        "image": "C:\\Windows\\System32\\cmd.exe",
        "cmdline": "cmd.exe /c echo 0",
        "parent_image": "C:\\Windows\\explorer.exe",
        "session_id": "workstation01_session_1",
    }
    if overrides:
        row.update(overrides)
    return row


def test_r11_event_model_roundtrip_from_parquet_row():
    """Parquet row dict -> EventV1 preserves values and normalizations."""
    row = _minimal_row(
        {
            "hashes": {"md5": "a" * 32, "sha256": "b" * 64},
            "src_ip": "10.0.0.1",
            "dst_ip": "192.168.1.1",
            "label_tactic": "T01",
            "label_technique": "T1059.001",
        }
    )
    event = EventV1.from_parquet_row(row)

    assert event.event_id == row["event_id"]
    assert event.host == "workstation01"
    assert event.image == "c:/windows/system32/cmd.exe"
    assert event.parent_image == "c:/windows/explorer.exe"
    assert event.hashes == {"md5": "a" * 32, "sha256": "b" * 64}
    assert event.src_ip == "10.0.0.1"
    assert event.dst_ip == "192.168.1.1"
    assert event.label_tactic == "T01"
    assert event.label_technique == "T1059.001"


def test_r11_event_model_rejects_empty_event_id():
    with pytest.raises(ValidationError):
        EventV1.from_parquet_row(_minimal_row({"event_id": ""}))


def test_r11_event_model_rejects_missing_required_field():
    row = _minimal_row()
    del row["session_id"]
    with pytest.raises(ValidationError):
        EventV1.from_parquet_row(row)


def test_r11_event_model_rejects_invalid_ts():
    with pytest.raises((ValidationError, ValueError)):
        EventV1.from_parquet_row(_minimal_row({"ts": "not-a-timestamp"}))


def test_r11_event_model_frozen_immutability():
    event = EventV1.from_parquet_row(_minimal_row())
    with pytest.raises(ValidationError):
        event.host = "other"


def test_r11_event_model_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        EventV1.from_parquet_row(_minimal_row({"rogue_field": 123}))


def test_r11_event_model_from_pandas_parquet():
    """Real pandas read_parquet row can be ingested, including NaN handling."""
    df = pd.read_parquet("tests/fixtures/events_v1_sample.parquet")
    for row in df.head(5).to_dict(orient="records"):
        event = EventV1.from_parquet_row(row)
        assert isinstance(event, EventV1)
        # NaN IPs become None
        if event.src_ip is not None:
            assert isinstance(event.src_ip, str)


def test_r11_event_model_equal():
    row = _minimal_row()
    a = EventV1.from_parquet_row(row)
    b = EventV1.from_parquet_row(row)
    assert a == b
