"""Tests for R11.2 / R11.3: single-event and window serializers."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from soc_agent.serialization import EventV1, serialize_event, serialize_window


def _event(
    event_id: str = "e1",
    ts: datetime | None = None,
    host: str = "host01",
    image: str = "c:/windows/system32/powershell.exe",
    cmdline: str = "powershell.exe -enc AAA",
    parent_image: str = "c:/windows/explorer.exe",
    hashes: dict | None = None,
    src_ip: str | None = None,
    dst_ip: str | None = None,
    session_id: str = "host01_session_1",
    tactic: str | None = None,
    technique: str | None = None,
) -> EventV1:
    return EventV1(
        event_id=event_id,
        ts=ts or datetime(2026, 10, 14, 12, 0, 0, tzinfo=timezone.utc),
        host=host,
        image=image,
        cmdline=cmdline,
        parent_image=parent_image,
        hashes=hashes,
        src_ip=src_ip,
        dst_ip=dst_ip,
        session_id=session_id,
        label_tactic=tactic,
        label_technique=technique,
    )


def test_r11_serializer_full_event():
    e = _event(
        hashes={"md5": "a" * 32, "sha256": "b" * 64},
        src_ip="10.0.0.1",
        dst_ip="192.168.1.1",
        tactic="T01",
        technique="T1059.001",
    )
    text = serialize_event(e)
    assert text.startswith("[2026-10-14T12:00:00+00:00]")
    assert "host=host01" in text
    assert "image=c:/windows/system32/powershell.exe" in text
    assert "cmdline=powershell.exe -enc AAA" in text
    assert "parent=c:/windows/explorer.exe" in text
    assert "[hashes=md5:" in text
    assert "sha256:" in text
    assert "[src=10.0.0.1 dst=192.168.1.1]" in text
    assert "session=host01_session_1" in text
    assert "[tactic=T01]" in text
    assert "[technique=T1059.001]" in text


def test_r11_serializer_empty_optionals_omitted():
    e = _event()
    text = serialize_event(e)
    assert "hashes=" not in text
    assert "src=" not in text
    assert "dst=" not in text
    assert "tactic=" not in text
    assert "technique=" not in text
    assert "session=host01_session_1" in text


def test_r11_serializer_hash_format_and_order():
    e = _event(hashes={"sha256": "z" * 64, "md5": "a" * 32})
    text = serialize_event(e)
    # sorted keys: md5 before sha256
    assert "[hashes=md5:a" in text
    assert ",sha256:z" in text


def test_r11_serializer_escapes_whitespace_and_newlines():
    e = _event(cmdline="cmd.exe\n/c\techo\r  hello   world")
    text = serialize_event(e)
    assert "\n" not in text
    assert "\t" not in text
    assert "  " not in text
    assert "cmd.exe /c echo hello world" in text


def test_r11_serializer_golden_file():
    import pandas as pd

    df = pd.read_parquet("tests/fixtures/events_v1_sample.parquet")
    events = [EventV1.from_parquet_row(row) for row in df.head(3).to_dict(orient="records")]
    produced = "\n".join(serialize_event(e) for e in events) + "\n"
    golden = open("tests/fixtures/serialized_golden.txt", encoding="utf-8").read()
    assert produced == golden


def test_r11_serializer_window_5():
    events = [_event(event_id=f"e{i}") for i in range(5)]
    text = serialize_window(events, window_size=5)
    assert text.startswith("<W5>")
    assert text.endswith("</W5>")
    assert text.count("||") == 4


def test_r11_serializer_window_6():
    events = [_event(event_id=f"e{i}") for i in range(6)]
    text = serialize_window(events, window_size=6)
    assert text.startswith("<W6>")
    assert text.endswith("</W6>")
    assert text.count("||") == 5


def test_r11_serializer_window_7():
    events = [_event(event_id=f"e{i}") for i in range(7)]
    text = serialize_window(events, window_size=7)
    assert text.startswith("<W7>")
    assert text.endswith("</W7>")
    assert text.count("||") == 6


def test_r11_serializer_window_invalid_size():
    events = [_event(event_id=f"e{i}") for i in range(3)]
    with pytest.raises(ValueError):
        serialize_window(events, window_size=5)


def test_r11_serializer_window_ordering_preserved():
    a = _event(event_id="a", cmdline="a")
    b = _event(event_id="b", cmdline="b")
    base = [_event(event_id=f"e{i}") for i in range(3)]
    text_ab = serialize_window([a, b] + base, window_size=5)
    text_ba = serialize_window([b, a] + base, window_size=5)
    assert text_ab != text_ba


def test_r11_serializer_window_deterministic():
    events = [_event(event_id=f"e{i}") for i in range(5)]
    assert serialize_window(events, window_size=5) == serialize_window(events, window_size=5)
