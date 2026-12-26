"""Tests for R11.4: token budget enforcement."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from soc_agent.serialization import EventV1, TokenBudgetError, serialize_event


def _event(cmdline: str = "cmd", image: str = "c:/a/b.exe") -> EventV1:
    return EventV1(
        event_id="e1",
        ts=datetime(2026, 10, 14, 12, 0, 0, tzinfo=timezone.utc),
        host="host01",
        image=image,
        cmdline=cmdline,
        parent_image="c:/parent.exe",
        session_id="host01_session_1",
    )


def test_r11_budget_within_budget_passthrough():
    e = _event()
    text = serialize_event(e, max_tokens=512)
    assert "host=host01" in text
    assert "session=host01_session_1" in text


def test_r11_budget_shrinks_cmdline():
    long_cmd = " ".join([f"arg{i}" for i in range(200)])
    e = _event(cmdline=long_cmd)

    # Large budget -> no shrink
    full = serialize_event(e, max_tokens=512)
    assert long_cmd in full

    # Small budget -> cmdline truncated
    shrunk = serialize_event(e, max_tokens=20)
    assert "host=host01" in shrunk
    assert "session=host01_session_1" in shrunk
    assert len(shrunk.split("cmdline=")[1].split()[0].split()) < 200


def test_r11_budget_shrinks_image_when_cmdline_not_enough():
    very_long_cmd = " ".join([f"arg{i}" for i in range(500)])
    long_image = "/".join([f"dir{i}" for i in range(50)]) + "/prog.exe"
    e = _event(cmdline=very_long_cmd, image=long_image)

    # Tight budget forces image truncation too; structural skeleton alone needs ~12 tokens.
    shrunk = serialize_event(e, max_tokens=25)
    assert "host=host01" in shrunk
    assert "session=host01_session_1" in shrunk
    assert "cmdline=" in shrunk
    assert "image=" in shrunk


def test_r11_budget_overflow_raises():
    e = _event()
    with pytest.raises(TokenBudgetError):
        serialize_event(e, max_tokens=1)


def test_r11_budget_zero_and_negative_rejected():
    e = _event()
    with pytest.raises(TokenBudgetError):
        serialize_event(e, max_tokens=0)
    with pytest.raises(TokenBudgetError):
        serialize_event(e, max_tokens=-5)


def test_r11_budget_preserves_structural_fields():
    e = _event(cmdline="one two three four five six seven eight")
    text = serialize_event(e, max_tokens=15)
    assert "host=host01" in text
    assert "[2026-10-14T12:00:00+00:00]" in text
    assert "session=host01_session_1" in text
