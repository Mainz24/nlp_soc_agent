"""Tests for R11.8: public API surface and type signatures."""

from __future__ import annotations

import inspect

from soc_agent.serialization import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_WINDOW_SIZE,
    SUPPORTED_WINDOW_SIZES,
    EventV1,
    TokenBudgetError,
    serialize_event,
    serialize_window,
)


def test_r11_api_exports():
    assert EventV1 is not None
    assert serialize_event is not None
    assert serialize_window is not None
    assert TokenBudgetError is not None


def test_r11_api_serialize_event_signature():
    sig = inspect.signature(serialize_event)
    params = list(sig.parameters)
    assert "event" in params
    assert "max_tokens" in params
    assert sig.parameters["max_tokens"].default == DEFAULT_MAX_TOKENS


def test_r11_api_serialize_window_signature():
    sig = inspect.signature(serialize_window)
    params = list(sig.parameters)
    assert "events" in params
    assert "window_size" in params
    assert "max_tokens" in params
    assert sig.parameters["window_size"].default == DEFAULT_WINDOW_SIZE


def test_r11_api_supported_window_sizes():
    assert SUPPORTED_WINDOW_SIZES == {5, 6, 7}


def test_r11_api_token_budget_error_is_value_error():
    assert issubclass(TokenBudgetError, ValueError)
