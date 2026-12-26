"""Compatibility alias re-exporting public symbols from soc_agent.serialization."""

from __future__ import annotations

from soc_agent.serialization import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_WINDOW_SIZE,
    SUPPORTED_WINDOW_SIZES,
    EventV1,
    TokenBudgetError,
    normalize_high_entropy,
    serialize_event,
    serialize_events,
    serialize_window,
)

__all__ = [
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_WINDOW_SIZE",
    "EventV1",
    "SUPPORTED_WINDOW_SIZES",
    "TokenBudgetError",
    "normalize_high_entropy",
    "serialize_event",
    "serialize_events",
    "serialize_window",
]
