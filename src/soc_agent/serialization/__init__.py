"""Public API surface for the events_v1 text DSL serializer (R11.8, R02.4)."""

from __future__ import annotations

from soc_agent.serialization.event_model import EventV1
from soc_agent.serialization.serializer import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_WINDOW_SIZE,
    SUPPORTED_WINDOW_SIZES,
    TokenBudgetError,
    mask_host_tokens,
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
    "mask_host_tokens",
    "normalize_high_entropy",
    "serialize_event",
    "serialize_events",
    "serialize_window",
]
