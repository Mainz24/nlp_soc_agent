"""Tests for R11.5: determinism property tests via Hypothesis."""

from __future__ import annotations

from datetime import datetime, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from soc_agent.serialization import EventV1, serialize_event, serialize_window


def event_strategy():
    return st.builds(
        EventV1,
        event_id=st.text(min_size=1, max_size=64, alphabet=st.characters(whitelist_categories=("L", "N"))),
        ts=st.just(datetime(2026, 10, 14, 12, 0, 0, tzinfo=timezone.utc)),
        host=st.text(min_size=1, max_size=32, alphabet=st.characters(whitelist_categories=("L", "N"), whitelist_characters=("-", "_"))),
        image=st.text(min_size=1, max_size=64, alphabet=st.characters(whitelist_categories=("L", "N"), whitelist_characters=("/", ".", "-", "_"))),
        cmdline=st.text(min_size=0, max_size=128, alphabet=st.characters(whitelist_categories=("L", "N"), whitelist_characters=(" ", "/", "-", "_", "."))),
        parent_image=st.text(min_size=1, max_size=64, alphabet=st.characters(whitelist_categories=("L", "N"), whitelist_characters=("/", ".", "-", "_"))),
        hashes=st.one_of(
            st.none(),
            st.dictionaries(
                st.sampled_from(["md5", "sha1", "sha256"]),
                st.text(min_size=32, max_size=64, alphabet=st.characters(whitelist_categories=("L", "N"))),
                min_size=1,
                max_size=2,
            ),
        ),
        src_ip=st.one_of(st.none(), st.just("10.0.0.1")),
        dst_ip=st.one_of(st.none(), st.just("192.168.1.1")),
        session_id=st.text(min_size=1, max_size=32, alphabet=st.characters(whitelist_categories=("L", "N"), whitelist_characters=("-", "_"))),
        label_tactic=st.one_of(st.none(), st.sampled_from(["T01", "T02", "T03"])),
        label_technique=st.one_of(st.none(), st.sampled_from(["T1059.001", "T1059"])),
    )


def _token_count(text: str) -> int:
    return len(text.split()) + sum(1 for c in text if c in ".,;:()[]{")


@settings(max_examples=50, deadline=None)
@given(event=event_strategy())
def test_r11_property_serialize_event_idempotent(event):
    assert serialize_event(event) == serialize_event(event)


@settings(max_examples=30, deadline=None)
@given(events=st.lists(event_strategy(), min_size=5, max_size=7))
def test_r11_property_serialize_window_stable(events):
    size = len(events)
    assert serialize_window(events, window_size=size) == serialize_window(events, window_size=size)


@settings(max_examples=50, deadline=None)
@given(event=event_strategy())
def test_r11_property_token_count_within_budget(event):
    text = serialize_event(event, max_tokens=512)
    assert _token_count(text) <= 512


@settings(max_examples=30, deadline=None)
@given(
    a=event_strategy(),
    b=event_strategy(),
    tail=st.lists(event_strategy(), min_size=3, max_size=3),
)
def test_r11_property_window_ordering_matters(a, b, tail):
    # event_id is not part of the DSL text, so windows are indistinguishable
    # unless the serialized forms of a and b differ.
    if serialize_event(a) == serialize_event(b):
        return
    text_ab = serialize_window([a, b] + tail, window_size=5)
    text_ba = serialize_window([b, a] + tail, window_size=5)
    assert text_ab != text_ba
