"""Deterministic EventV1 → text DSL serializer with high-entropy normalization (R11.2–R11.4, R02.4)."""

from __future__ import annotations

import re
from typing import Iterable

from soc_agent.serialization.event_model import EventV1

SUPPORTED_WINDOW_SIZES = frozenset({5, 6, 7})
DEFAULT_WINDOW_SIZE = 5
DEFAULT_MAX_TOKENS = 512

_PUNCTUATION = ".,;:()[]{}"

_GUID_RE = re.compile(
    r"\{?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\}?"
)
_PID_KV_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(pid|processid|process_id|parentprocessid|parent_pid)"
    r"(\s*(?:[:=]|\s+)\s*)(?:0x[0-9a-fA-F]+|\d+)\b"
)
_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_COMPACT_TS_RE = re.compile(
    r"\b(?:19|20)\d{2}[01]\d[0-3]\d[_T-]?[0-2]\d[0-5]\d[0-5]\d(?:\.\d+)?Z?\b"
)
_TEMP_PATH_RE = re.compile(
    r"(?i)([/\\](?:temp|tmp)[/\\])"
    r"(?:__pssscriptpolicytest_[A-Za-z0-9._-]+|tmp[._-]?[A-Za-z0-9_-]{3,}|"
    r"rad[0-9A-Fa-f]{4,}|[A-Za-z0-9_-]*\d[A-Za-z0-9_-]{3,})"
    r"(\.[A-Za-z0-9]{1,6})?"
)
_HOST_KV_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])(host=)([^\s\]|]+)")
_SESSION_KV_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])(session=)([^\s\]|]+)")
_INTERNAL_FQDN_RE = re.compile(
    r"(?i)\b[A-Za-z0-9](?:[A-Za-z0-9_-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9_-]*[A-Za-z0-9])?)*"
    r"\.(?:local|lan|corp|internal|domain|home)\b"
)
_SESSION_HOST_PREFIX_RE = re.compile(
    r"^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)(::.*|_(?:session|0x[0-9a-fA-F]+|\d+).*)$",
    re.IGNORECASE,
)
_HOST_PLACEHOLDER = "<HOST>"


class TokenBudgetError(ValueError):
    """Raised when a serialized event cannot be shrunk to fit the token budget."""


def _count_tokens(text: str) -> int:
    """Deterministic whitespace + punctuation token count.

    Formula: ``len(text.split()) + punctuation_count``.
    """
    return len(text.split()) + sum(1 for c in text if c in _PUNCTUATION)


def _escape_value(value: str) -> str:
    """Collapse whitespace and strip newlines to produce a single-line token."""
    cleaned = value.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    while "  " in cleaned:
        cleaned = cleaned.replace("  ", " ")
    return cleaned.strip()


def normalize_high_entropy(value: str) -> str:
    """Normalize GUID/UUID, PID, exact timestamps, and random temp filenames (R02.4).

    Replaces high-entropy tokens with deterministic placeholders:
    ``<GUID>``, ``<PID>``, ``<TS>``, and ``<TEMP>``.
    """
    if not value:
        return value
    out = _GUID_RE.sub("<GUID>", value)
    out = _ISO_TS_RE.sub("<TS>", out)
    out = _COMPACT_TS_RE.sub("<TS>", out)
    out = _PID_KV_RE.sub(r"\1\2<PID>", out)
    out = _TEMP_PATH_RE.sub(
        lambda m: f"{m.group(1)}<TEMP>{m.group(2) or ''}",
        out,
    )
    return out


def mask_host_tokens(text: str, *, host: str | None = None) -> str:
    """Deterministically and idempotently mask literal host/domain tokens in DSL text (R05).

    Normalizes:
    - ``host=<hostname>`` -> ``host=<HOST>``
    - host prefixes inside ``session=<host>_...`` / ``session=<host>::...`` -> ``session=<HOST>...``
    - residual occurrences of the known/extracted hostname, short host label, or internal FQDNs
      (e.g. ``workstation5.theshire.local``, ``pedro01``) -> ``<HOST>``.
    """
    if not text:
        return text

    known_hosts: list[str] = []
    if host:
        cleaned_host = host.strip()
        if cleaned_host and cleaned_host != _HOST_PLACEHOLDER and cleaned_host != "__unknown__":
            known_hosts.append(cleaned_host)

    for match in _HOST_KV_RE.finditer(text):
        extracted = match.group(2).strip()
        if extracted and extracted != _HOST_PLACEHOLDER and extracted != "__unknown__":
            known_hosts.append(extracted)

    out = _HOST_KV_RE.sub(rf"\1{_HOST_PLACEHOLDER}", text)

    def _mask_session(match: re.Match[str]) -> str:
        prefix, val = match.group(1), match.group(2)
        if val.startswith(_HOST_PLACEHOLDER):
            return f"{prefix}{val}"
        masked_val = val
        for h in known_hosts:
            if h and h.lower() in masked_val.lower():
                masked_val = re.sub(re.escape(h), _HOST_PLACEHOLDER, masked_val, flags=re.IGNORECASE)
            short_h = h.split(".", 1)[0] if "." in h else ""
            if short_h and len(short_h) >= 3 and short_h.lower() in masked_val.lower():
                masked_val = re.sub(
                    re.escape(short_h), _HOST_PLACEHOLDER, masked_val, flags=re.IGNORECASE
                )
        if not masked_val.startswith(_HOST_PLACEHOLDER):
            sess_match = _SESSION_HOST_PREFIX_RE.match(masked_val)
            if sess_match:
                masked_val = f"{_HOST_PLACEHOLDER}{sess_match.group(2)}"
            elif _INTERNAL_FQDN_RE.fullmatch(masked_val):
                masked_val = _HOST_PLACEHOLDER
        return f"{prefix}{masked_val}"

    out = _SESSION_KV_RE.sub(_mask_session, out)
    out = _INTERNAL_FQDN_RE.sub(_HOST_PLACEHOLDER, out)

    # Mask any remaining occurrences of known/extracted hostnames (full FQDN, domain, short host)
    dedup_tokens: list[str] = []
    seen_lower: set[str] = set()
    for h in known_hosts:
        parts = h.split(".")
        candidates = [h]
        if len(parts) >= 2:
            candidates.append(".".join(parts[1:]))
            if len(parts[0]) >= 3:
                candidates.append(parts[0])
        for cand in candidates:
            low = cand.lower()
            if low and low not in seen_lower and low != _HOST_PLACEHOLDER.lower():
                seen_lower.add(low)
                dedup_tokens.append(cand)

    # Longest tokens first so FQDNs are replaced before short hostnames
    dedup_tokens.sort(key=len, reverse=True)
    for token in dedup_tokens:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        out = pattern.sub(_HOST_PLACEHOLDER, out)

    return out


def _format_hashes(hashes: dict[str, str] | None) -> str | None:
    """Format hash dict deterministically as ``md5:...,sha256:...``.

    Returns ``None`` if the dict is empty or missing.
    """
    if not hashes:
        return None
    return ",".join(f"{k}:{v}" for k, v in sorted(hashes.items()))


def serialize_event(
    event: EventV1,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    *,
    mask_timestamp: bool = False,
    include_labels: bool = True,
    mask_host: bool = False,
) -> str:
    """Serialize a single ``EventV1`` into a deterministic text DSL string.

    Field order: ``ts | host | image | cmdline | parent_image | hashes | src_ip |
    dst_ip | session_id | label_tactic | label_technique``. Optional fields with
    empty/None values are omitted. High-entropy GUIDs, PIDs, embedded timestamps,
    and random temp filenames are normalized to deterministic placeholders.

    Args:
        event: The event to serialize.
        max_tokens: Hard token budget.
        mask_timestamp: When True, emit ``[<TS>]`` instead of the literal ISO
            timestamp header (used when building training corpora to prevent
            recording-timestamp leakage).
        include_labels: When False, omit ``[tactic=...]`` and ``[technique=...]``
            tags (used when building model input ``text`` to prevent label leakage).

    Returns:
        Deterministic single-line DSL representation of the event.
    """
    if max_tokens <= 0:
        raise TokenBudgetError(f"max_tokens must be positive, got {max_tokens}")

    ts = "<TS>" if mask_timestamp else event.ts.isoformat()
    host = normalize_high_entropy(_escape_value(event.host))
    session = normalize_high_entropy(_escape_value(event.session_id))

    image = normalize_high_entropy(_escape_value(event.image))
    parent = normalize_high_entropy(_escape_value(event.parent_image))
    cmdline = normalize_high_entropy(_escape_value(event.cmdline))

    hashes_part = _format_hashes(event.hashes)
    src_ip = event.src_ip
    dst_ip = event.dst_ip
    tactic = event.label_tactic if include_labels else None
    technique = event.label_technique if include_labels else None

    def _assemble(img: str, cmd: str) -> str:
        parts: list[str] = [f"[{ts}] host={host} image={img} cmdline={cmd} parent={parent}"]
        if hashes_part:
            parts.append(f"[hashes={hashes_part}]")
        if src_ip or dst_ip:
            ip_tokens: list[str] = []
            if src_ip:
                ip_tokens.append(f"src={src_ip}")
            if dst_ip:
                ip_tokens.append(f"dst={dst_ip}")
            parts.append(f"[{' '.join(ip_tokens)}]")
        parts.append(f"session={session}")
        if tactic:
            parts.append(f"[tactic={tactic}]")
        if technique:
            parts.append(f"[technique={technique}]")
        return " ".join(parts)

    text = _assemble(image, cmdline)
    if mask_host:
        text = mask_host_tokens(text, host=event.host)
    tokens = _count_tokens(text)
    if tokens <= max_tokens:
        return text

    # Greedy shrink: cmdline first, then image. Preserve ts/host/session fully.
    cmdline_tokens = cmdline.split()
    for cmd_len in range(len(cmdline_tokens) - 1, -1, -1):
        shrunk_cmd = " ".join(cmdline_tokens[:cmd_len])
        candidate = _assemble(image, shrunk_cmd)
        if mask_host:
            candidate = mask_host_tokens(candidate, host=event.host)
        if _count_tokens(candidate) <= max_tokens:
            return candidate

    image_tokens = image.split("/")
    for img_len in range(len(image_tokens) - 1, -1, -1):
        shrunk_img = "/".join(image_tokens[:img_len])
        for cmd_len in range(len(cmdline_tokens) - 1, -1, -1):
            shrunk_cmd = " ".join(cmdline_tokens[:cmd_len])
            candidate = _assemble(shrunk_img, shrunk_cmd)
            if mask_host:
                candidate = mask_host_tokens(candidate, host=event.host)
            if _count_tokens(candidate) <= max_tokens:
                return candidate

    raise TokenBudgetError(
        f"Unable to serialize event {event.event_id} within {max_tokens} tokens"
    )


def serialize_window(
    events: list[EventV1],
    window_size: int = DEFAULT_WINDOW_SIZE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    *,
    mask_timestamp: bool = False,
    include_labels: bool = True,
    mask_host: bool = False,
) -> str:
    """Serialize a time-ordered window of events into a single DSL string."""
    if window_size not in SUPPORTED_WINDOW_SIZES:
        raise ValueError(
            f"Unsupported window_size {window_size}; "
            f"supported: {sorted(SUPPORTED_WINDOW_SIZES)}"
        )
    if len(events) != window_size:
        raise ValueError(
            f"Expected exactly {window_size} events, got {len(events)}"
        )

    serialized = [
        serialize_event(
            e,
            max_tokens=max_tokens,
            mask_timestamp=mask_timestamp,
            include_labels=include_labels,
            mask_host=mask_host,
        )
        for e in events
    ]
    inner = " || ".join(serialized)
    return f"<W{window_size}> {inner} </W{window_size}>"


def serialize_events(
    events: Iterable[EventV1],
    mode: str = "single",
    window_size: int = DEFAULT_WINDOW_SIZE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    *,
    mask_timestamp: bool = False,
    include_labels: bool = True,
    mask_host: bool = False,
) -> list[str]:
    """Serialize many events in single-event or windowed mode."""
    event_list = list(events)
    if mode == "single":
        return [
            serialize_event(
                e,
                max_tokens=max_tokens,
                mask_timestamp=mask_timestamp,
                include_labels=include_labels,
                mask_host=mask_host,
            )
            for e in event_list
        ]
    if mode == "window":
        if window_size not in SUPPORTED_WINDOW_SIZES:
            raise ValueError(f"Unsupported window_size {window_size}")
        results: list[str] = []
        for i in range(0, len(event_list) - window_size + 1, window_size):
            window = event_list[i : i + window_size]
            results.append(
                serialize_window(
                    window,
                    window_size=window_size,
                    max_tokens=max_tokens,
                    mask_timestamp=mask_timestamp,
                    include_labels=include_labels,
                    mask_host=mask_host,
                )
            )
        return results
    raise ValueError(f"Unknown serialization mode: {mode}")
