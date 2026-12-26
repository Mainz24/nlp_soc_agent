"""T32 schema-aware metadata features + learnable metadata embeddings (G2 A/B).

Reusable, testable building blocks for the T32 schema-aware A/B study
(``manifests/t32-schema-aware-impl.md``). No GPU or network required; only
:mod:`numpy`, :mod:`pandas` and :mod:`torch`.

Track A (1152-d) = frozen ``[SecBERT_768 || MiniLM_384]`` event embedding.

Track B (1216-d) = Track A || 64-d metadata embedding, decomposed as::

    [0:16]   emb(event_code)  (learnable lookup, 16)
    [16:32]  emb(channel)     (learnable lookup, 16)
    [32:36]  4 fixed flags    (is_empty_img, is_empty_cmd, has_ip, has_hashes)
    [36]     log1p(Δt)        (seconds since previous same-host event)
    [37:53]  eid histogram    (16 bins over the K-window event codes)
    [53:64]  reserved         (11 zero dims to reach the 64-d total)

The learnable event-code/channel lookups are trained jointly with the
``WindowAggregator``; the frozen text encoders are never fine-tuned. All
label-encoding vocabularies are fit on the **train fold only** (unseen / empty
values map to a shared ``unk`` id).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

# ---------------------------------------------------------------------------
# Dimension constants (see manifests/t32-schema-aware-impl.md R02)
# ---------------------------------------------------------------------------
SECBERT_DIM = 768
MINILM_DIM = 384
TRACK_A_DIM = SECBERT_DIM + MINILM_DIM  # 1152

EC_DIM = 16
CH_DIM = 16
N_FLAGS = 4
DT_DIM = 1
HIST_BINS = 16
RESERVED_DIM = 11
FIXED_DIM = N_FLAGS + DT_DIM + HIST_BINS + RESERVED_DIM  # 32
METADATA_DIM = EC_DIM + CH_DIM + FIXED_DIM  # 64
TRACK_B_DIM = TRACK_A_DIM + METADATA_DIM  # 1216

UNK = "__unk__"

# Fixed-metadata layout offsets (into the ``fixed`` ``(n, FIXED_DIM)`` array).
_FLAGS_OFF = 0
_DT_OFF = _FLAGS_OFF + N_FLAGS
_HIST_OFF = _DT_OFF + DT_DIM
# Reserved dims [_HIST_OFF + HIST_BINS : FIXED_DIM] stay zero.

_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_IPV6_RE = re.compile(r"\b[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4}){2,7}\b")
_HASH64_RE = re.compile(r"\b[a-fA-F0-9]{64}\b")

# pandas ``Series.str.contains`` patterns (identical semantics to the scalar REs).
_IP_PATTERN = (
    r"(?:\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b)"
    r"|(?:\b[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4}){2,7}\b)"
)
_HASH64_PATTERN = r"\b[a-fA-F0-9]{64}\b"

_EMPTY_TOKENS = {"", "nan", "nat", "none", "null", "<na>", "n/a"}


# ---------------------------------------------------------------------------
# Scalar helpers
# ---------------------------------------------------------------------------


def is_empty(value: Any) -> bool:
    """Return ``True`` for null / NaN / empty / whitespace-only values."""
    if value is None:
        return True
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return True
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    s = str(value).strip()
    return s == "" or s.lower() in _EMPTY_TOKENS


def has_ip_like(text: Any) -> bool:
    """Return ``True`` when ``text`` contains an IPv4/IPv6-like token."""
    if text is None:
        return False
    s = str(text)
    return bool(_IPV4_RE.search(s)) or bool(_IPV6_RE.search(s))


def has_hashes_64hex(text: Any) -> bool:
    """Return ``True`` when ``text`` contains a 64-character hex digest (sha256)."""
    if text is None:
        return False
    return bool(_HASH64_RE.search(str(text)))


# ---------------------------------------------------------------------------
# Vocab / label encoding (fit on train fold only)
# ---------------------------------------------------------------------------


def fit_vocab(values: Sequence[Any]) -> list[str]:
    """Return the sorted unique non-empty string vocabulary of ``values``."""
    uniq: set[str] = set()
    for v in values:
        if not is_empty(v):
            uniq.add(str(v))
    return sorted(uniq)


def label_encode(values: Sequence[Any], vocab: Sequence[str]) -> np.ndarray:
    """Encode string values to int ids against a fixed ``vocab``.

    Empty / unseen values map to the shared ``unk`` id ``len(vocab)``. The
    vocabulary must have been fit on the train fold only; this function performs
    no fitting and is fully deterministic.
    """
    idx = {v: i for i, v in enumerate(vocab)}
    unk_id = len(vocab)
    out = np.empty(len(values), dtype=np.int64)
    for i, v in enumerate(values):
        out[i] = unk_id if is_empty(v) else idx.get(str(v), unk_id)
    return out


# ---------------------------------------------------------------------------
# Δt (seconds since previous same-host event)
# ---------------------------------------------------------------------------


def _ts_to_int64_ns(ts: Any) -> np.ndarray:
    """Coerce timestamps to int64 nanoseconds (deterministic ordering)."""
    arr = np.asarray(ts)
    if arr.dtype == np.dtype("datetime64[ns]"):
        return arr.astype(np.int64)
    if arr.dtype.kind == "M":
        return arr.astype("datetime64[ns]").astype(np.int64)
    if arr.dtype.kind in "iuf":
        return (arr.astype(np.float64) * 1e9).astype(np.int64)
    s = pd.to_datetime(pd.Series(list(ts)), errors="coerce")
    return s.astype("int64").to_numpy()


def build_delta_t(hosts: Any, ts: Any) -> np.ndarray:
    """Return ``log1p(Δt)`` per row (Δt = seconds since previous same-host event).

    Rows are sorted deterministically by ``(host, ts, orig_idx)`` — the same
    ordering as the left-padded window index. The first event of each host has
    ``Δt = 0``; negative gaps (non-monotonic timestamps) are clamped to 0. The
    returned array is indexed by the **original** row order so it aligns with the
    source frame.
    """
    host_arr = np.asarray([str(h) for h in hosts], dtype=object)
    n = len(host_arr)
    if n == 0:
        return np.empty((0,), dtype=np.float32)

    ts_ns = _ts_to_int64_ns(ts)
    idx = np.arange(n, dtype=np.int64)
    order = np.lexsort((idx, ts_ns, host_arr))

    h_sorted = host_arr[order]
    ts_sorted = ts_ns[order]

    same = np.zeros(n, dtype=bool)
    if n > 1:
        same[1:] = h_sorted[1:] == h_sorted[:-1]
    diff = np.diff(ts_sorted, prepend=ts_sorted[0]).astype(np.float64)
    dt_seconds = np.where(same, np.maximum(diff, 0.0), 0.0) / 1e9
    log1p = np.log1p(dt_seconds).astype(np.float32)

    out = np.empty(n, dtype=np.float32)
    out[order] = log1p
    return out


# ---------------------------------------------------------------------------
# event_code window histogram (16 bins)
# ---------------------------------------------------------------------------


def build_event_code_histogram(
    ec_ids: Any,
    win_rows: Any,
    mask: Any,
    n_bins: int = HIST_BINS,
) -> np.ndarray:
    """Return ``(n_windows, n_bins)`` counts of event-code ids per window.

    ``ec_ids`` are label-encoded ids (``>= 0``, ``unk = vocab size``); for each
    window the count of valid (``mask == True``) events with each id is placed in
    its bin. Ids ``>= n_bins`` are ignored. For ``K = 1`` this yields the event's
    own one-hot ("собственный eid").
    """
    ec_ids = np.asarray(ec_ids, dtype=np.int64)
    win_rows = np.asarray(win_rows, dtype=np.int64)
    mask = np.asarray(mask, dtype=bool)
    if win_rows.ndim == 1:
        win_rows = win_rows[:, None]
    if mask.ndim == 1:
        mask = mask[:, None]

    n_win, k = win_rows.shape
    hist = np.zeros((n_win, n_bins), dtype=np.float32)
    if n_win == 0:
        return hist

    safe = np.where(mask, win_rows, 0)
    codes = np.where(mask, ec_ids[safe], -1)
    for b in range(n_bins):
        hist[:, b] = np.sum(codes == b, axis=1)
    return hist


# ---------------------------------------------------------------------------
# Fixed (non-learnable) metadata assembly
# ---------------------------------------------------------------------------


def build_fixed_metadata(
    *,
    flags: np.ndarray,
    delta_t: np.ndarray,
    hist: np.ndarray,
) -> np.ndarray:
    """Assemble the fixed 32-d metadata ``[flags(4), Δt(1), hist(16), zeros(11)]``."""
    flags = np.asarray(flags, dtype=np.float32)
    delta_t = np.asarray(delta_t, dtype=np.float32)
    hist = np.asarray(hist, dtype=np.float32)
    n = flags.shape[0]
    out = np.zeros((n, FIXED_DIM), dtype=np.float32)
    out[:, _FLAGS_OFF : _FLAGS_OFF + N_FLAGS] = flags
    out[:, _DT_OFF] = delta_t
    out[:, _HIST_OFF : _HIST_OFF + HIST_BINS] = hist
    return out


# ---------------------------------------------------------------------------
# Row-level metadata features (fit on train fold only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RowFeatures:
    """Per-row, K-independent metadata features (histogram is added per-K)."""

    ec_ids: np.ndarray  # (n,) int64 label-encoded event codes
    ch_ids: np.ndarray  # (n,) int64 label-encoded channels
    flags: np.ndarray  # (n, N_FLAGS) float32
    delta_t: np.ndarray  # (n,) float32 log1p(Δt)
    missing_columns: tuple[str, ...]


def _empty_mask_series(s: Any) -> np.ndarray:
    """Boolean array: ``True`` for null or whitespace-only values."""
    ser = s if isinstance(s, pd.Series) else pd.Series(s)
    na = ser.isna()
    blank = ser.astype(str).str.strip().eq("")
    return (na | blank).to_numpy()


def _nonempty_object_mask(s: Any) -> np.ndarray:
    """Boolean array: ``True`` for non-null, non-empty dict/list/scalar values."""
    ser = s if isinstance(s, pd.Series) else pd.Series(s)
    out = np.zeros(len(ser), dtype=bool)
    for i, v in enumerate(ser.tolist()):
        out[i] = not is_empty(v)
    return out


def build_row_features(
    df: pd.DataFrame,
    *,
    ec_vocab: Sequence[str],
    ch_vocab: Sequence[str],
    host_col: str = "host",
    ts_col: str = "ts",
    text_col: str = "text",
    image_col: str = "image",
    cmdline_col: str = "cmdline",
    src_ip_col: str = "src_ip",
    dst_ip_col: str = "dst_ip",
    hashes_col: str = "hashes",
    event_code_col: str = "event_code",
    channel_col: str = "channel",
) -> RowFeatures:
    """Build per-row metadata features; missing columns are zeroed and logged.

    The ``event_code``/``channel`` vocabularies must already be fit on the train
    fold only (see :func:`fit_vocab`). No column is mutated and absent columns
    produce zeros for the corresponding flag / ``unk`` ids, recording their name
    in ``missing_columns`` so the caller can log ``metadata_missing=[...]``.
    """
    n = int(len(df))
    missing: list[str] = []
    has = lambda name: name in df.columns  # noqa: E731

    if has(event_code_col):
        ec_ids = label_encode(df[event_code_col].tolist(), ec_vocab)
    else:
        missing.append(event_code_col)
        ec_ids = np.full(n, len(ec_vocab), dtype=np.int64)

    if has(channel_col):
        ch_ids = label_encode(df[channel_col].tolist(), ch_vocab)
    else:
        missing.append(channel_col)
        ch_ids = np.full(n, len(ch_vocab), dtype=np.int64)

    flags = np.zeros((n, N_FLAGS), dtype=np.float32)

    if has(image_col):
        flags[:, 0] = _empty_mask_series(df[image_col]).astype(np.float32)
    else:
        missing.append(image_col)

    if has(cmdline_col):
        flags[:, 1] = _empty_mask_series(df[cmdline_col]).astype(np.float32)
    else:
        missing.append(cmdline_col)

    has_ip = np.zeros(n, dtype=bool)
    if has(text_col):
        has_ip |= (
            df[text_col].astype(str).str.contains(_IP_PATTERN, regex=True, na=False).to_numpy()
        )
    if has(src_ip_col):
        has_ip |= ~_empty_mask_series(df[src_ip_col])
    if has(dst_ip_col):
        has_ip |= ~_empty_mask_series(df[dst_ip_col])
    flags[:, 2] = has_ip.astype(np.float32)

    has_hash = np.zeros(n, dtype=bool)
    if has(text_col):
        has_hash |= (
            df[text_col].astype(str).str.contains(_HASH64_PATTERN, regex=True, na=False).to_numpy()
        )
    if has(hashes_col):
        has_hash |= _nonempty_object_mask(df[hashes_col])
    flags[:, 3] = has_hash.astype(np.float32)

    if has(host_col) and has(ts_col):
        delta_t = build_delta_t(df[host_col], df[ts_col])
    else:
        if not has(host_col):
            missing.append(host_col)
        if not has(ts_col):
            missing.append(ts_col)
        delta_t = np.zeros(n, dtype=np.float32)

    return RowFeatures(
        ec_ids=ec_ids,
        ch_ids=ch_ids,
        flags=flags,
        delta_t=delta_t,
        missing_columns=tuple(missing),
    )


# ---------------------------------------------------------------------------
# Learnable metadata embedding module
# ---------------------------------------------------------------------------


class SchemaMetadataEmbedding(nn.Module):
    """Learnable event-code/channel lookups + fixed scalars -> 64-d metadata.

    ``forward(ec_ids, ch_ids, fixed)`` concatenates ``emb(event_code)`` (16),
    ``emb(channel)`` (16) and the precomputed fixed ``(..., FIXED_DIM)`` vector
    into a ``(..., METADATA_DIM)`` = 64-d tensor. Only the two lookup tables are
    trainable; ``fixed`` is passed through unchanged.
    """

    def __init__(
        self,
        n_event_codes: int,
        n_channels: int,
        *,
        ec_dim: int = EC_DIM,
        ch_dim: int = CH_DIM,
        fixed_dim: int = FIXED_DIM,
    ) -> None:
        super().__init__()
        if n_event_codes < 1 or n_channels < 1:
            raise ValueError("n_event_codes and n_channels must be >= 1.")
        self.n_event_codes = int(n_event_codes)
        self.n_channels = int(n_channels)
        self.ec_emb = nn.Embedding(int(n_event_codes), int(ec_dim))
        self.ch_emb = nn.Embedding(int(n_channels), int(ch_dim))
        self.fixed_dim = int(fixed_dim)

    @property
    def out_dim(self) -> int:
        """Dimension of the emitted metadata vector (64)."""
        return self.ec_emb.embedding_dim + self.ch_emb.embedding_dim + self.fixed_dim

    def forward(
        self,
        ec_ids: torch.Tensor,
        ch_ids: torch.Tensor,
        fixed: torch.Tensor,
    ) -> torch.Tensor:
        ec = self.ec_emb(ec_ids.to(torch.long))
        ch = self.ch_emb(ch_ids.to(torch.long))
        return torch.cat([ec, ch, fixed.to(dtype=ec.dtype)], dim=-1)


__all__ = [
    "SECBERT_DIM",
    "MINILM_DIM",
    "TRACK_A_DIM",
    "EC_DIM",
    "CH_DIM",
    "N_FLAGS",
    "DT_DIM",
    "HIST_BINS",
    "RESERVED_DIM",
    "FIXED_DIM",
    "METADATA_DIM",
    "TRACK_B_DIM",
    "UNK",
    "is_empty",
    "has_ip_like",
    "has_hashes_64hex",
    "fit_vocab",
    "label_encode",
    "build_delta_t",
    "build_event_code_histogram",
    "build_fixed_metadata",
    "RowFeatures",
    "build_row_features",
    "SchemaMetadataEmbedding",
]
