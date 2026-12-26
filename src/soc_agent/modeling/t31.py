"""T31 ``T19-Clean`` protocol helpers (honest host-disjoint protocol + factorization).

Implements the reusable, testable building blocks required by the T31 honest
re-run of T19 (frozen SecBERT + :class:`WindowAggregator`) that fixes the three
pre-registered protocol leaks (``manifests/T25_preregistration.md``):

- R02.2: **left-padded** window index covering *all* input rows (no boundary rows
  dropped), with an explicit ``attn_mask`` (``True`` = real event, ``False`` = pad).
- R02.4: host-tempered sample weights ``w_i = N_host(i)^(-0.5)`` normalized to mean 1.
- R02.3: deterministic host-grouped inner train/val split (every ``val_every``-th
  host goes to inner-val, so no host overlaps and outer fold is never touched).
- R02.4: exponential moving average (EMA) of aggregator weights for prediction.
- R03: 0-parameter factorization ``P_benign = P_K1(benign)`` and
  ``P(c|attack) = P_K(c) / sum_{j<benign} P_K(j)``.

No GPU or network required; only :mod:`numpy`, :mod:`pandas` (optional
:mod:`polars`) and :mod:`torch` (for the EMA helpers).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from soc_agent.modeling.hierarchical import _extract_columns_for_windowing

try:
    import polars as pl
except ImportError:  # pragma: no cover
    pl = None  # type: ignore[assignment]


@dataclass(frozen=True)
class LeftPaddedWindowIndex:
    """Left-padded sliding-window index covering every input row (R02.2).

    Attributes:
        win_rows: ``int32`` array of shape ``(n_windows, k)``. Each row holds the
            original input row indices of the ``k``-event window ending at the row
            being classified, in chronological order. Padded (leading) positions
            are ``-1``.
        mask: ``bool`` array of shape ``(n_windows, k)`` where ``True`` marks a real
            event and ``False`` marks a left-padding position.
        last_idx: ``int32`` array of shape ``(n_windows,)`` = original input row
            index of the event being classified (``win_rows[:, -1]`` for a full
            window; always a real event).
        y: ``int64`` array of shape ``(n_windows,)`` target label of ``last_idx``.
        fold: ``int64`` array of shape ``(n_windows,)`` fold of ``last_idx``.
        host: ``object`` array of shape ``(n_windows,)`` host of ``last_idx``.
        n_input_rows: Number of rows in the input DataFrame (always == ``n_windows``).
    """

    win_rows: np.ndarray
    mask: np.ndarray
    last_idx: np.ndarray
    y: np.ndarray
    fold: np.ndarray
    host: np.ndarray
    n_input_rows: int = 0

    @property
    def n_windows(self) -> int:
        """Return the number of windows (== number of input rows)."""
        return int(self.win_rows.shape[0])

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary view of the window index arrays and counts."""
        return {
            "win_rows": self.win_rows,
            "mask": self.mask,
            "last_idx": self.last_idx,
            "y": self.y,
            "fold": self.fold,
            "host": self.host,
            "n_input_rows": self.n_input_rows,
        }


def build_left_padded_window_index(
    df: Any,
    k: int,
    *,
    host_col: str = "host",
    ts_col: str = "ts",
    label_col: str = "label_id",
    fold_col: str = "fold",
) -> LeftPaddedWindowIndex:
    """Build a left-padded window index that covers **every** input row (R02.2).

    Events are sorted deterministically by ``(host, ts, _orig_idx)`` (same order as
    :func:`soc_agent.modeling.hierarchical.build_window_index`). For each row the
    window contains the up-to-``k`` events ending at that row (including the row
    itself). The first ``k - 1`` events of each host are left-padded with ``-1``
    positions whose ``mask`` is ``False``; every real event position has ``True``.

    Returns:
        :class:`LeftPaddedWindowIndex` with ``n_windows == n_input_rows``.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"Window size k must be an integer >= 1, got {k!r}.")
    win_k = int(k)

    n_rows, order, host_codes, labels, folds = _extract_columns_for_windowing(
        df,
        host_col=host_col,
        ts_col=ts_col,
        label_col=label_col,
        fold_col=fold_col,
    )

    if n_rows == 0:
        return LeftPaddedWindowIndex(
            win_rows=np.empty((0, win_k), dtype=np.int32),
            mask=np.empty((0, win_k), dtype=bool),
            last_idx=np.empty((0,), dtype=np.int32),
            y=np.empty((0,), dtype=np.int64),
            fold=np.empty((0,), dtype=np.int64),
            host=np.empty((0,), dtype=object),
            n_input_rows=0,
        )

    if pl is not None and isinstance(df, pl.DataFrame):
        host_values = [str(h) for h in df.get_column(host_col).to_list()]
    else:
        host_values = [str(h) for h in df[host_col].astype(str).tolist()]
    host_arr = np.asarray(host_values, dtype=object)
    host_sorted = host_arr[order]

    pos = np.arange(n_rows, dtype=np.int32)
    if win_k == 1:
        win_rows = order[pos][:, None].astype(np.int32, copy=True)
        mask = np.ones((n_rows, 1), dtype=bool)
    else:
        host_starts = np.flatnonzero(np.concatenate(([True], host_codes[1:] != host_codes[:-1])))
        host_start = host_starts[np.searchsorted(host_starts, pos, side="right") - 1]
        offsets = np.arange(win_k, dtype=np.int32)
        src = pos[:, None] - (win_k - 1) + offsets[None, :]
        valid = (src >= host_start[:, None]) & (src >= 0)
        src_safe = np.where(valid, src, 0).astype(np.int32)
        win_rows = np.where(valid, order[src_safe], -1).astype(np.int32)
        mask = valid

    last_idx = order[pos]
    y = np.asarray(labels[last_idx], dtype=np.int64)
    fold = np.asarray(folds[last_idx], dtype=np.int64)

    return LeftPaddedWindowIndex(
        win_rows=win_rows,
        mask=mask,
        last_idx=last_idx,
        y=y,
        fold=fold,
        host=host_sorted,
        n_input_rows=n_rows,
    )


def host_tempered_sample_weights(
    hosts: Any,
    *,
    power: float = 0.5,
) -> np.ndarray:
    """Return host-tempered sample weights ``w_i = N_host(i)^(-power)`` (mean 1).

    Weights are normalized so their mean equals 1.0 (equivalently, their sum equals
    the number of samples). A host with few samples receives a larger weight than a
    host with many samples, tempering the influence of dominant hosts without any
    class-conditional reweighting.
    """
    host_list = [str(h) for h in np.asarray(hosts)]
    if not host_list:
        return np.empty((0,), dtype=np.float64)
    uniq, counts = np.unique(host_list, return_counts=True)
    count_map = {u: c for u, c in zip(uniq.tolist(), counts.tolist(), strict=True)}
    n_host = np.asarray([count_map[h] for h in host_list], dtype=np.float64)
    w = np.power(n_host, -float(power))
    mean_w = float(np.mean(w))
    if mean_w <= 0:
        return w
    return w / mean_w


def make_host_grouped_inner_split(
    train_hosts: Any,
    *,
    val_every: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic host-grouped inner train/val split (R02.3).

    Sorts the distinct training hosts and assigns every ``val_every``-th host
    (0-indexed) to the inner-validation set; the remainder form inner-train. No host
    appears in both sets, and the two sets together partition the input hosts exactly.

    Returns:
        ``(inner_train_hosts, inner_val_hosts)`` as sorted ``numpy`` string arrays.
    """
    if isinstance(val_every, bool) or not isinstance(val_every, (int, np.integer)):
        raise ValueError(f"val_every must be an integer, got {val_every!r}.")
    if int(val_every) < 1:
        raise ValueError(f"val_every must be >= 1, got {val_every!r}.")
    val_every = int(val_every)

    host_list = [str(h) for h in np.asarray(train_hosts)]
    unique = np.unique(host_list)
    if len(unique) == 0:
        raise ValueError("train_hosts must be non-empty.")
    if len(unique) < 2:
        raise ValueError("train_hosts must contain at least 2 distinct hosts.")

    val_mask = np.zeros(len(unique), dtype=bool)
    val_mask[::val_every] = True
    inner_val = unique[val_mask]
    inner_train = unique[~val_mask]
    if len(inner_val) == 0 or len(inner_train) == 0:
        raise ValueError("Inner split produced an empty train or validation set.")
    return inner_train, inner_val


def _factorize_1d(p_k1: np.ndarray, p_k: np.ndarray, benign_id: int) -> np.ndarray:
    n = int(p_k.shape[0])
    benign = float(p_k1[benign_id])
    residual = 1.0 - benign
    attack_mask = np.ones(n, dtype=bool)
    attack_mask[benign_id] = False
    denom = float(p_k[attack_mask].sum())
    out = np.zeros(n, dtype=np.float64)
    out[benign_id] = benign
    if denom > 0.0 and residual > 0.0:
        out[attack_mask] = residual * p_k[attack_mask] / denom
    return out


def factorize_benign_attack(
    p_k1: Any,
    p_k: Any,
    *,
    benign_id: int = 7,
) -> np.ndarray:
    """0-parameter benign/attack factorization ``P_K1(benign) x P_K(c|attack)`` (R03).

    For each sample::

        P_fact(benign) = P_K1(benign)
        P_fact(c)      = (1 - P_K1(benign)) * P_K(c) / sum_{j != benign} P_K(j)

    Supports 1-D probability vectors (single sample) and 2-D ``(n, n_classes)``
    matrices. The returned probabilities sum to 1 whenever ``P_K`` has non-zero
    attack mass; if ``P_K1(benign) == 1`` all attack probabilities become 0.
    """
    pk1 = np.asarray(p_k1, dtype=np.float64)
    pk = np.asarray(p_k, dtype=np.float64)
    if pk1.ndim != pk.ndim:
        raise ValueError("p_k1 and p_k must have the same number of dimensions.")
    if pk1.shape != pk.shape:
        raise ValueError(f"p_k1 and p_k must have identical shape, got {pk1.shape} vs {pk.shape}.")
    if pk1.ndim not in (1, 2):
        raise ValueError("Expected 1-D or 2-D probability arrays.")

    n_classes = int(pk1.shape[-1])
    if not (0 <= int(benign_id) < n_classes):
        raise ValueError(f"benign_id={benign_id} outside [0, {n_classes}).")

    if pk1.ndim == 1:
        return _factorize_1d(pk1, pk, int(benign_id))

    benign = pk1[:, int(benign_id)]
    residual = 1.0 - benign
    attack_mask = np.ones(n_classes, dtype=bool)
    attack_mask[int(benign_id)] = False
    denom = pk[:, attack_mask].sum(axis=-1)
    safe_denom = np.where(denom > 0.0, denom, 1.0)

    out = np.zeros_like(pk1)
    out[:, int(benign_id)] = benign
    out[:, attack_mask] = residual[:, None] * pk[:, attack_mask] / safe_denom[:, None]
    return out


def ema_init(params: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return a detached copy of ``params`` to seed an EMA shadow."""
    return {k: v.detach().clone() for k, v in params.items()}


def ema_update(
    shadow: dict[str, torch.Tensor],
    params: Mapping[str, torch.Tensor],
    decay: float,
) -> dict[str, torch.Tensor]:
    """In-place EMA update ``shadow[k] <- decay*shadow[k] + (1-decay)*params[k]``.

    ``decay`` must be in ``(0, 1)``. The update is applied under ``torch.no_grad()``
    and returns ``shadow`` for convenience.
    """
    if not (0.0 < float(decay) < 1.0):
        raise ValueError(f"decay must be in (0, 1), got {decay!r}.")
    with torch.no_grad():
        for k, v in params.items():
            shadow[k].mul_(float(decay)).add_(v.detach(), alpha=1.0 - float(decay))
    return shadow


def apply_mask_to_embeddings(
    embeddings: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Zero out padded (``mask == False``) embedding positions in-place-free copy."""
    valid = mask.to(dtype=embeddings.dtype, device=embeddings.device).unsqueeze(-1)
    return embeddings * valid


_LAB_MARKER_RE = re.compile(
    r"workstation\d+"
    r"|theshire"
    r"|shire\.com"
    r"|\.local\b"
    r"|\bit00\d+"
    r"|pedro"
    r"|lab[_-]?\d+"
    r"|seed[_-]?\d+",
    re.IGNORECASE,
)


def mask_lab_markers(texts: list[str]) -> list[str]:
    """Replace residual lab-marker tokens with ``<LAB>`` (case-insensitive, O(n)).

    Applied **after** :func:`mask_host_tokens` so that only unmasked residual
    markers (``pedro``, ``workstation6``, ``it001``, ``lab01``, ``seed_7``,
    ``foo.local``, ``shire.com``, ``theshire``) are caught. Pure in-memory,
    deterministic, no network access.
    """
    return [_LAB_MARKER_RE.sub("<LAB>", t) for t in texts]


__all__ = [
    "LeftPaddedWindowIndex",
    "build_left_padded_window_index",
    "host_tempered_sample_weights",
    "make_host_grouped_inner_split",
    "factorize_benign_attack",
    "ema_init",
    "ema_update",
    "apply_mask_to_embeddings",
    "mask_lab_markers",
]
