"""Host-cluster bootstrap inference toolkit (R01 / T27).

Deterministic, memory-light bootstrap statistics over host-clustered data.
All samplers resample **hosts with replacement within each fold**, keeping every
row of a sampled host together, so the effective unit of independence is the
host (the same unit used by the host-grouped CV split).

No network access, no model state; only :mod:`numpy` and :mod:`sklearn` are
required. Every function is deterministic for a fixed ``seed``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from soc_agent.metrics.classification import macro_f1

__all__ = [
    "host_cluster_bootstrap",
    "paired_host_bootstrap_delta",
    "two_level_bootstrap",
    "per_host_macro_f1",
    "balanced_accuracy",
    "ontology_relaxed_macro_f1",
]


def _as_1d(x: Any) -> np.ndarray:
    """Coerce input to a 1-D numpy array (rejecting >1-D inputs)."""
    arr = np.asarray(x)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise ValueError("expected 1-D arrays for y_true/y_pred/host/fold")
    return arr


def _cluster_rows(host: Any, fold: Any) -> tuple[list[np.ndarray], np.ndarray]:
    """Group row indices into (fold, host) clusters.

    Returns ``(clusters, cluster_fold)`` where ``clusters[j]`` is an index array
    of rows belonging to one (fold, host) pair and ``cluster_fold[j]`` is that
    pair's fold value.
    """
    host_arr = _as_1d(host)
    fold_arr = _as_1d(fold)
    n = len(host_arr)
    if n == 0:
        return [], np.array([], dtype=host_arr.dtype)

    code = np.empty(n, dtype=np.int64)
    key_to_code: dict[tuple[Any, Any], int] = {}
    for i in range(n):
        key = (fold_arr[i], host_arr[i])
        c = key_to_code.get(key)
        if c is None:
            c = len(key_to_code)
            key_to_code[key] = c
        code[i] = c

    order = np.argsort(code, kind="stable")
    sorted_code = code[order]
    uniq, start = np.unique(sorted_code, return_index=True)
    boundaries = np.append(start, n)

    clusters: list[np.ndarray] = []
    cluster_fold: list[Any] = []
    for j in range(len(uniq)):
        idx = order[boundaries[j] : boundaries[j + 1]]
        clusters.append(idx)
        cluster_fold.append(fold_arr[idx[0]])

    return clusters, np.asarray(cluster_fold)


def _sample_once(
    clusters: Sequence[np.ndarray],
    fold_clusters: Mapping[Any, np.ndarray],
    folds: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one host-bootstrap sample (hosts with replacement within each fold)."""
    parts: list[np.ndarray] = []
    for f in folds:
        fc = fold_clusters[f]
        nfc = len(fc)
        if nfc == 0:
            continue
        draws = rng.integers(0, nfc, size=nfc)
        for d in draws:
            parts.append(clusters[fc[d]])
    if not parts:
        return np.array([], dtype=np.int64)
    return np.concatenate(parts)


def _bootstrap_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: Sequence[np.ndarray],
    fold_clusters: Mapping[Any, np.ndarray],
    folds: np.ndarray,
    metric_fn: Callable[[Any, Any], float],
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Return the length-``n_boot`` host-bootstrap metric distribution."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = _sample_once(clusters, fold_clusters, folds, rng)
        out[b] = float(metric_fn(y_true[idx], y_pred[idx]))
    return out


def host_cluster_bootstrap(
    y_true: Any,
    y_pred: Any,
    host: Any,
    fold: Any,
    metric_fn: Callable[[Any, Any], float] = macro_f1,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap a metric by resampling hosts within each fold (B = ``n_boot``).

    Returns a dict with ``point`` (metric on the observed data), ``ci_low`` /
    ``ci_high`` (2.5 / 97.5 percentiles of the host-bootstrap distribution),
    ``n_hosts`` (number of (fold, host) clusters) and ``n_boot``.
    """
    y_true_arr = _as_1d(y_true)
    y_pred_arr = _as_1d(y_pred)
    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true_arr) == 0:
        raise ValueError("cannot bootstrap an empty sample")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be > 0, got {n_boot}")

    clusters, cluster_fold = _cluster_rows(host, fold)
    folds = np.unique(cluster_fold)
    fold_clusters: dict[Any, np.ndarray] = {
        f: np.flatnonzero(cluster_fold == f) for f in folds
    }

    point = float(metric_fn(y_true_arr, y_pred_arr))
    boot = _bootstrap_distribution(
        y_true_arr,
        y_pred_arr,
        clusters,
        fold_clusters,
        folds,
        metric_fn,
        n_boot,
        seed,
    )
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
    return {
        "point": point,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_hosts": int(len(clusters)),
        "n_boot": int(n_boot),
    }


def paired_host_bootstrap_delta(
    y_true: Any,
    y_pred_a: Any,
    y_pred_b: Any,
    host: Any,
    fold: Any,
    metric_fn: Callable[[Any, Any], float] = macro_f1,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired host-cluster bootstrap of ``Delta = metric(B) - metric(A)``.

    The **same** resampled host set is used for A and B on every bootstrap draw,
    so the delta distribution isolates the A/B difference from host sampling.
    """
    y_true_arr = _as_1d(y_true)
    y_pred_a_arr = _as_1d(y_pred_a)
    y_pred_b_arr = _as_1d(y_pred_b)
    if not (len(y_true_arr) == len(y_pred_a_arr) == len(y_pred_b_arr)):
        raise ValueError("y_true, y_pred_a and y_pred_b must have the same length")
    if len(y_true_arr) == 0:
        raise ValueError("cannot bootstrap an empty sample")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be > 0, got {n_boot}")

    clusters, cluster_fold = _cluster_rows(host, fold)
    folds = np.unique(cluster_fold)
    fold_clusters: dict[Any, np.ndarray] = {
        f: np.flatnonzero(cluster_fold == f) for f in folds
    }

    point_a = float(metric_fn(y_true_arr, y_pred_a_arr))
    point_b = float(metric_fn(y_true_arr, y_pred_b_arr))
    point = point_b - point_a

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = _sample_once(clusters, fold_clusters, folds, rng)
        ma = float(metric_fn(y_true_arr[idx], y_pred_a_arr[idx]))
        mb = float(metric_fn(y_true_arr[idx], y_pred_b_arr[idx]))
        deltas[b] = mb - ma

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    return {
        "point": float(point),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_hosts": int(len(clusters)),
        "n_boot": int(n_boot),
        "a_point": point_a,
        "b_point": point_b,
    }


def two_level_bootstrap(
    y_true: Any,
    host: Any,
    fold: Any,
    seed_preds: Mapping[Any, Any] | Sequence[Any],
    metric_fn: Callable[[Any, Any], float] = macro_f1,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Hierarchical (hosts x seeds) bootstrap.

    ``seed_preds`` is either a mapping ``seed -> y_pred`` or a sequence of
    ``y_pred`` arrays (one per seed). Returns ``mean``/``std`` of the per-seed
    point estimates plus a host-bootstrap CI pooled across seeds (each seed uses
    the identical host-resampling stream, so only predictions vary across seeds).
    """
    y_true_arr = _as_1d(y_true)
    if len(y_true_arr) == 0:
        raise ValueError("cannot bootstrap an empty sample")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be > 0, got {n_boot}")

    if isinstance(seed_preds, Mapping):
        items = [(k, _as_1d(v)) for k, v in seed_preds.items()]
    else:
        items = [(str(i), _as_1d(v)) for i, v in enumerate(seed_preds)]
    if not items:
        raise ValueError("seed_preds must contain at least one prediction array")

    for _k, yp in items:
        if len(yp) != len(y_true_arr):
            raise ValueError("every seed prediction must match y_true length")

    clusters, cluster_fold = _cluster_rows(host, fold)
    folds = np.unique(cluster_fold)
    fold_clusters: dict[Any, np.ndarray] = {
        f: np.flatnonzero(cluster_fold == f) for f in folds
    }

    n_seeds = len(items)
    points = np.empty(n_seeds, dtype=np.float64)
    boot_pool: list[np.ndarray] = []
    for s_idx, (_key, y_pred_arr) in enumerate(items):
        points[s_idx] = float(metric_fn(y_true_arr, y_pred_arr))
        # Identical host resampling stream across seeds.
        boot = _bootstrap_distribution(
            y_true_arr,
            y_pred_arr,
            clusters,
            fold_clusters,
            folds,
            metric_fn,
            n_boot,
            seed,
        )
        boot_pool.append(boot)

    pooled = np.concatenate(boot_pool)
    ci_low, ci_high = np.percentile(pooled, [2.5, 97.5])
    mean = float(np.mean(points))
    std = float(np.std(points, ddof=1)) if n_seeds > 1 else 0.0

    return {
        "mean": mean,
        "std": std,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_seeds": int(n_seeds),
        "n_boot": int(n_boot),
        "n_hosts": int(len(clusters)),
        "points": {str(key): float(val) for (key, _), val in zip(items, points, strict=True)},
    }


def per_host_macro_f1(
    y_true: Any,
    y_pred: Any,
    host: Any,
    fold: Any,
) -> dict[str, float]:
    """Per-host macro-F1 over the supplied (test) rows, keyed by host.

    ``fold`` is accepted for API symmetry with the bootstrap helpers but does not
    affect the grouping (inputs are already the held-out/test predictions).
    """
    y_true_arr = _as_1d(y_true)
    y_pred_arr = _as_1d(y_pred)
    host_arr = _as_1d(host)
    if not (len(y_true_arr) == len(y_pred_arr) == len(host_arr)):
        raise ValueError("y_true, y_pred and host must have the same length")

    out: dict[str, float] = {}
    for host_val in np.unique(host_arr):
        mask = host_arr == host_val
        out[str(host_val)] = float(
            f1_score(y_true_arr[mask], y_pred_arr[mask], average="macro", zero_division=0)
        )
    return out


def balanced_accuracy(y_true: Any, y_pred: Any, n_classes: int = 8) -> float:
    """Unadjusted balanced accuracy = mean per-class recall over ``n_classes``.

    Classes absent from ``y_true`` contribute recall 0.0.
    """
    y_true_arr = _as_1d(y_true).astype(np.int64)
    y_pred_arr = _as_1d(y_pred).astype(np.int64)
    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true_arr) == 0:
        return 0.0

    recalls: list[float] = []
    for c in range(int(n_classes)):
        support = int(np.sum(y_true_arr == c))
        if support == 0:
            recalls.append(0.0)
        else:
            tp = int(np.sum((y_true_arr == c) & (y_pred_arr == c)))
            recalls.append(tp / support)
    return float(np.mean(recalls))


def ontology_relaxed_macro_f1(
    y_true: Any,
    y_pred: Any,
    allowed_by_technique: Mapping[Any, Any],
    technique: Any,
    n_classes: int = 8,
) -> float:
    """Ontology-relaxed macro-F1.

    A prediction ``y_pred[i]`` is accepted for the row's technique when it is in
    ``allowed_by_technique[technique[i]]`` (an allowed tactic for that technique);
    otherwise it is only correct if it equals ``y_true[i]``. Implemented by
    softening ``y_true`` to ``y_pred`` for accepted rows and evaluating ordinary
    macro-F1 against the original ``y_pred``.
    """
    del n_classes  # reserved for future label-set validation
    y_true_arr = _as_1d(y_true)
    y_pred_arr = _as_1d(y_pred)
    tech_arr = _as_1d(technique)
    if not (len(y_true_arr) == len(y_pred_arr) == len(tech_arr)):
        raise ValueError("y_true, y_pred and technique must have the same length")
    if len(y_true_arr) == 0:
        return 0.0

    allowed_map: dict[str, set[Any]] = {}
    for key, val in allowed_by_technique.items():
        allowed_map[str(key)] = set(val)

    relaxed = y_true_arr.copy()
    for i in range(len(y_true_arr)):
        allowed = allowed_map.get(str(tech_arr[i]))
        if allowed and y_pred_arr[i] in allowed:
            relaxed[i] = y_pred_arr[i]

    return float(f1_score(relaxed, y_pred_arr, average="macro", zero_division=0))
