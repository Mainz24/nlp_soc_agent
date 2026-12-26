"""Stage 1 zero-training logit ensemble over fold-aligned OOF artifacts (T22).

Implements strict leave-one-fold-out meta-CV across 5 fold-aligned OOF members
(``minilm``, ``secbert``, ``t19_k1``, ``t19_k5``, ``t19_k7``) on pure CPU using
NumPy, pandas, SciPy, and scikit-learn.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

LABEL2ID: dict[str, int] = {
    "execution": 0,
    "persistence": 1,
    "privilege-escalation": 2,
    "defense-evasion": 3,
    "credential-access": 4,
    "discovery": 5,
    "lateral-movement": 6,
    "benign": 7,
}
ID2LABEL: dict[int, str] = {idx: name for name, idx in LABEL2ID.items()}
CLASS_NAMES: tuple[str, ...] = tuple(ID2LABEL[i] for i in range(len(ID2LABEL)))
NUM_CLASSES: int = len(CLASS_NAMES)

MEMBER_NAMES: tuple[str, ...] = ("minilm", "secbert", "t19_k1", "t19_k5", "t19_k7")
T19_K_VALUES: tuple[int, ...] = (1, 5, 7)

MAX_VALID_IDX: int = 532_711
PROB_SUM_TOL: float = 1e-5
REFERENCE_METRIC_TOL: float = 2e-4
LOGIT_CLIP_EPS: float = 1e-12
TEMP_BOUNDS: tuple[float, float] = (0.05, 20.0)
C3_C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0)
C3_CLASS_WEIGHT_GRID: tuple[str | None, ...] = (None, "balanced")
C4_LAMBDA_GRID: tuple[float, ...] = (1e-3, 1e-2, 5e-2, 2e-1)

REFERENCE_BASELINES: dict[str, dict[str, float | int]] = {
    "minilm": {"rows": 532_712, "macro_f1": 0.21015, "accuracy": 0.42971},
    "secbert": {"rows": 532_712, "macro_f1": 0.21480, "accuracy": 0.42494},
    "t19_k1": {"rows": 532_712, "macro_f1": 0.23461, "accuracy": 0.46608},
    "t19_k5": {"rows": 532_571, "macro_f1": 0.23043, "accuracy": 0.42508},
    "t19_k7": {"rows": 532_507, "macro_f1": 0.22918, "accuracy": 0.41347},
}


@dataclass(frozen=True)
class MemberOOF:
    """Validated OOF arrays for a single ensemble member."""

    name: str
    fold: np.ndarray
    idx: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    proba: np.ndarray
    max_prob_sum_error: float


@dataclass(frozen=True)
class AlignedEnsembleData:
    """Full-member OOF records plus inner-joined common-row matrices."""

    members: dict[str, MemberOOF]
    common_idx: np.ndarray
    fold: np.ndarray
    y_true: np.ndarray
    common_proba: dict[str, np.ndarray]
    common_y_pred: dict[str, np.ndarray]
    common_logits: dict[str, np.ndarray]
    integrity_report: dict[str, Any]

    @property
    def n_common(self) -> int:
        return int(self.common_idx.shape[0])


def probs_to_logits(proba: np.ndarray, eps: float = LOGIT_CLIP_EPS) -> np.ndarray:
    """Convert probability vectors to unnormalized log-probabilities ``log(clip(p, eps, 1))``."""
    arr = np.asarray(proba, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != NUM_CLASSES:
        raise ValueError(f"Expected proba shape (n, {NUM_CLASSES}), got {arr.shape}.")
    return np.log(np.clip(arr, float(eps), 1.0))


def _extract_proba_matrix(df: pd.DataFrame, member_name: str) -> np.ndarray:
    """Extract and validate an (n, 8) float64 probability matrix from a DataFrame."""
    if "proba" not in df.columns:
        raise ValueError(f"Member '{member_name}' is missing required column 'proba'.")
    if df["proba"].isna().any():
        raise ValueError(f"Member '{member_name}' contains null entries in 'proba'.")

    n_rows = len(df)
    if n_rows == 0:
        raise ValueError(f"Member '{member_name}' has 0 rows.")

    raw_values = df["proba"].to_numpy()
    lengths = np.fromiter(
        (len(row) if hasattr(row, "__len__") else -1 for row in raw_values),
        dtype=np.int64,
        count=n_rows,
    )
    bad_lengths = np.flatnonzero(lengths != NUM_CLASSES)
    if bad_lengths.size > 0:
        first_bad = int(bad_lengths[0])
        raise ValueError(
            f"Member '{member_name}' has non-{NUM_CLASSES} probability vector length "
            f"{int(lengths[first_bad])} at row {first_bad}."
        )

    proba = np.vstack(raw_values).astype(np.float64, copy=False)
    if proba.shape != (n_rows, NUM_CLASSES):
        raise ValueError(
            f"Member '{member_name}' probability matrix shape {proba.shape} != "
            f"({n_rows}, {NUM_CLASSES})."
        )
    if not np.all(np.isfinite(proba)):
        raise ValueError(f"Member '{member_name}' contains non-finite (NaN/Inf) probabilities.")
    if np.any(proba < -PROB_SUM_TOL) or np.any(proba > 1.0 + PROB_SUM_TOL):
        raise ValueError(
            f"Member '{member_name}' contains probability entries outside [0, 1]: "
            f"min={float(np.min(proba)):.6g}, max={float(np.max(proba)):.6g}."
        )
    return proba


def _validate_single_member(
    df: pd.DataFrame,
    member_name: str,
    *,
    max_idx: int = MAX_VALID_IDX,
    prob_sum_tol: float = PROB_SUM_TOL,
) -> MemberOOF:
    """Validate schema, index bounds/uniqueness, probability sums, and argmax consistency."""
    required_cols = ("fold", "idx", "y_true", "y_pred", "proba")
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Member '{member_name}' is missing required columns: {missing}")
    if len(df) == 0:
        raise ValueError(f"Member '{member_name}' has 0 rows.")

    for col in ("fold", "idx", "y_true", "y_pred"):
        if df[col].isna().any():
            raise ValueError(f"Member '{member_name}' has null values in column '{col}'.")
        if not pd.api.types.is_integer_dtype(df[col].dtype):
            raise ValueError(
                f"Member '{member_name}' column '{col}' must have integer dtype, "
                f"got {df[col].dtype}."
            )

    fold = df["fold"].to_numpy(dtype=np.int64, copy=True)
    idx = df["idx"].to_numpy(dtype=np.int64, copy=True)
    y_true = df["y_true"].to_numpy(dtype=np.int64, copy=True)
    y_pred = df["y_pred"].to_numpy(dtype=np.int64, copy=True)

    if np.unique(idx).shape[0] != idx.shape[0]:
        raise ValueError(f"Member '{member_name}' contains duplicate 'idx' values.")
    min_i = int(np.min(idx))
    max_i = int(np.max(idx))
    if min_i < 0 or max_i > max_idx:
        raise ValueError(
            f"Member '{member_name}' has 'idx' out of valid range [0, {max_idx}]: "
            f"observed [{min_i}, {max_i}]."
        )

    if np.any(y_true < 0) or np.any(y_true >= NUM_CLASSES):
        raise ValueError(
            f"Member '{member_name}' has 'y_true' outside [0, {NUM_CLASSES - 1}]."
        )
    if np.any(y_pred < 0) or np.any(y_pred >= NUM_CLASSES):
        raise ValueError(
            f"Member '{member_name}' has 'y_pred' outside [0, {NUM_CLASSES - 1}]."
        )

    proba = _extract_proba_matrix(df, member_name)
    row_sums = np.sum(proba, axis=1)
    sum_errors = np.abs(row_sums - 1.0)
    max_sum_err = float(np.max(sum_errors))
    if max_sum_err > prob_sum_tol:
        bad_row = int(np.argmax(sum_errors))
        raise ValueError(
            f"Member '{member_name}' probability row sums deviate from 1.0 by "
            f"{max_sum_err:.3e} > {prob_sum_tol:.1e} (row {bad_row}, idx={int(idx[bad_row])})."
        )

    argmax_pred = np.argmax(proba, axis=1)
    mismatches = np.flatnonzero(argmax_pred != y_pred)
    if mismatches.size > 0:
        first = int(mismatches[0])
        raise ValueError(
            f"Member '{member_name}' class ordering mismatch: argmax(proba) != y_pred on "
            f"{int(mismatches.size)} row(s) (first at row {first}, idx={int(idx[first])}: "
            f"argmax={int(argmax_pred[first])}, y_pred={int(y_pred[first])})."
        )

    return MemberOOF(
        name=member_name,
        fold=fold,
        idx=idx,
        y_true=y_true,
        y_pred=y_pred,
        proba=proba,
        max_prob_sum_error=max_sum_err,
    )


def load_and_validate_members(
    minilm_path: str | Path,
    secbert_path: str | Path,
    t19_path: str | Path,
    *,
    max_idx: int = MAX_VALID_IDX,
    prob_sum_tol: float = PROB_SUM_TOL,
    logit_eps: float = LOGIT_CLIP_EPS,
) -> AlignedEnsembleData:
    """Load the 3 input OOF parquets, expand T19 into 3 members, validate R02, and inner-join."""
    for label, path_val in (
        ("minilm", minilm_path),
        ("secbert", secbert_path),
        ("t19", t19_path),
    ):
        p = Path(path_val)
        if not p.is_file():
            raise FileNotFoundError(f"Input parquet for '{label}' not found: {p}")

    minilm_df = pd.read_parquet(minilm_path)
    secbert_df = pd.read_parquet(secbert_path)
    t19_df = pd.read_parquet(t19_path)

    if "k" not in t19_df.columns:
        raise ValueError("T19 parquet is missing required column 'k'.")
    if t19_df["k"].isna().any() or not pd.api.types.is_integer_dtype(t19_df["k"].dtype):
        raise ValueError("T19 column 'k' must be non-null integer dtype.")

    observed_k = sorted(int(v) for v in t19_df["k"].unique().tolist())
    if observed_k != list(T19_K_VALUES):
        raise ValueError(
            f"T19 parquet has unexpected 'k' values {observed_k}; expected {list(T19_K_VALUES)}."
        )

    raw_frames: dict[str, pd.DataFrame] = {
        "minilm": minilm_df,
        "secbert": secbert_df,
        "t19_k1": t19_df.loc[t19_df["k"] == 1].drop(columns=["k"]).reset_index(drop=True),
        "t19_k5": t19_df.loc[t19_df["k"] == 5].drop(columns=["k"]).reset_index(drop=True),
        "t19_k7": t19_df.loc[t19_df["k"] == 7].drop(columns=["k"]).reset_index(drop=True),
    }

    members: dict[str, MemberOOF] = {}
    for name in MEMBER_NAMES:
        members[name] = _validate_single_member(
            raw_frames[name],
            name,
            max_idx=max_idx,
            prob_sum_tol=prob_sum_tol,
        )

    common_idx = members[MEMBER_NAMES[0]].idx
    for name in MEMBER_NAMES[1:]:
        common_idx = np.intersect1d(common_idx, members[name].idx, assume_unique=True)
    common_idx = np.asarray(common_idx, dtype=np.int64)
    if common_idx.size == 0:
        raise ValueError("Inner join across the 5 members produced 0 common 'idx' rows.")

    aligned_fold: np.ndarray | None = None
    aligned_y_true: np.ndarray | None = None
    common_proba: dict[str, np.ndarray] = {}
    common_y_pred: dict[str, np.ndarray] = {}
    common_logits: dict[str, np.ndarray] = {}

    for name in MEMBER_NAMES:
        member = members[name]
        sort_order = np.argsort(member.idx)
        sorted_idx = member.idx[sort_order]
        positions = sort_order[np.searchsorted(sorted_idx, common_idx)]
        if not np.array_equal(member.idx[positions], common_idx):
            raise ValueError(f"Failed exact 'idx' alignment for member '{name}'.")

        m_fold = member.fold[positions]
        m_y_true = member.y_true[positions]
        m_y_pred = member.y_pred[positions]
        m_proba = member.proba[positions]

        if aligned_fold is None:
            aligned_fold = m_fold
            aligned_y_true = m_y_true
        else:
            fold_diff = np.flatnonzero(m_fold != aligned_fold)
            if fold_diff.size > 0:
                first = int(fold_diff[0])
                raise ValueError(
                    f"Fold mismatch between '{MEMBER_NAMES[0]}' and '{name}' on "
                    f"{int(fold_diff.size)} common row(s) (first at idx={int(common_idx[first])}: "
                    f"{int(aligned_fold[first])} vs {int(m_fold[first])})."
                )
            assert aligned_y_true is not None
            y_diff = np.flatnonzero(m_y_true != aligned_y_true)
            if y_diff.size > 0:
                first = int(y_diff[0])
                raise ValueError(
                    f"y_true mismatch between '{MEMBER_NAMES[0]}' and '{name}' on "
                    f"{int(y_diff.size)} common row(s) (first at idx={int(common_idx[first])}: "
                    f"{int(aligned_y_true[first])} vs {int(m_y_true[first])})."
                )

        common_proba[name] = m_proba
        common_y_pred[name] = m_y_pred
        common_logits[name] = probs_to_logits(m_proba, eps=logit_eps)

    assert aligned_fold is not None and aligned_y_true is not None
    unique_folds = sorted(int(f) for f in np.unique(aligned_fold).tolist())
    if len(unique_folds) < 2:
        raise ValueError(
            f"Leave-one-fold-out meta-CV requires at least 2 folds, found {unique_folds}."
        )

    member_integrity: dict[str, Any] = {}
    for name in MEMBER_NAMES:
        m = members[name]
        member_integrity[name] = {
            "n_rows": int(m.idx.shape[0]),
            "excluded_from_common": int(m.idx.shape[0] - common_idx.shape[0]),
            "idx_min": int(np.min(m.idx)),
            "idx_max": int(np.max(m.idx)),
            "idx_unique": True,
            "proba_shape": [int(m.proba.shape[0]), int(m.proba.shape[1])],
            "proba_all_finite": True,
            "max_prob_sum_abs_error": float(m.max_prob_sum_error),
            "argmax_matches_y_pred": True,
        }

    common_fold_counts = {
        str(f): int(np.sum(aligned_fold == f)) for f in unique_folds
    }
    integrity_report = {
        "t19_total_rows": int(len(t19_df)),
        "n_common": int(common_idx.shape[0]),
        "common_idx_min": int(np.min(common_idx)),
        "common_idx_max": int(np.max(common_idx)),
        "folds": unique_folds,
        "common_fold_counts": common_fold_counts,
        "y_true_identical_across_members": True,
        "fold_identical_across_members": True,
        "members": member_integrity,
    }

    return AlignedEnsembleData(
        members=members,
        common_idx=common_idx,
        fold=aligned_fold,
        y_true=aligned_y_true,
        common_proba=common_proba,
        common_y_pred=common_y_pred,
        common_logits=common_logits,
        integrity_report=integrity_report,
    )


def _compute_metrics_bundle(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute pooled macro-F1, weighted-F1, and accuracy."""
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def _compute_per_fold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fold: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """Compute per-fold macro-F1, weighted-F1, accuracy, and row count."""
    out: dict[str, dict[str, float | int]] = {}
    for f in sorted(int(v) for v in np.unique(fold).tolist()):
        mask = fold == f
        metrics = _compute_metrics_bundle(y_true[mask], y_pred[mask])
        out[str(f)] = {
            "n_rows": int(np.sum(mask)),
            **metrics,
        }
    return out


def _compute_per_class_table(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float | int]]:
    """Compute per-class precision, recall, F1, and support across all 8 tactic classes."""
    labels = list(range(NUM_CLASSES))
    prec, rec, f1_arr, sup = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    table: dict[str, dict[str, float | int]] = {}
    for idx, cls_name in enumerate(CLASS_NAMES):
        table[cls_name] = {
            "class_id": idx,
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1_arr[idx]),
            "support": int(sup[idx]),
        }
    return table


def compute_baseline_table(
    data: AlignedEnsembleData,
    *,
    reference_baselines: Mapping[str, Mapping[str, float | int]] | None = REFERENCE_BASELINES,
    verify_reference: bool = True,
    tol: float = REFERENCE_METRIC_TOL,
) -> dict[str, dict[str, Any]]:
    """Recompute full-row and common-row baselines for all 5 members and verify references (R03)."""
    baselines: dict[str, dict[str, Any]] = {}
    for name in MEMBER_NAMES:
        member = data.members[name]
        full_metrics = _compute_metrics_bundle(member.y_true, member.y_pred)
        common_yp = data.common_y_pred[name]
        common_metrics = _compute_metrics_bundle(data.y_true, common_yp)
        common_per_fold = _compute_per_fold_metrics(data.y_true, common_yp, data.fold)

        entry: dict[str, Any] = {
            "full_rows": {
                "n_rows": int(member.y_true.shape[0]),
                **full_metrics,
            },
            "common_rows": {
                "n_rows": data.n_common,
                **common_metrics,
                "per_fold": common_per_fold,
            },
        }

        if reference_baselines is not None and name in reference_baselines:
            ref = reference_baselines[name]
            ref_rows = int(ref["rows"])
            ref_mf1 = float(ref["macro_f1"])
            ref_acc = float(ref["accuracy"])
            diff_mf1 = abs(full_metrics["macro_f1"] - ref_mf1)
            diff_acc = abs(full_metrics["accuracy"] - ref_acc)
            rows_match = int(member.y_true.shape[0]) == ref_rows
            within_tol = rows_match and (diff_mf1 <= tol) and (diff_acc <= tol)
            entry["reference_check"] = {
                "reference_rows": ref_rows,
                "reference_macro_f1": ref_mf1,
                "reference_accuracy": ref_acc,
                "abs_diff_macro_f1": float(diff_mf1),
                "abs_diff_accuracy": float(diff_acc),
                "tolerance": float(tol),
                "passed": bool(within_tol),
            }
            if verify_reference:
                if not rows_match:
                    raise AssertionError(
                        f"Baseline row count mismatch for '{name}': "
                        f"got {int(member.y_true.shape[0])}, expected {ref_rows}."
                    )
                if diff_mf1 > tol:
                    raise AssertionError(
                        f"Baseline pooled macro-F1 mismatch for '{name}': "
                        f"recomputed={full_metrics['macro_f1']:.6f}, reference={ref_mf1:.6f}, "
                        f"|diff|={diff_mf1:.6f} > {tol:.1e}."
                    )
                if diff_acc > tol:
                    raise AssertionError(
                        f"Baseline accuracy mismatch for '{name}': "
                        f"recomputed={full_metrics['accuracy']:.6f}, reference={ref_acc:.6f}, "
                        f"|diff|={diff_acc:.6f} > {tol:.1e}."
                    )

        baselines[name] = entry
    return baselines


def _nll_and_probs(logits: np.ndarray, y_true: np.ndarray) -> tuple[float, np.ndarray]:
    """Numerically stable mean multinomial NLL and softmax probabilities."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    sum_exp = np.sum(exp_s, axis=1, keepdims=True)
    log_sum_exp = np.log(sum_exp[:, 0])
    true_logits = shifted[np.arange(logits.shape[0]), y_true]
    nll = float(np.mean(log_sum_exp - true_logits))
    probs = exp_s / sum_exp
    return nll, probs


def fit_member_temperature(
    z_train: np.ndarray,
    y_train: np.ndarray,
    *,
    bounds: tuple[float, float] = TEMP_BOUNDS,
) -> dict[str, float]:
    """Fit scalar temperature ``T in [0.05, 20]`` on ``z_train / T`` minimizing multinomial NLL."""
    z_mat = np.asarray(z_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.int64)
    n_samples = z_mat.shape[0]
    if n_samples == 0:
        raise ValueError("Cannot fit temperature on 0 samples.")

    nll_unscaled, _ = _nll_and_probs(z_mat, y_arr)
    z_true_mean = float(np.mean(z_mat[np.arange(n_samples), y_arr]))

    def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        temp = float(np.clip(x[0], bounds[0], bounds[1]))
        nll_val, probs = _nll_and_probs(z_mat / temp, y_arr)
        expected_z = float(np.sum(probs * z_mat) / n_samples)
        grad_t = -((expected_z - z_true_mean) / (temp * temp))
        return nll_val, np.array([grad_t], dtype=np.float64)

    init_t = float(np.clip(1.0, bounds[0], bounds[1]))
    res = minimize(
        obj_and_grad,
        x0=np.array([init_t], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[bounds],
        options={"ftol": 1e-10, "gtol": 1e-8, "maxiter": 100},
    )
    best_t = float(np.clip(res.x[0], bounds[0], bounds[1]))
    best_nll, _ = _nll_and_probs(z_mat / best_t, y_arr)
    if nll_unscaled < best_nll and bounds[0] <= 1.0 <= bounds[1]:
        best_t = 1.0
        best_nll = nll_unscaled

    return {
        "temperature": best_t,
        "nll_before": float(nll_unscaled),
        "nll_after": float(best_nll),
    }


def fit_c2_weights_and_temperatures(
    z_stack_train: np.ndarray,
    y_train: np.ndarray,
    *,
    init_temperatures: Sequence[float] | None = None,
    temp_bounds: tuple[float, float] = TEMP_BOUNDS,
) -> dict[str, Any]:
    """Fit ``w_m >= 0, sum(w) = 1`` and ``T_m in [0.05, 20]`` jointly by NLL on meta-train."""
    z_stack = np.asarray(z_stack_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.int64)
    if z_stack.ndim != 3 or z_stack.shape[2] != NUM_CLASSES:
        raise ValueError(f"Expected z_stack shape (M, N, {NUM_CLASSES}), got {z_stack.shape}.")

    n_members, n_samples, _ = z_stack.shape
    if n_samples == 0:
        raise ValueError("Cannot fit C2 parameters on 0 samples.")

    row_idx = np.arange(n_samples)
    z_true_means = np.array(
        [float(np.mean(z_stack[m, row_idx, y_arr])) for m in range(n_members)],
        dtype=np.float64,
    )

    if init_temperatures is not None:
        t0 = np.clip(np.asarray(init_temperatures, dtype=np.float64), temp_bounds[0], temp_bounds[1])
        if t0.shape != (n_members,):
            raise ValueError(f"init_temperatures must have length {n_members}.")
    else:
        t0 = np.ones(n_members, dtype=np.float64)
    w0 = np.full(n_members, 1.0 / float(n_members), dtype=np.float64)
    x0 = np.concatenate([w0, t0])

    def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        w = np.clip(x[:n_members], 0.0, 1.0)
        temps = np.clip(x[n_members:], temp_bounds[0], temp_bounds[1])
        alpha = w / temps
        eta = np.tensordot(alpha, z_stack, axes=(0, 0))
        nll_val, probs = _nll_and_probs(eta, y_arr)
        expected_z = np.tensordot(z_stack, probs, axes=([1, 2], [0, 1])) / float(n_samples)
        grad_alpha = expected_z - z_true_means
        grad_w = grad_alpha / temps
        grad_t = -(w * grad_alpha) / (temps * temps)
        return nll_val, np.concatenate([grad_w, grad_t])

    eq_jac = np.concatenate([np.ones(n_members, dtype=np.float64), np.zeros(n_members, dtype=np.float64)])
    bounds = [(0.0, 1.0)] * n_members + [temp_bounds] * n_members
    constraints = {
        "type": "eq",
        "fun": lambda x: float(np.sum(x[:n_members]) - 1.0),
        "jac": lambda _x: eq_jac,
    }

    res = minimize(
        obj_and_grad,
        x0=x0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 200},
    )

    w_fit = np.clip(res.x[:n_members], 0.0, None)
    w_sum = float(np.sum(w_fit))
    if w_sum <= 0.0:
        w_fit = np.full(n_members, 1.0 / float(n_members), dtype=np.float64)
    else:
        w_fit = w_fit / w_sum
    t_fit = np.clip(res.x[n_members:], temp_bounds[0], temp_bounds[1])
    alpha_fit = w_fit / t_fit
    eta_fit = np.tensordot(alpha_fit, z_stack, axes=(0, 0))
    nll_fit, _ = _nll_and_probs(eta_fit, y_arr)

    return {
        "weights": w_fit,
        "temperatures": t_fit,
        "effective_scales": alpha_fit,
        "meta_train_nll": float(nll_fit),
        "converged": bool(res.success),
        "n_iter": int(getattr(res, "nit", 0)),
    }


def _macro_f1_objective_with_l2(
    logits: np.ndarray,
    y_true: np.ndarray,
    bias: np.ndarray,
    shrinkage_lambda: float,
) -> tuple[float, float]:
    """Compute ``(macro_f1 - lambda * ||b||_2^2, macro_f1)`` for hard argmax predictions."""
    preds = np.argmax(logits + bias[np.newaxis, :], axis=1)
    mf1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    obj = mf1 - float(shrinkage_lambda) * float(np.dot(bias, bias))
    return obj, mf1


def _coordinate_ascent_bias_from_init(
    logits: np.ndarray,
    y_true: np.ndarray,
    shrinkage_lambda: float,
    init_bias: np.ndarray,
    *,
    n_sweeps: int = 5,
) -> tuple[np.ndarray, float, float]:
    """Exact 1-D breakpoint coordinate ascent on additive class biases with L2 shrinkage."""
    n_samples, n_classes = logits.shape
    true_counts = np.bincount(y_true, minlength=n_classes).astype(np.float64)
    b = np.asarray(init_bias, dtype=np.float64).copy()
    b -= float(np.mean(b))
    best_obj, best_mf1 = _macro_f1_objective_with_l2(logits, y_true, b, shrinkage_lambda)
    lam = float(shrinkage_lambda)

    other_cols = [
        np.array([k for k in range(n_classes) if k != c], dtype=np.int64)
        for c in range(n_classes)
    ]

    for _sweep in range(n_sweeps):
        improved_in_sweep = False
        for c in range(n_classes):
            cols = other_cols[c]
            other_scores = logits[:, cols] + b[np.newaxis, cols]
            local_argmax = np.argmax(other_scores, axis=1)
            max_other = other_scores[np.arange(n_samples), local_argmax]
            k_star = cols[local_argmax]

            # Class c beats max_other when logits[:, c] + b_c > max_other <=> b_c > tau
            tau = max_other - logits[:, c]
            order = np.argsort(tau, kind="quicksort")
            tau_sorted = tau[order]
            y_sorted = y_true[order]
            k_sorted = k_star[order]

            # Valid open intervals: (-inf, tau_0), (tau_{r-1}, tau_r) where gap > 1e-11, (tau_{N-1}, +inf)
            gaps = np.diff(tau_sorted) > 1e-11
            valid_r = np.concatenate(
                [
                    np.array([0], dtype=np.int64),
                    np.flatnonzero(gaps) + 1,
                    np.array([n_samples], dtype=np.int64),
                ]
            )

            # Baseline at r=0 (b_c = -inf, every sample predicts k_star)
            pred0 = np.bincount(k_sorted, minlength=n_classes).astype(np.float64)
            tp0 = np.bincount(
                k_sorted[k_sorted == y_sorted],
                minlength=n_classes,
            ).astype(np.float64)

            n_valid = valid_r.shape[0]
            pred_mat = np.empty((n_classes, n_valid), dtype=np.float64)
            tp_mat = np.empty((n_classes, n_valid), dtype=np.float64)

            # Prefix counts evaluated only at valid_r indices using int32 cumsum for memory speed
            for k in range(n_classes):
                if k == c:
                    pred_mat[c] = valid_r.astype(np.float64)
                    c_tp_prefix = np.empty(n_samples + 1, dtype=np.int64)
                    c_tp_prefix[0] = 0
                    np.cumsum(y_sorted == c, dtype=np.int64, out=c_tp_prefix[1:])
                    tp_mat[c] = c_tp_prefix[valid_r].astype(np.float64)
                else:
                    k_mask = k_sorted == k
                    k_pred_prefix = np.empty(n_samples + 1, dtype=np.int64)
                    k_pred_prefix[0] = 0
                    np.cumsum(k_mask, dtype=np.int64, out=k_pred_prefix[1:])
                    k_tp_prefix = np.empty(n_samples + 1, dtype=np.int64)
                    k_tp_prefix[0] = 0
                    np.cumsum(k_mask & (y_sorted == k), dtype=np.int64, out=k_tp_prefix[1:])
                    pred_mat[k] = pred0[k] - k_pred_prefix[valid_r].astype(np.float64)
                    tp_mat[k] = tp0[k] - k_tp_prefix[valid_r].astype(np.float64)

            denom = true_counts[:, np.newaxis] + pred_mat
            present = denom > 0.0
            f1_per_cls = np.where(
                present,
                (2.0 * tp_mat) / np.where(present, denom, 1.0),
                0.0,
            )
            n_present = np.maximum(np.sum(present, axis=0), 1)
            mf1_candidates = np.sum(f1_per_cls, axis=0) / n_present

            # Choose optimal b_c closest to 0 inside each open interval
            lows = np.empty(n_valid, dtype=np.float64)
            highs = np.empty(n_valid, dtype=np.float64)
            lows[0] = -np.inf
            highs[0] = tau_sorted[0] - 1e-6
            if n_valid > 2:
                mid_r = valid_r[1:-1]
                left_t = tau_sorted[mid_r - 1]
                right_t = tau_sorted[mid_r]
                margin = np.minimum(1e-7, 0.25 * (right_t - left_t))
                lows[1:-1] = left_t + margin
                highs[1:-1] = right_t - margin
            lows[-1] = tau_sorted[-1] + 1e-6
            highs[-1] = np.inf

            bc_candidates = np.clip(0.0, lows, highs)
            other_norm_sq = float(np.dot(b, b) - b[c] * b[c])
            obj_candidates = mf1_candidates - lam * (other_norm_sq + bc_candidates * bc_candidates)

            best_idx = int(np.argmax(obj_candidates))
            b_cand = b.copy()
            b_cand[c] = float(bc_candidates[best_idx])
            cand_obj, cand_mf1 = _macro_f1_objective_with_l2(logits, y_true, b_cand, lam)
            if cand_obj > best_obj + 1e-12:
                b = b_cand
                best_obj = cand_obj
                best_mf1 = cand_mf1
                improved_in_sweep = True

        # Zero-mean recentering keeps argmax invariant (up to float rounding) and shrinks ||b||_2^2
        b_centered = b - float(np.mean(b))
        cent_obj, cent_mf1 = _macro_f1_objective_with_l2(logits, y_true, b_centered, lam)
        if cent_obj >= best_obj - 1e-12:
            if cent_obj > best_obj + 1e-12:
                improved_in_sweep = True
            b = b_centered
            best_obj = cent_obj
            best_mf1 = cent_mf1

        if not improved_in_sweep:
            break

    return b, best_obj, best_mf1


def optimize_bias_vector_macro_f1(
    logits_train: np.ndarray,
    y_train: np.ndarray,
    shrinkage_lambda: float,
    *,
    n_sweeps: int = 4,
    warm_init: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit an 8-class additive bias vector ``b`` maximizing ``macro_f1 - lambda * ||b||_2^2``."""
    logits = np.asarray(logits_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.int64)
    if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
        raise ValueError(f"Expected logits shape (N, {NUM_CLASSES}), got {logits.shape}.")
    if logits.shape[0] == 0:
        raise ValueError("Cannot fit bias vector on 0 samples.")
    if shrinkage_lambda < 0.0:
        raise ValueError(f"shrinkage_lambda must be >= 0, got {shrinkage_lambda}.")

    inits: list[np.ndarray] = [np.zeros(NUM_CLASSES, dtype=np.float64)]
    if warm_init is not None:
        inits.append(np.asarray(warm_init, dtype=np.float64))
    else:
        counts = np.bincount(y_arr, minlength=NUM_CLASSES).astype(np.float64)
        priors = np.clip(counts / float(logits.shape[0]), 1e-6, 1.0)
        log_priors = np.log(priors)
        inits.append(-(0.25 * (log_priors - float(np.mean(log_priors)))))

    best_b = np.zeros(NUM_CLASSES, dtype=np.float64)
    best_obj, best_mf1 = _macro_f1_objective_with_l2(logits, y_arr, best_b, shrinkage_lambda)

    for init_b in inits:
        cand_b, cand_obj, cand_mf1 = _coordinate_ascent_bias_from_init(
            logits,
            y_arr,
            shrinkage_lambda,
            init_b,
            n_sweeps=n_sweeps,
        )
        if cand_obj > best_obj + 1e-12:
            best_b = cand_b
            best_obj = cand_obj
            best_mf1 = cand_mf1

    return {
        "bias": best_b,
        "regularized_objective": float(best_obj),
        "train_macro_f1": float(best_mf1),
        "l2_norm_sq": float(np.dot(best_b, best_b)),
    }


def _scale_concat_features(
    z_stack: np.ndarray,
    temperatures: Sequence[float],
) -> np.ndarray:
    """Build ``(N, 40)`` concatenated scaled logits ``[z_1 / T_1 || ... || z_5 / T_5]``."""
    scaled_blocks = [
        z_stack[m] / float(temperatures[m])
        for m in range(z_stack.shape[0])
    ]
    return np.hstack(scaled_blocks)


def _select_c3_hyperparams_inner_loo(
    z_stack_meta_train: np.ndarray,
    y_meta_train: np.ndarray,
    fold_meta_train: np.ndarray,
    *,
    c_grid: Sequence[float] = C3_C_GRID,
    class_weight_grid: Sequence[str | None] = C3_CLASS_WEIGHT_GRID,
    seed: int = 42,
) -> tuple[float, str | None, dict[str, float]]:
    """Inner leave-one-fold-out on the 2 meta-train folds for C3 ``(C, class_weight)``."""
    inner_folds = sorted(int(v) for v in np.unique(fold_meta_train).tolist())
    n_meta = y_meta_train.shape[0]
    n_members = z_stack_meta_train.shape[0]

    # Precompute inner-train scaled features per inner split strictly without inner-val leakage
    inner_splits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for val_f in inner_folds:
        val_mask = fold_meta_train == val_f
        tr_mask = ~val_mask
        inner_temps = [
            fit_member_temperature(z_stack_meta_train[m, tr_mask], y_meta_train[tr_mask])["temperature"]
            for m in range(n_members)
        ]
        x_tr = _scale_concat_features(z_stack_meta_train[:, tr_mask, :], inner_temps)
        x_val = _scale_concat_features(z_stack_meta_train[:, val_mask, :], inner_temps)
        inner_splits.append((tr_mask, val_mask, x_tr, x_val))

    # Collect inner OOF predictions for every (class_weight, C) using warm_start along sorted C
    sorted_cs = sorted(float(c) for c in c_grid)
    inner_oof_preds: dict[tuple[float, str | None], np.ndarray] = {
        (c_val, cw): np.empty(n_meta, dtype=np.int64)
        for cw in class_weight_grid
        for c_val in sorted_cs
    }

    for tr_mask, val_mask, x_tr, x_val in inner_splits:
        y_tr = y_meta_train[tr_mask]
        for cw in class_weight_grid:
            clf = LogisticRegression(
                C=sorted_cs[0],
                class_weight=cw,
                solver="lbfgs",
                max_iter=300,
                tol=1e-3,
                warm_start=True,
                random_state=seed,
            )
            for c_val in sorted_cs:
                clf.set_params(C=c_val)
                clf.fit(x_tr, y_tr)
                inner_oof_preds[(c_val, cw)][val_mask] = clf.predict(x_val)

    inner_scores: dict[str, float] = {}
    best_c = float(c_grid[0])
    best_cw: str | None = class_weight_grid[0]
    best_score = -1.0

    for c_val in c_grid:
        cf = float(c_val)
        for cw in class_weight_grid:
            key = f"C={cf}|class_weight={cw if cw is not None else 'none'}"
            score = float(
                f1_score(
                    y_meta_train,
                    inner_oof_preds[(cf, cw)],
                    average="macro",
                    zero_division=0,
                )
            )
            inner_scores[key] = score
            if score > best_score + 1e-12:
                best_score = score
                best_c = cf
                best_cw = cw

    return best_c, best_cw, inner_scores


def _select_c4_lambda_inner_loo(
    z_stack_meta_train: np.ndarray,
    y_meta_train: np.ndarray,
    fold_meta_train: np.ndarray,
    *,
    lambda_grid: Sequence[float] = C4_LAMBDA_GRID,
) -> tuple[float, dict[str, float]]:
    """Inner leave-one-fold-out on the 2 meta-train folds for C4 L2 shrinkage ``lambda``."""
    inner_folds = sorted(int(v) for v in np.unique(fold_meta_train).tolist())
    n_meta = y_meta_train.shape[0]
    n_members = z_stack_meta_train.shape[0]

    # Precompute inner C2 logits strictly on each inner-train fold
    inner_c2_splits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for val_f in inner_folds:
        val_mask = fold_meta_train == val_f
        tr_mask = ~val_mask
        inner_ind_temps = [
            fit_member_temperature(z_stack_meta_train[m, tr_mask], y_meta_train[tr_mask])["temperature"]
            for m in range(n_members)
        ]
        c2_inner = fit_c2_weights_and_temperatures(
            z_stack_meta_train[:, tr_mask, :],
            y_meta_train[tr_mask],
            init_temperatures=inner_ind_temps,
        )
        alpha_inner = c2_inner["effective_scales"]
        eta_tr = np.tensordot(alpha_inner, z_stack_meta_train[:, tr_mask, :], axes=(0, 0))
        eta_val = np.tensordot(alpha_inner, z_stack_meta_train[:, val_mask, :], axes=(0, 0))
        inner_c2_splits.append((tr_mask, val_mask, eta_tr, eta_val))

    # Continuation path from strongest to weakest shrinkage per inner split
    sorted_lams_desc = sorted((float(v) for v in lambda_grid), reverse=True)
    inner_oof_by_lam: dict[float, np.ndarray] = {
        lam_f: np.empty(n_meta, dtype=np.int64) for lam_f in sorted_lams_desc
    }
    for tr_mask, val_mask, eta_tr, eta_val in inner_c2_splits:
        prev_b: np.ndarray | None = None
        for lam_f in sorted_lams_desc:
            bias_fit = optimize_bias_vector_macro_f1(
                eta_tr,
                y_meta_train[tr_mask],
                lam_f,
                n_sweeps=3,
                warm_init=prev_b,
            )
            b_vec = bias_fit["bias"]
            prev_b = b_vec
            inner_oof_by_lam[lam_f][val_mask] = np.argmax(
                eta_val + b_vec[np.newaxis, :],
                axis=1,
            )

    inner_scores: dict[str, float] = {}
    best_lam = float(lambda_grid[0])
    best_score = -1.0

    for lam in lambda_grid:
        lam_f = float(lam)
        score = float(
            f1_score(y_meta_train, inner_oof_by_lam[lam_f], average="macro", zero_division=0)
        )
        inner_scores[f"{lam_f:g}"] = score
        if score > best_score + 1e-12:
            best_score = score
            best_lam = lam_f

    return best_lam, inner_scores


def evaluate_all_combiners(
    data: AlignedEnsembleData,
    *,
    c3_c_grid: Sequence[float] = C3_C_GRID,
    c3_class_weight_grid: Sequence[str | None] = C3_CLASS_WEIGHT_GRID,
    c4_lambda_grid: Sequence[float] = C4_LAMBDA_GRID,
    seed: int = 42,
) -> dict[str, Any]:
    """Run leave-one-fold-out meta-CV for R04 temperatures and combiners C1, C2, C3, C4 (R05)."""
    n_common = data.n_common
    y_true = data.y_true
    fold = data.fold
    outer_folds = sorted(int(v) for v in np.unique(fold).tolist())

    z_stack = np.stack([data.common_logits[name] for name in MEMBER_NAMES], axis=0)
    n_members = len(MEMBER_NAMES)

    c1_oof_pred = np.empty(n_common, dtype=np.int64)
    c2_oof_pred = np.empty(n_common, dtype=np.int64)
    c3_oof_pred = np.empty(n_common, dtype=np.int64)
    c4_oof_pred = np.empty(n_common, dtype=np.int64)

    r04_temps_per_fold: dict[str, dict[str, Any]] = {}
    c1_params_per_fold: dict[str, dict[str, Any]] = {}
    c2_params_per_fold: dict[str, dict[str, Any]] = {}
    c3_params_per_fold: dict[str, dict[str, Any]] = {}
    c4_params_per_fold: dict[str, dict[str, Any]] = {}
    hyperparams_chosen: dict[str, dict[str, Any]] = {"C3": {}, "C4": {}}

    for heldout_f in outer_folds:
        f_key = str(heldout_f)
        val_mask = fold == heldout_f
        tr_mask = ~val_mask
        meta_train_folds = sorted(int(v) for v in np.unique(fold[tr_mask]).tolist())

        # R04: Per-member temperature scaling fit strictly on meta-train folds
        ind_temp_details: dict[str, dict[str, float]] = {}
        ind_temps: list[float] = []
        for m_idx, m_name in enumerate(MEMBER_NAMES):
            t_info = fit_member_temperature(z_stack[m_idx, tr_mask], y_true[tr_mask])
            ind_temp_details[m_name] = t_info
            ind_temps.append(t_info["temperature"])
        r04_temps_per_fold[f_key] = {
            "meta_train_folds": meta_train_folds,
            "members": ind_temp_details,
        }

        # C1: Equal-weight logit average (zero fitted params)
        c1_logits_val = np.mean(z_stack[:, val_mask, :], axis=0)
        c1_oof_pred[val_mask] = np.argmax(c1_logits_val, axis=1)
        c1_params_per_fold[f_key] = {
            "meta_train_folds": meta_train_folds,
            "weights": {m_name: 1.0 / float(n_members) for m_name in MEMBER_NAMES},
            "temperatures": {m_name: 1.0 for m_name in MEMBER_NAMES},
        }

        # C2: Jointly NLL-fitted weights w_m and temperatures T_m on meta-train folds
        c2_fit = fit_c2_weights_and_temperatures(
            z_stack[:, tr_mask, :],
            y_true[tr_mask],
            init_temperatures=ind_temps,
        )
        c2_alpha = c2_fit["effective_scales"]
        c2_logits_tr = np.tensordot(c2_alpha, z_stack[:, tr_mask, :], axes=(0, 0))
        c2_logits_val = np.tensordot(c2_alpha, z_stack[:, val_mask, :], axes=(0, 0))
        c2_oof_pred[val_mask] = np.argmax(c2_logits_val, axis=1)
        c2_params_per_fold[f_key] = {
            "meta_train_folds": meta_train_folds,
            "weights": {
                m_name: float(c2_fit["weights"][i]) for i, m_name in enumerate(MEMBER_NAMES)
            },
            "temperatures": {
                m_name: float(c2_fit["temperatures"][i]) for i, m_name in enumerate(MEMBER_NAMES)
            },
            "effective_scales": {
                m_name: float(c2_alpha[i]) for i, m_name in enumerate(MEMBER_NAMES)
            },
            "meta_train_nll": float(c2_fit["meta_train_nll"]),
            "converged": bool(c2_fit["converged"]),
            "n_iter": int(c2_fit["n_iter"]),
        }

        # C3: L2 multinomial LR stacker on 40 concatenated scaled logits, inner LOO hyperparams
        best_c, best_cw, c3_inner_scores = _select_c3_hyperparams_inner_loo(
            z_stack[:, tr_mask, :],
            y_true[tr_mask],
            fold[tr_mask],
            c_grid=c3_c_grid,
            class_weight_grid=c3_class_weight_grid,
            seed=seed,
        )
        x_tr_outer = _scale_concat_features(z_stack[:, tr_mask, :], ind_temps)
        x_val_outer = _scale_concat_features(z_stack[:, val_mask, :], ind_temps)
        c3_clf = LogisticRegression(
            C=best_c,
            class_weight=best_cw,
            solver="lbfgs",
            max_iter=500,
            tol=1e-4,
            random_state=seed,
        )
        c3_clf.fit(x_tr_outer, y_true[tr_mask])
        c3_oof_pred[val_mask] = c3_clf.predict(x_val_outer)

        coef_mat = np.asarray(c3_clf.coef_, dtype=np.float64)
        block_norms = {
            m_name: float(np.linalg.norm(coef_mat[:, i * NUM_CLASSES : (i + 1) * NUM_CLASSES]))
            for i, m_name in enumerate(MEMBER_NAMES)
        }
        c3_chosen = {
            "C": float(best_c),
            "class_weight": best_cw,
        }
        hyperparams_chosen["C3"][f_key] = c3_chosen
        c3_params_per_fold[f_key] = {
            "meta_train_folds": meta_train_folds,
            "temperatures": {m_name: float(ind_temps[i]) for i, m_name in enumerate(MEMBER_NAMES)},
            "chosen_hyperparameters": c3_chosen,
            "inner_cv_macro_f1": c3_inner_scores,
            "member_coef_frobenius_norms": block_norms,
            "intercept": {
                cls_name: float(c3_clf.intercept_[c_idx])
                for c_idx, cls_name in enumerate(CLASS_NAMES)
            },
            "n_iter": int(np.max(c3_clf.n_iter_)),
        }

        # C4: C2 logits + 8-class additive bias b fit on meta-train with inner-LOO L2 shrinkage
        best_lam, c4_inner_scores = _select_c4_lambda_inner_loo(
            z_stack[:, tr_mask, :],
            y_true[tr_mask],
            fold[tr_mask],
            lambda_grid=c4_lambda_grid,
        )
        c4_fit = optimize_bias_vector_macro_f1(c2_logits_tr, y_true[tr_mask], best_lam)
        b_vec = c4_fit["bias"]
        c4_oof_pred[val_mask] = np.argmax(c2_logits_val + b_vec[np.newaxis, :], axis=1)

        c4_chosen = {"shrinkage_lambda": float(best_lam)}
        hyperparams_chosen["C4"][f_key] = c4_chosen
        c4_params_per_fold[f_key] = {
            "meta_train_folds": meta_train_folds,
            "chosen_hyperparameters": c4_chosen,
            "inner_cv_macro_f1": c4_inner_scores,
            "c2_weights": c2_params_per_fold[f_key]["weights"],
            "c2_temperatures": c2_params_per_fold[f_key]["temperatures"],
            "bias_vector": {
                cls_name: float(b_vec[c_idx]) for c_idx, cls_name in enumerate(CLASS_NAMES)
            },
            "bias_l2_norm_sq": float(c4_fit["l2_norm_sq"]),
            "meta_train_macro_f1": float(c4_fit["train_macro_f1"]),
        }

    t19_k1_common_mf1 = float(
        f1_score(y_true, data.common_y_pred["t19_k1"], average="macro", zero_division=0)
    )

    combiner_specs = [
        ("C1", "Equal-weight logit average (no fitted parameters)", c1_oof_pred, c1_params_per_fold),
        (
            "C2",
            "Temperature-scaled weighted logit average (joint NLL on meta-train)",
            c2_oof_pred,
            c2_params_per_fold,
        ),
        (
            "C3",
            "L2 multinomial logistic regression stacker on 40 scaled logits (inner-LOO tuned)",
            c3_oof_pred,
            c3_params_per_fold,
        ),
        (
            "C4",
            "C2 logits + L2-shrunk 8-class additive bias maximizing macro-F1 (inner-LOO tuned)",
            c4_oof_pred,
            c4_params_per_fold,
        ),
    ]

    combiners_out: dict[str, dict[str, Any]] = {}
    oof_predictions: dict[str, np.ndarray] = {}
    for comb_id, desc, pred_arr, params_by_fold in combiner_specs:
        pooled_metrics = _compute_metrics_bundle(y_true, pred_arr)
        combiners_out[comb_id] = {
            "id": comb_id,
            "description": desc,
            "evaluation_protocol": "leave_one_fold_out_meta_cv",
            "n_samples": n_common,
            "pooled": {
                **pooled_metrics,
                "delta_macro_f1_vs_t19_k1_common": float(
                    pooled_metrics["macro_f1"] - t19_k1_common_mf1
                ),
            },
            "per_fold": _compute_per_fold_metrics(y_true, pred_arr, fold),
            "per_class": _compute_per_class_table(y_true, pred_arr),
            "fitted_meta_parameters_per_heldout_fold": params_by_fold,
        }
        oof_predictions[comb_id] = pred_arr

    best_combiner_id = max(
        combiners_out,
        key=lambda cid: float(combiners_out[cid]["pooled"]["macro_f1"]),
    )

    return {
        "member_temperatures_per_heldout_fold": r04_temps_per_fold,
        "combiners": combiners_out,
        "hyperparameters_chosen": hyperparams_chosen,
        "best_combiner_id": best_combiner_id,
        "oof_predictions": oof_predictions,
    }


def paired_bootstrap_macro_f1(
    y_true: np.ndarray,
    y_pred_candidate: np.ndarray,
    y_pred_reference: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact paired row-level bootstrap of ``Delta macro-F1`` via joint outcome multinomial counts."""
    yt = np.asarray(y_true, dtype=np.int64)
    yc = np.asarray(y_pred_candidate, dtype=np.int64)
    yr = np.asarray(y_pred_reference, dtype=np.int64)
    if not (yt.shape == yc.shape == yr.shape) or yt.ndim != 1:
        raise ValueError("y_true, y_pred_candidate, and y_pred_reference must be equal-length 1-D arrays.")
    n_samples = int(yt.shape[0])
    if n_samples == 0:
        raise ValueError("Cannot run paired bootstrap on 0 samples.")
    if n_bootstrap <= 0:
        raise ValueError(f"n_bootstrap must be > 0, got {n_bootstrap}.")

    obs_cand = float(f1_score(yt, yc, average="macro", zero_division=0))
    obs_ref = float(f1_score(yt, yr, average="macro", zero_division=0))
    obs_delta = obs_cand - obs_ref

    # Map each row into one of 8 x 8 x 8 = 512 joint cells (true, candidate, reference)
    n_cls = NUM_CLASSES
    cell_ids = (yt * n_cls + yc) * n_cls + yr
    cell_counts = np.bincount(cell_ids, minlength=n_cls * n_cls * n_cls).astype(np.float64)
    cell_probs = cell_counts / float(n_samples)

    rng = np.random.default_rng(seed)
    boot_draws = rng.multinomial(n_samples, cell_probs, size=n_bootstrap)
    cube = boot_draws.reshape(n_bootstrap, n_cls, n_cls, n_cls)

    cm_cand = np.sum(cube, axis=3)  # (B, true, cand)
    cm_ref = np.sum(cube, axis=2)  # (B, true, ref)

    true_cnt = np.sum(cm_cand, axis=2)  # (B, C)
    pred_cand = np.sum(cm_cand, axis=1)  # (B, C)
    pred_ref = np.sum(cm_ref, axis=1)  # (B, C)
    tp_cand = np.diagonal(cm_cand, axis1=1, axis2=2)  # (B, C)
    tp_ref = np.diagonal(cm_ref, axis1=1, axis2=2)  # (B, C)

    denom_cand = true_cnt + pred_cand
    present_cand = denom_cand > 0
    f1_cand_cls = np.where(
        present_cand,
        (2.0 * tp_cand) / np.where(present_cand, denom_cand, 1.0),
        0.0,
    )
    boot_cand_mf1 = np.sum(f1_cand_cls, axis=1) / np.maximum(np.sum(present_cand, axis=1), 1)

    denom_ref = true_cnt + pred_ref
    present_ref = denom_ref > 0
    f1_ref_cls = np.where(
        present_ref,
        (2.0 * tp_ref) / np.where(present_ref, denom_ref, 1.0),
        0.0,
    )
    boot_ref_mf1 = np.sum(f1_ref_cls, axis=1) / np.maximum(np.sum(present_ref, axis=1), 1)

    deltas = boot_cand_mf1 - boot_ref_mf1
    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    p_le_zero = float(np.mean(deltas <= 0.0))
    p_ge_zero = float(np.mean(deltas >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_le_zero, p_ge_zero)))

    return {
        "n_samples": n_samples,
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "candidate_macro_f1": obs_cand,
        "reference_macro_f1": obs_ref,
        "observed_delta_macro_f1": float(obs_delta),
        "bootstrap_mean_delta": float(np.mean(deltas)),
        "bootstrap_std_delta": float(np.std(deltas, ddof=1)) if n_bootstrap > 1 else 0.0,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "prob_delta_gt_0": float(np.mean(deltas > 0.0)),
        "p_value_two_sided": p_two_sided,
    }


def mcnemar_discordant_test(
    y_true: np.ndarray,
    y_pred_candidate: np.ndarray,
    y_pred_reference: np.ndarray,
) -> dict[str, Any]:
    """Compute McNemar 2x2 contingency counts, discordant counts, and exact/chi2 p-values."""
    yt = np.asarray(y_true, dtype=np.int64)
    yc = np.asarray(y_pred_candidate, dtype=np.int64)
    yr = np.asarray(y_pred_reference, dtype=np.int64)
    if not (yt.shape == yc.shape == yr.shape) or yt.ndim != 1:
        raise ValueError("y_true, y_pred_candidate, and y_pred_reference must be equal-length 1-D arrays.")

    cand_ok = yc == yt
    ref_ok = yr == yt

    n_both_correct = int(np.sum(cand_ok & ref_ok))
    n_cand_only = int(np.sum(cand_ok & (~ref_ok)))
    n_ref_only = int(np.sum((~cand_ok) & ref_ok))
    n_both_wrong = int(np.sum((~cand_ok) & (~ref_ok)))
    n_discordant = n_cand_only + n_ref_only

    if n_discordant > 0:
        exact_p = float(binomtest(n_cand_only, n_discordant, p=0.5).pvalue)
        cc_num = max(0.0, abs(float(n_cand_only - n_ref_only)) - 1.0)
        chi2_cc = (cc_num * cc_num) / float(n_discordant)
        chi2_p = float(chi2.sf(chi2_cc, df=1))
    else:
        exact_p = 1.0
        chi2_cc = 0.0
        chi2_p = 1.0

    return {
        "n_both_correct": n_both_correct,
        "n_candidate_only_correct": n_cand_only,
        "n_reference_only_correct": n_ref_only,
        "n_both_wrong": n_both_wrong,
        "n_discordant": n_discordant,
        "net_correct_gain": int(n_cand_only - n_ref_only),
        "exact_binomial_p_value": exact_p,
        "chi2_continuity_corrected": float(chi2_cc),
        "chi2_p_value": chi2_p,
    }


def compute_significance_vs_reference(
    y_true: np.ndarray,
    y_pred_candidate: np.ndarray,
    y_pred_reference: np.ndarray,
    *,
    candidate_name: str,
    reference_name: str = "t19_k1",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired row-level bootstrap CI and McNemar discordant statistics (R06)."""
    boot = paired_bootstrap_macro_f1(
        y_true,
        y_pred_candidate,
        y_pred_reference,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    mcnemar = mcnemar_discordant_test(y_true, y_pred_candidate, y_pred_reference)
    return {
        "candidate": candidate_name,
        "reference": reference_name,
        "paired_bootstrap": boot,
        "mcnemar": mcnemar,
        "independence_caveat": (
            "Paired row-level bootstrap CIs and McNemar p-values assume row independence; "
            "because telemetry events are temporally correlated within 36 hosts, effective "
            "sample size is much smaller than n_common and CIs/p-values are anticonservative."
        ),
    }


def render_stage1_report_markdown(
    metrics: Mapping[str, Any],
    *,
    command_str: str,
) -> str:
    """Render concise ``ENSEMBLE_STAGE1_RESULTS.md`` (<= ~200 lines) from real run metrics."""
    n_common = int(metrics["n_common"])
    wall_s = float(metrics["wall_time_seconds"])
    seed = int(metrics["seed"])
    n_boot = int(metrics["n_bootstrap"])
    baselines = metrics["baselines"]
    combiners = metrics["combiners"]
    best_id = str(metrics["best_combiner"]["id"])
    best_info = metrics["best_combiner"]
    sig = metrics["significance_vs_t19_k1"]
    boot = sig["paired_bootstrap"]
    mcn = sig["mcnemar"]
    r04_temps = metrics["member_temperatures_per_heldout_fold"]

    delta_common = float(best_info["delta_macro_f1_vs_t19_k1_common"])
    delta_full = float(best_info["delta_macro_f1_vs_t19_k1_full"])
    best_mf1 = float(best_info["pooled_macro_f1"])
    ref_common_mf1 = float(best_info["t19_k1_common_macro_f1"])
    ref_full_mf1 = float(best_info["t19_k1_full_macro_f1"])

    if delta_common >= 0.015:
        verdict_headline = (
            f"**POSITIVE GAIN WITHIN EXPECTED RESEARCH RANGE (+0.015..+0.035):** "
            f"`{best_id}` achieves nested pooled OOF macro-F1 **{best_mf1:.5f}** on common rows, "
            f"improving over `t19_k1` (`{ref_common_mf1:.5f}`) by **{delta_common:+.5f}** "
            f"(`{delta_full:+.5f}` vs full-row `t19_k1` `{ref_full_mf1:.5f}`)."
        )
    elif delta_common > 0.002:
        verdict_headline = (
            f"**MODEST POSITIVE GAIN BELOW EXPECTED RESEARCH RANGE (+0.015..+0.035):** "
            f"`{best_id}` achieves nested pooled OOF macro-F1 **{best_mf1:.5f}** on common rows, "
            f"improving over `t19_k1` (`{ref_common_mf1:.5f}`) by **{delta_common:+.5f}** "
            f"(`{delta_full:+.5f}` vs full-row `t19_k1` `{ref_full_mf1:.5f}`), falling short of the "
            f"`+0.015..+0.035` literature projection."
        )
    elif delta_common >= -0.002:
        verdict_headline = (
            f"**NULL / NEAR-ZERO RESULT (BELOW +0.015..+0.035 RESEARCH PROJECTION):** "
            f"The best nested combiner `{best_id}` reaches **{best_mf1:.5f}** pooled macro-F1 vs "
            f"`t19_k1` **{ref_common_mf1:.5f}** on common rows (**Δ = {delta_common:+.5f}**, "
            f"**{delta_full:+.5f}** vs full-row `t19_k1` `{ref_full_mf1:.5f}`). Zero-training logit "
            f"ensembling does **not** deliver meaningful lift over `t19_k1` alone."
        )
    else:
        verdict_headline = (
            f"**NEGATIVE RESULT (NO IMPROVEMENT OVER `t19_k1`; BELOW +0.015..+0.035 PROJECTION):** "
            f"Every nested combiner underperforms `t19_k1` (`{ref_common_mf1:.5f}` common / "
            f"`{ref_full_mf1:.5f}` full); the best combiner `{best_id}` scores **{best_mf1:.5f}** "
            f"(**Δ = {delta_common:+.5f}** on common rows)."
        )

    lines: list[str] = [
        "# T22 Stage 1 — Zero-Training Logit Ensemble Results",
        "",
        "## 1. Protocol & Data Integrity",
        "- **Split & Isolation:** 3-fold host-grouped CV (`SGKF host-3`, 36 hosts, strict 0% host leakage). "
        "Fold-$f$ base predictions come solely from fold-$f$ models that never saw fold-$f$ hosts.",
        "- **Meta-CV Protocol:** Strict **leave-one-fold-out meta-CV**. For each held-out fold $f \\in \\{0, 1, 2\\}$, "
        "all temperatures, weights, stacker coefficients, additive biases, and inner hyperparameters (`C`, `class_weight`, `λ`) "
        "are fit **exclusively on the other two folds** (with inner 2-fold LOO for C3 and C4). No in-sample refit is used.",
        f"- **Integrity Verified:** 5 members (`minilm`, `secbert`, `t19_k1`, `t19_k5`, `t19_k7`); unique `idx` in `[0, 532711]`; "
        f"identical `y_true` and `fold` on inner join; finite `n×8` probabilities summing to `1 ± 1e-5`; `argmax(proba) == y_pred` on 100% of rows.",
        f"- **Common Evaluation Set (`n_common`):** **{n_common:,}** rows (205 fold/recording boundary rows absent in `t19_k7`, 141 in `t19_k5`). "
        f"Fold sizes on common set: Fold 0 = {metrics['integrity']['common_fold_counts']['0']:,}, "
        f"Fold 1 = {metrics['integrity']['common_fold_counts']['1']:,}, "
        f"Fold 2 = {metrics['integrity']['common_fold_counts']['2']:,}.",
        "",
        "## 2. Baseline Reproduction (Full Rows vs Common Rows)",
        "| Member | Full Rows | Full Macro-F1 | Ref Macro-F1 (|Δ|) | Full Weighted-F1 | Full Acc | Ref Acc (|Δ|) | Common Macro-F1 | Common Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for m_name in MEMBER_NAMES:
        b = baselines[m_name]
        fr = b["full_rows"]
        cr = b["common_rows"]
        rc = b["reference_check"]
        lines.append(
            f"| `{m_name}` | {fr['n_rows']:,} | {fr['macro_f1']:.5f} | "
            f"{rc['reference_macro_f1']:.5f} ({rc['abs_diff_macro_f1']:.1e}) | "
            f"{fr['weighted_f1']:.5f} | {fr['accuracy']:.5f} | "
            f"{rc['reference_accuracy']:.5f} ({rc['abs_diff_accuracy']:.1e}) | "
            f"{cr['macro_f1']:.5f} | {cr['accuracy']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Nested Leave-One-Fold-Out Combiner Comparison (`n_common` = " + f"{n_common:,})",
            "| Model / Combiner | Fold 0 Macro-F1 | Fold 1 Macro-F1 | Fold 2 Macro-F1 | Pooled Macro-F1 | Δ vs `t19_k1` | Pooled Weighted-F1 | Pooled Acc |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    k1_cr = baselines["t19_k1"]["common_rows"]
    lines.append(
        f"| `t19_k1` (best single) | {k1_cr['per_fold']['0']['macro_f1']:.5f} | "
        f"{k1_cr['per_fold']['1']['macro_f1']:.5f} | {k1_cr['per_fold']['2']['macro_f1']:.5f} | "
        f"{k1_cr['macro_f1']:.5f} | +0.00000 | {k1_cr['weighted_f1']:.5f} | {k1_cr['accuracy']:.5f} |"
    )
    for cid in ("C1", "C2", "C3", "C4"):
        c = combiners[cid]
        pf = c["per_fold"]
        pl = c["pooled"]
        marker = " **(best)**" if cid == best_id else ""
        lines.append(
            f"| `{cid}`{marker} | {pf['0']['macro_f1']:.5f} | {pf['1']['macro_f1']:.5f} | "
            f"{pf['2']['macro_f1']:.5f} | **{pl['macro_f1']:.5f}** | "
            f"{pl['delta_macro_f1_vs_t19_k1_common']:+.5f} | {pl['weighted_f1']:.5f} | {pl['accuracy']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Fitted Meta-Parameters per Held-Out Fold (Fit on Other 2 Folds Only)",
            "### R04 Individual Member Temperatures $T_m$ & C2 Joint Weights $w_m$ / Temperatures $T_m$",
            "| Held-Out Fold | Param Set | `minilm` | `secbert` | `t19_k1` | `t19_k5` | `t19_k7` |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for f_key in ("0", "1", "2"):
        r04_m = r04_temps[f_key]["members"]
        c2_p = combiners["C2"]["fitted_meta_parameters_per_heldout_fold"][f_key]
        lines.append(
            f"| Fold {f_key} | R04 $T_m$ (ind.) | "
            + " | ".join(f"{r04_m[m]['temperature']:.4f}" for m in MEMBER_NAMES)
            + " |"
        )
        lines.append(
            f"| Fold {f_key} | C2 $w_m$ (joint) | "
            + " | ".join(f"{c2_p['weights'][m]:.4f}" for m in MEMBER_NAMES)
            + " |"
        )
        lines.append(
            f"| Fold {f_key} | C2 $T_m$ (joint) | "
            + " | ".join(f"{c2_p['temperatures'][m]:.4f}" for m in MEMBER_NAMES)
            + " |"
        )

    lines.extend(
        [
            "",
            "### C3 & C4 Nested Hyperparameters & C4 Additive Class Biases",
            "| Held-Out Fold | C3 Chosen `C` | C3 `class_weight` | C3 Block Norms (`minilm`/`secbert`/`k1`/`k5`/`k7`) | C4 Chosen `λ` | C4 Train Macro-F1 |",
            "|---|---:|---|---|---:|---:|",
        ]
    )
    for f_key in ("0", "1", "2"):
        c3_p = combiners["C3"]["fitted_meta_parameters_per_heldout_fold"][f_key]
        c4_p = combiners["C4"]["fitted_meta_parameters_per_heldout_fold"][f_key]
        bn = c3_p["member_coef_frobenius_norms"]
        bn_str = "/".join(f"{bn[m]:.2f}" for m in MEMBER_NAMES)
        cw_str = str(c3_p["chosen_hyperparameters"]["class_weight"])
        lines.append(
            f"| Fold {f_key} | {c3_p['chosen_hyperparameters']['C']:g} | `{cw_str}` | "
            f"`{bn_str}` | {c4_p['chosen_hyperparameters']['shrinkage_lambda']:g} | "
            f"{c4_p['meta_train_macro_f1']:.5f} |"
        )

    lines.extend(
        [
            "",
            "| Held-Out Fold | " + " | ".join(f"`{cls}`" for cls in CLASS_NAMES) + " |",
            "|---|" + "|".join("---:" for _ in CLASS_NAMES) + "|",
        ]
    )
    for f_key in ("0", "1", "2"):
        b_map = combiners["C4"]["fitted_meta_parameters_per_heldout_fold"][f_key]["bias_vector"]
        lines.append(
            f"| Fold {f_key} C4 $b_c$ | "
            + " | ".join(f"{b_map[cls]:+.4f}" for cls in CLASS_NAMES)
            + " |"
        )

    lines.extend(
        [
            "",
            f"## 5. Per-Class Pooled OOF Comparison (`{best_id}` vs `t19_k1`, `n_common` = {n_common:,})",
            f"| ID | Tactic Class | Support | `t19_k1` F1 | `{best_id}` F1 | ΔF1 | `{best_id}` Prec | `{best_id}` Rec |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    per_cls_cmp = metrics["per_class_f1_comparison"]
    for cls in CLASS_NAMES:
        row = per_cls_cmp[cls]
        lines.append(
            f"| {row['class_id']} | `{cls}` | {row['support']:,} | {row['t19_k1_f1']:.5f} | "
            f"{row['best_combiner_f1']:.5f} | {row['delta_f1']:+.5f} | "
            f"{row['best_combiner_precision']:.5f} | {row['best_combiner_recall']:.5f} |"
        )

    lines.extend(
        [
            "",
            f"## 6. Statistical Significance (`{best_id}` vs `t19_k1` on Common Rows)",
            f"- **Paired Row-Level Bootstrap ({n_boot:,} resamples, `seed={seed}`):** "
            f"observed Δmacro-F1 = **{boot['observed_delta_macro_f1']:+.5f}**, "
            f"bootstrap mean = `{boot['bootstrap_mean_delta']:+.5f}` (SD `{boot['bootstrap_std_delta']:.5f}`), "
            f"95% percentile CI = **`[{boot['ci_95_low']:+.5f}, {boot['ci_95_high']:+.5f}]`**, "
            f"two-sided $p = {boot['p_value_two_sided']:.4g}$.",
            f"- **McNemar Discordant Counts:** both correct = `{mcn['n_both_correct']:,}`, "
            f"`{best_id}`-only correct ($n_{{10}}$) = **`{mcn['n_candidate_only_correct']:,}`**, "
            f"`t19_k1`-only correct ($n_{{01}}$) = **`{mcn['n_reference_only_correct']:,}`**, "
            f"both wrong = `{mcn['n_both_wrong']:,}` (net correct Δ = `{mcn['net_correct_gain']:+,}`, "
            f"exact binomial $p = {mcn['exact_binomial_p_value']:.4g}$, "
            f"continuity-corrected $\\chi^2 = {mcn['chi2_continuity_corrected']:.2f}$).",
            f"- **Independence Caveat:** {sig['independence_caveat']}",
            "",
            "## 7. Verdict",
            f"- {verdict_headline}",
            "- **Diagnosis:** The research projection (`+0.015..+0.035` macro-F1) reflects benchmarks with i.i.d. or balanced domain splits. "
            "Under 3-fold host-isolated CV across 36 skewed lab hosts (severe host-tactic confounding and 10× prior shift between folds), "
            "three of the five members (`t19_k1`, `t19_k5`, `t19_k7`) share the same frozen fold-specific SecBERT encoder, "
            "and meta-weights/class biases learned on 2 folds face sharp target-prior shift on the held-out fold.",
            "",
            "## 8. Execution Evidence",
            f"- **Command:** `{command_str}`",
            f"- **Wall Time:** `{wall_s:.2f} s` (pure CPU, seed `{seed}`, `{n_boot}` bootstrap resamples)",
            "",
        ]
    )
    return "\n".join(lines)


def run_stage1_ensemble(
    *,
    minilm_path: str | Path,
    secbert_path: str | Path,
    t19_path: str | Path,
    out_dir: str | Path,
    n_bootstrap: int = 1000,
    seed: int = 42,
    verify_reference: bool = True,
    command_str: str | None = None,
) -> dict[str, Any]:
    """Execute the full Stage 1 zero-training logit ensemble evaluation and write outputs."""
    t_start = time.perf_counter()

    data = load_and_validate_members(minilm_path, secbert_path, t19_path)
    baselines = compute_baseline_table(data, verify_reference=verify_reference)
    eval_out = evaluate_all_combiners(data, seed=seed)

    best_id = str(eval_out["best_combiner_id"])
    best_comb = eval_out["combiners"][best_id]
    best_oof_pred = eval_out["oof_predictions"][best_id]
    t19_k1_common_pred = data.common_y_pred["t19_k1"]

    t19_k1_per_class = _compute_per_class_table(data.y_true, t19_k1_common_pred)
    best_per_class = best_comb["per_class"]
    per_class_comparison: dict[str, dict[str, Any]] = {}
    for cls_name in CLASS_NAMES:
        b_cls = best_per_class[cls_name]
        r_cls = t19_k1_per_class[cls_name]
        per_class_comparison[cls_name] = {
            "class_id": int(b_cls["class_id"]),
            "support": int(b_cls["support"]),
            "t19_k1_f1": float(r_cls["f1"]),
            "t19_k1_precision": float(r_cls["precision"]),
            "t19_k1_recall": float(r_cls["recall"]),
            "best_combiner_f1": float(b_cls["f1"]),
            "best_combiner_precision": float(b_cls["precision"]),
            "best_combiner_recall": float(b_cls["recall"]),
            "delta_f1": float(b_cls["f1"] - r_cls["f1"]),
        }

    significance = compute_significance_vs_reference(
        data.y_true,
        best_oof_pred,
        t19_k1_common_pred,
        candidate_name=best_id,
        reference_name="t19_k1",
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    t19_k1_common_mf1 = float(baselines["t19_k1"]["common_rows"]["macro_f1"])
    t19_k1_full_mf1 = float(baselines["t19_k1"]["full_rows"]["macro_f1"])
    best_pooled_mf1 = float(best_comb["pooled"]["macro_f1"])

    wall_time = float(time.perf_counter() - t_start)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_cmd = command_str or (
        f"python scripts/run_ensemble_stage1.py --minilm {minilm_path} "
        f"--secbert {secbert_path} --t19 {t19_path} --out-dir {out_dir} "
        f"--n-bootstrap {n_bootstrap} --seed {seed}"
    )

    fitted_params_summary = {
        cid: eval_out["combiners"][cid]["fitted_meta_parameters_per_heldout_fold"]
        for cid in ("C1", "C2", "C3", "C4")
    }

    metrics_payload: dict[str, Any] = {
        "task": "T22_stage1_zero_train_logit_ensemble",
        "protocol": "leave_one_fold_out_meta_cv_sgkf_host_3",
        "seed": int(seed),
        "n_bootstrap": int(n_bootstrap),
        "n_common": data.n_common,
        "wall_time_seconds": wall_time,
        "command": resolved_cmd,
        "inputs": {
            "minilm": str(minilm_path),
            "secbert": str(secbert_path),
            "t19": str(t19_path),
        },
        "class_mapping": {
            "label2id": dict(LABEL2ID),
            "id2label": {str(k): v for k, v in ID2LABEL.items()},
        },
        "integrity": data.integrity_report,
        "baselines": baselines,
        "member_temperatures_per_heldout_fold": eval_out["member_temperatures_per_heldout_fold"],
        "combiners": eval_out["combiners"],
        "fitted_meta_parameters_per_heldout_fold": fitted_params_summary,
        "hyperparameters_chosen": eval_out["hyperparameters_chosen"],
        "best_combiner": {
            "id": best_id,
            "description": best_comb["description"],
            "pooled_macro_f1": best_pooled_mf1,
            "pooled_weighted_f1": float(best_comb["pooled"]["weighted_f1"]),
            "pooled_accuracy": float(best_comb["pooled"]["accuracy"]),
            "t19_k1_common_macro_f1": t19_k1_common_mf1,
            "t19_k1_full_macro_f1": t19_k1_full_mf1,
            "delta_macro_f1_vs_t19_k1_common": float(best_pooled_mf1 - t19_k1_common_mf1),
            "delta_macro_f1_vs_t19_k1_full": float(best_pooled_mf1 - t19_k1_full_mf1),
        },
        "per_class_f1_comparison": per_class_comparison,
        "per_class_f1": {
            best_id: {cls: float(best_per_class[cls]["f1"]) for cls in CLASS_NAMES},
            "t19_k1": {cls: float(t19_k1_per_class[cls]["f1"]) for cls in CLASS_NAMES},
        },
        "significance_vs_t19_k1": significance,
    }

    metrics_json_path = out_path / "ensemble_stage1_metrics.json"
    report_md_path = out_path / "ENSEMBLE_STAGE1_RESULTS.md"

    metrics_json_path.write_text(
        json.dumps(metrics_payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    report_md = render_stage1_report_markdown(metrics_payload, command_str=resolved_cmd)
    report_md_path.write_text(report_md, encoding="utf-8")

    return metrics_payload
