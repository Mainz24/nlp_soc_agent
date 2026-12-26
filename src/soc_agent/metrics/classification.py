"""Classification metrics for tactic-level evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

DEFAULT_LOGIT_ADJUSTMENT_TAUS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def _to_1d_array(y: Any) -> np.ndarray:
    """Convert input labels to a 1-D numpy array of objects/strings."""
    arr = np.asarray(y)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise ValueError("y_true and y_pred must be 1-D arrays or sequences.")
    return arr


def _resolve_labels(y_true: np.ndarray, y_pred: np.ndarray) -> list[str]:
    """Return sorted union of labels as strings (sklearn default ordering)."""
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    return [str(label) for label in labels]


def macro_f1(y_true: Any, y_pred: Any) -> float:
    """Macro-averaged F1 across the label classes present."""
    if len(np.asarray(y_true)) == 0 or len(np.asarray(y_pred)) == 0:
        return 0.0
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def weighted_f1(y_true: Any, y_pred: Any) -> float:
    """Weighted-averaged F1 across all classes."""
    if len(np.asarray(y_true)) == 0 or len(np.asarray(y_pred)) == 0:
        return 0.0
    return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))


def per_class_metrics(y_true: Any, y_pred: Any) -> dict[str, dict[str, Any]]:
    """Return per-class precision, recall, f1 and support keyed by class name."""
    y_true_arr = _to_1d_array(y_true)
    y_pred_arr = _to_1d_array(y_pred)
    if len(y_true_arr) == 0 or len(y_pred_arr) == 0:
        return {"precision": {}, "recall": {}, "f1": {}, "support": {}}

    labels = _resolve_labels(y_true_arr, y_pred_arr)

    precision, recall, fbeta, support = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        average=None,
        zero_division=0,
    )

    return {
        "precision": {label: float(precision[i]) for i, label in enumerate(labels)},
        "recall": {label: float(recall[i]) for i, label in enumerate(labels)},
        "f1": {label: float(fbeta[i]) for i, label in enumerate(labels)},
        "support": {label: int(support[i]) for i, label in enumerate(labels)},
    }


def confusion_matrix(y_true: Any, y_pred: Any, class_names: list[str]) -> np.ndarray:
    """Confusion matrix in sklearn convention: rows=true, columns=predicted."""
    return np.asarray(sk_confusion_matrix(y_true, y_pred, labels=class_names))


def confusion_matrix_to_dict(cm: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    """Serialize a confusion matrix to a JSON-safe nested dictionary."""
    cm_list = cm.tolist()
    return {
        "class_names": class_names,
        "matrix": cm_list,
        "rows_true_cols_pred": {
            true_label: {
                pred_label: int(cm_list[row_idx][col_idx])
                for col_idx, pred_label in enumerate(class_names)
            }
            for row_idx, true_label in enumerate(class_names)
        },
    }


def top_k_accuracy(
    y_true_labels: Any,
    y_pred_probs: np.ndarray,
    k: int = 5,
    *,
    class_names: list[str] | None = None,
) -> float:
    """Fraction of samples whose true label is in the top-k predicted classes.

    Args:
        y_true_labels: True class label for each sample (strings or integers).
        y_pred_probs: Predicted probability matrix of shape [n_samples, n_classes].
        k: Number of top predictions to consider.
        class_names: Optional ordered class names matching probability columns.
            Inferred from sorted unique true labels when omitted.
    """
    y_true_arr = _to_1d_array(y_true_labels)
    probs = np.asarray(y_pred_probs)

    if probs.ndim != 2:
        raise ValueError("y_pred_probs must be a 2-D array [n_samples, n_classes].")

    n_samples, n_classes = probs.shape
    if len(y_true_arr) != n_samples:
        raise ValueError("y_true_labels and y_pred_probs must have the same number of samples.")

    if n_samples == 0:
        return 0.0

    if k >= n_classes:
        return 1.0

    if class_names is None:
        inferred = sorted(set(y_true_arr.tolist()))
        if len(inferred) == n_classes:
            class_names = [str(label) for label in inferred]
        else:
            class_names = [str(i) for i in range(n_classes)]
    else:
        if len(class_names) != n_classes:
            raise ValueError(
                "class_names length must match the number of columns in y_pred_probs."
            )
        class_names = [str(name) for name in class_names]

    class_to_index = {name: idx for idx, name in enumerate(class_names)}
    top_k_indices = np.argsort(-probs, axis=1)[:, :k]
    true_indices = np.array([class_to_index.get(str(label), -1) for label in y_true_arr])
    matches = np.any(top_k_indices == true_indices[:, np.newaxis], axis=1)
    return float(np.mean(matches))


def apply_logit_adjustment(
    logits: np.ndarray,
    priors: np.ndarray,
    tau: float,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Apply post-hoc logit adjustment ``logit - tau * log(prior)`` (Menon et al.).

    Args:
        logits: 2-D array of shape ``[n_samples, n_classes]`` containing raw logits
            or log-probabilities.
        priors: 1-D array of shape ``[n_classes]`` with empirical class priors.
        tau: Adjustment temperature (``tau=0.0`` returns unmodified ``logits``).
        eps: Floor value for clipping priors before taking ``log``.
    """
    logit_mat = np.asarray(logits, dtype=np.float64)
    if logit_mat.ndim != 2:
        raise ValueError("logits must be a 2-D array [n_samples, n_classes].")
    prior_arr = np.asarray(priors, dtype=np.float64)
    if prior_arr.ndim != 1 or prior_arr.shape[0] != logit_mat.shape[1]:
        raise ValueError(
            f"priors must be 1-D of length {logit_mat.shape[1]}, got shape {prior_arr.shape}."
        )
    if float(tau) == 0.0:
        return logit_mat.copy()
    log_priors = np.log(np.clip(prior_arr, eps, 1.0))
    return logit_mat - float(tau) * log_priors[np.newaxis, :]


def evaluate_logit_adjustment(
    y_true: Any,
    scores: np.ndarray,
    *,
    taus: Sequence[float] = DEFAULT_LOGIT_ADJUSTMENT_TAUS,
    scores_are_probs: bool = False,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Evaluate post-hoc logit adjustment over pooled OOF predictions for a grid of ``tau``.

    Args:
        y_true: 1-D integer class indices of shape ``[n_samples]``.
        scores: 2-D array ``[n_samples, n_classes]`` of logits (or probabilities when
            ``scores_are_probs=True``).
        taus: Sequence of adjustment temperatures to evaluate.
        scores_are_probs: When True, convert probabilities to ``log(clip(proba, eps, 1.0))``.
        eps: Numerical floor for log operations.

    Returns:
        Dictionary with ``per_tau`` (mapping ``str(tau) -> macro_f1``), ``best_tau``,
        ``best_macro_f1``, and ``priors``.
    """
    y_true_arr = _to_1d_array(y_true).astype(np.int64)
    score_mat = np.asarray(scores, dtype=np.float64)
    if score_mat.ndim != 2:
        raise ValueError("scores must be a 2-D array [n_samples, n_classes].")
    n_samples, n_classes = score_mat.shape
    if len(y_true_arr) != n_samples:
        raise ValueError("y_true and scores must have the same number of samples.")
    if n_samples == 0:
        return {
            "per_tau": {str(float(t)): 0.0 for t in taus},
            "best_tau": float(taus[0]) if taus else 0.0,
            "best_macro_f1": 0.0,
            "priors": [0.0] * n_classes,
        }

    if np.any(y_true_arr < 0) or np.any(y_true_arr >= n_classes):
        raise ValueError(
            f"y_true contains class indices outside [0, {n_classes - 1}]."
        )

    counts = np.bincount(y_true_arr, minlength=n_classes).astype(np.float64)
    priors = counts / float(n_samples)
    base_logits = np.log(np.clip(score_mat, eps, 1.0)) if scores_are_probs else score_mat

    per_tau: dict[str, float] = {}
    best_tau = float(taus[0]) if taus else 0.0
    best_macro_f1 = -1.0
    for tau in taus:
        tau_f = float(tau)
        adjusted = apply_logit_adjustment(base_logits, priors, tau_f, eps=eps)
        y_pred_tau = np.argmax(adjusted, axis=-1)
        score_val = float(f1_score(y_true_arr, y_pred_tau, average="macro", zero_division=0))
        per_tau[str(tau_f)] = score_val
        if score_val > best_macro_f1:
            best_macro_f1 = score_val
            best_tau = tau_f

    return {
        "per_tau": per_tau,
        "best_tau": best_tau,
        "best_macro_f1": max(best_macro_f1, 0.0),
        "priors": [float(p) for p in priors],
    }


def _map_label_name(
    value: Any,
    id2label: Mapping[int, str] | Mapping[str, str] | None,
) -> str:
    if id2label is None:
        return str(value)
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in id2label:
            return str(id2label[iv])  # type: ignore[index]
        if str(iv) in id2label:
            return str(id2label[str(iv)])  # type: ignore[index]
    sv = str(value)
    if sv in id2label:
        return str(id2label[sv])  # type: ignore[index]
    return sv


def compute_pooled_oof_metrics(
    oof_df: Any,
    *,
    id2label: Mapping[int, str] | Mapping[str, str] | None = None,
    logit_adjustment_taus: Sequence[float] = DEFAULT_LOGIT_ADJUSTMENT_TAUS,
) -> dict[str, Any]:
    """Compute pooled OOF classification metrics, per-fold present-class macro-F1, and logit adjustment.

    Args:
        oof_df: DataFrame with required columns ``fold``, ``y_true``, ``y_pred`` and
            optional ``logits`` or ``proba`` (2-D probability/logit vectors per row).
        id2label: Optional mapping from integer class IDs to readable class names for
            the ``per_class`` breakdown.
        logit_adjustment_taus: Sequence of ``tau`` values for post-hoc logit adjustment.

    Returns:
        JSON-serializable metrics dictionary with pooled macro-F1 as primary metric.
    """
    required = ("fold", "y_true", "y_pred")
    missing = [col for col in required if col not in oof_df.columns]
    if missing:
        raise ValueError(f"OOF DataFrame is missing required column(s): {missing}")

    if len(oof_df) == 0:
        return {
            "primary_metric": "pooled_macro_f1",
            "n_samples": 0,
            "n_folds": 0,
            "pooled_macro_f1": 0.0,
            "pooled_weighted_f1": 0.0,
            "pooled_accuracy": 0.0,
            "per_class": {"precision": {}, "recall": {}, "f1": {}, "support": {}},
            "per_fold_present_macro_f1": {},
            "worst_fold": None,
            "worst_fold_macro_f1": 0.0,
            "logit_adjustment": None,
        }

    y_true_raw = np.asarray(oof_df["y_true"].to_list())
    y_pred_raw = np.asarray(oof_df["y_pred"].to_list())
    folds_raw = np.asarray(oof_df["fold"].to_list())

    pooled_macro = float(f1_score(y_true_raw, y_pred_raw, average="macro", zero_division=0))
    pooled_weighted = float(f1_score(y_true_raw, y_pred_raw, average="weighted", zero_division=0))
    pooled_acc = float(accuracy_score(y_true_raw, y_pred_raw))

    y_true_named = np.array([_map_label_name(v, id2label) for v in y_true_raw], dtype=object)
    y_pred_named = np.array([_map_label_name(v, id2label) for v in y_pred_raw], dtype=object)
    per_class = per_class_metrics(y_true_named, y_pred_named)

    per_fold_present: dict[str, float] = {}
    for fold_val in sorted(set(folds_raw.tolist())):
        mask = folds_raw == fold_val
        yt_f = y_true_raw[mask]
        yp_f = y_pred_raw[mask]
        present_labels = sorted(set(yt_f.tolist()))
        fold_mf1 = (
            float(
                f1_score(
                    yt_f,
                    yp_f,
                    labels=present_labels,
                    average="macro",
                    zero_division=0,
                )
            )
            if present_labels
            else 0.0
        )
        per_fold_present[str(fold_val)] = fold_mf1

    worst_fold_key: str | None = None
    worst_fold_val = 0.0
    if per_fold_present:
        worst_fold_key = min(per_fold_present, key=lambda k: per_fold_present[k])
        worst_fold_val = per_fold_present[worst_fold_key]

    logit_adj: dict[str, Any] | None = None
    score_col: str | None = None
    scores_are_probs = False
    if "logits" in oof_df.columns and not oof_df["logits"].isna().any():
        score_col = "logits"
        scores_are_probs = False
    elif "proba" in oof_df.columns and not oof_df["proba"].isna().any():
        score_col = "proba"
        scores_are_probs = True

    if score_col is not None:
        score_matrix = np.vstack([np.asarray(row, dtype=np.float64) for row in oof_df[score_col].to_list()])
        logit_adj = evaluate_logit_adjustment(
            y_true_raw,
            score_matrix,
            taus=logit_adjustment_taus,
            scores_are_probs=scores_are_probs,
        )

    return {
        "primary_metric": "pooled_macro_f1",
        "n_samples": int(len(oof_df)),
        "n_folds": len(per_fold_present),
        "pooled_macro_f1": pooled_macro,
        "pooled_weighted_f1": pooled_weighted,
        "pooled_accuracy": pooled_acc,
        "per_class": per_class,
        "per_fold_present_macro_f1": per_fold_present,
        "worst_fold": worst_fold_key,
        "worst_fold_macro_f1": worst_fold_val,
        "logit_adjustment": logit_adj,
    }
