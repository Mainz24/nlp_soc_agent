"""Metrics module for NLP SOC Agent classification evaluation."""

from __future__ import annotations

from .classification import (
    DEFAULT_LOGIT_ADJUSTMENT_TAUS,
    apply_logit_adjustment,
    compute_pooled_oof_metrics,
    confusion_matrix,
    confusion_matrix_to_dict,
    evaluate_logit_adjustment,
    macro_f1,
    per_class_metrics,
    top_k_accuracy,
    weighted_f1,
)
from .latency import latency_percentiles
from .tracker_integration import log_metrics_to_tracker

__all__ = [
    "DEFAULT_LOGIT_ADJUSTMENT_TAUS",
    "apply_logit_adjustment",
    "compute_pooled_oof_metrics",
    "evaluate_logit_adjustment",
    "macro_f1",
    "weighted_f1",
    "per_class_metrics",
    "confusion_matrix",
    "confusion_matrix_to_dict",
    "top_k_accuracy",
    "latency_percentiles",
    "log_metrics_to_tracker",
]
