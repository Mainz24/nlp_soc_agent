"""Compute-metrics adapter for HuggingFace Trainer.

Implements R16.4: map EvalPrediction to accuracy, macro_f1, weighted_f1.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score
from transformers.trainer_utils import EvalPrediction

from soc_agent.metrics.classification import macro_f1, weighted_f1


def compute_metrics_for_hf(eval_pred: EvalPrediction) -> dict[str, float]:
    """Compute classification metrics from HuggingFace EvalPrediction.

    Args:
        eval_pred: HuggingFace EvalPrediction containing ``predictions``
            (logits) and ``label_ids``.

    Returns:
        Dictionary with ``accuracy``, ``macro_f1``, and ``weighted_f1``.
    """
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    predictions = np.argmax(logits, axis=1)

    if len(labels) == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0}

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": macro_f1(labels, predictions),
        "weighted_f1": weighted_f1(labels, predictions),
    }
