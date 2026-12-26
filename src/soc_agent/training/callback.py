"""HuggingFace Trainer callback streaming metrics to BaseExperimentTracker.

Implements R16.1: VertexMetricsCallback with fail-safe isolation from tracker
failures (network, quotas, disk).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

import numpy as np
from transformers import TrainerCallback, TrainerControl, TrainingArguments

from soc_agent.utils.tracker import BaseExperimentTracker

logger = logging.getLogger("nlp_soc.training.callback")


def _extract_scalar_metrics(logs: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Return only JSON-safe numeric scalars from a HuggingFace logs dict."""
    if not logs:
        return {}
    clean: Dict[str, float] = {}
    for key, value in logs.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            clean[key] = float(value)
        elif isinstance(value, np.generic):
            item_val = value.item()
            if isinstance(item_val, (int, float)):
                clean[key] = float(item_val)
    return clean


class VertexMetricsCallback(TrainerCallback):
    """Streams HuggingFace Trainer metrics into a BaseExperimentTracker backend.

    Supports both VertexAIExperimentTracker and LocalJsonExperimentTracker. All
    tracker calls are wrapped in try/except so that tracker failures never crash
    the training loop.
    """

    def __init__(self, tracker: BaseExperimentTracker, eval_prefix: str = "eval_") -> None:
        super().__init__()
        self.tracker = tracker
        self.eval_prefix = eval_prefix

    def on_log(
        self,
        args: TrainingArguments,
        state: Any,
        control: TrainerControl,
        logs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        metrics = _extract_scalar_metrics(logs)
        if not metrics:
            return
        try:
            self.tracker.log_metrics(metrics, step=state.global_step)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "VertexMetricsCallback failed to log training metrics at step %s: %s",
                state.global_step,
                exc,
            )

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: Any,
        control: TrainerControl,
        metrics: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        if not metrics:
            return

        try:
            scalar_metrics = _extract_scalar_metrics(metrics)
            self.tracker.log_metrics(scalar_metrics, step=state.global_step)

            confusion_matrix = metrics.get("eval_confusion_matrix")
            if confusion_matrix is not None:
                if isinstance(confusion_matrix, (list, dict)):
                    json_str = json.dumps(confusion_matrix)
                else:
                    json_str = json.dumps(confusion_matrix.tolist())
                self.tracker.log_artifact_ref("eval_confusion_matrix", json_str)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "VertexMetricsCallback failed to log evaluation metrics at step %s: %s",
                state.global_step,
                exc,
            )

    def on_train_end(
        self,
        args: TrainingArguments,
        state: Any,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        try:
            self.tracker.log_metrics({"train_status": 1.0}, step=state.global_step)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "VertexMetricsCallback failed to log train_end event at step %s: %s",
                state.global_step,
                exc,
            )
