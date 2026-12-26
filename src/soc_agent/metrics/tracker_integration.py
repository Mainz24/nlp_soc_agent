"""Integration between metrics and the experiment tracker abstraction."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from soc_agent.tracking import BaseExperimentTracker


def _flatten_dict(nested: dict[str, Any], prefix: str = "") -> dict[str, float | int]:
    """Flatten a nested dictionary using dot notation; keep scalar numerics only."""
    flat: dict[str, float | int] = {}
    for key, value in nested.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten_dict(value, full_key))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[full_key] = value
        elif isinstance(value, np.integer):
            flat[full_key] = int(value)
        elif isinstance(value, np.floating):
            flat[full_key] = float(value)
    return flat


def log_metrics_to_tracker(
    tracker: BaseExperimentTracker,
    metrics_dict: dict[str, Any],
    step: int | None = None,
) -> None:
    """Log scalar metrics and confusion-matrix artifact to a tracker."""
    cm_value = metrics_dict.get("confusion_matrix")

    # Build scalar metrics excluding the confusion matrix object.
    scalar_metrics = {
        k: v for k, v in metrics_dict.items() if k != "confusion_matrix"
    }

    flattened: dict[str, float | int] = {}
    for key, value in scalar_metrics.items():
        if isinstance(value, dict):
            flattened.update(_flatten_dict(value, key))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flattened[key] = value
        elif isinstance(value, np.integer):
            flattened[key] = int(value)
        elif isinstance(value, np.floating):
            flattened[key] = float(value)

    if flattened:
        tracker.log_metrics(flattened, step=step)

    if cm_value is not None:
        if isinstance(cm_value, dict):
            cm_json = json.dumps(cm_value, indent=2)
        elif isinstance(cm_value, np.ndarray):
            cm_json = json.dumps(
                {
                    "matrix": cm_value.tolist(),
                    "shape": list(cm_value.shape),
                },
                indent=2,
            )
        else:
            cm_json = json.dumps(cm_value, indent=2, default=str)
        tracker.log_artifact_ref("confusion_matrix", cm_json)
