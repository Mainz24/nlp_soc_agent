"""Tests for R16.4: compute_metrics_for_hf adapter."""

from __future__ import annotations

import numpy as np
import pytest
from transformers.trainer_utils import EvalPrediction

from soc_agent.training.metrics_utils import compute_metrics_for_hf


def test_compute_metrics_perfect_predictions():
    logits = np.array(
        [
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
        ]
    )
    labels = np.array([0, 1, 2])
    result = compute_metrics_for_hf(EvalPrediction(predictions=logits, label_ids=labels))

    assert result["accuracy"] == pytest.approx(1.0)
    assert result["macro_f1"] == pytest.approx(1.0)
    assert result["weighted_f1"] == pytest.approx(1.0)


def test_compute_metrics_mixed_predictions():
    logits = np.array(
        [
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],  # wrong: should be class 2
        ]
    )
    labels = np.array([0, 1, 2])
    result = compute_metrics_for_hf(EvalPrediction(predictions=logits, label_ids=labels))

    assert result["accuracy"] == pytest.approx(2 / 3)
    assert 0.0 < result["macro_f1"] < 1.0
    assert 0.0 < result["weighted_f1"] < 1.0


def test_compute_metrics_returns_floats():
    rng = np.random.default_rng(42)
    logits = rng.standard_normal((16, 4))
    labels = rng.integers(0, 4, size=16)
    result = compute_metrics_for_hf(EvalPrediction(predictions=logits, label_ids=labels))

    assert set(result.keys()) == {"accuracy", "macro_f1", "weighted_f1"}
    for value in result.values():
        assert isinstance(value, float)


def test_compute_metrics_empty_labels():
    logits = np.zeros((0, 3))
    labels = np.array([])
    result = compute_metrics_for_hf(EvalPrediction(predictions=logits, label_ids=labels))

    assert result["accuracy"] == pytest.approx(0.0)
    assert result["macro_f1"] == pytest.approx(0.0)
    assert result["weighted_f1"] == pytest.approx(0.0)
