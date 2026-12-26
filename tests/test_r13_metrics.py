"""Tests for R13: comprehensive classification metrics module."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import ANY, MagicMock

import numpy as np
import pytest
from sklearn.metrics import (
    confusion_matrix as sklearn_confusion_matrix,
)
from sklearn.metrics import (
    f1_score as sklearn_f1_score,
)
from sklearn.metrics import (
    precision_recall_fscore_support,
)

from soc_agent.metrics import (
    confusion_matrix,
    confusion_matrix_to_dict,
    latency_percentiles,
    log_metrics_to_tracker,
    macro_f1,
    per_class_metrics,
    top_k_accuracy,
    weighted_f1,
)
from soc_agent.tracking import LocalJsonExperimentTracker

N_CLASSES = 14


# ---------------------------------------------------------------------------
# Property-style tests against scikit-learn using random arrays
# ---------------------------------------------------------------------------


def _random_labels(n_samples: int, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, N_CLASSES, size=n_samples).tolist()
    y_pred = rng.integers(0, N_CLASSES, size=n_samples).tolist()
    return y_true, y_pred


@pytest.mark.parametrize("seed", range(10))
def test_macro_f1_matches_sklearn(seed: int) -> None:
    y_true, y_pred = _random_labels(200, seed)
    expected = sklearn_f1_score(y_true, y_pred, average="macro", zero_division=0)
    assert macro_f1(y_true, y_pred) == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_weighted_f1_matches_sklearn(seed: int) -> None:
    y_true, y_pred = _random_labels(200, seed)
    expected = sklearn_f1_score(y_true, y_pred, average="weighted", zero_division=0)
    assert weighted_f1(y_true, y_pred) == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_per_class_precision_matches_sklearn(seed: int) -> None:
    y_true, y_pred = _random_labels(200, seed)
    result = per_class_metrics(y_true, y_pred)
    labels = sorted(set(y_true) | set(y_pred))
    expected = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )[0]
    for i, label in enumerate(labels):
        assert result["precision"][str(label)] == pytest.approx(expected[i], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_per_class_recall_matches_sklearn(seed: int) -> None:
    y_true, y_pred = _random_labels(200, seed)
    result = per_class_metrics(y_true, y_pred)
    labels = sorted(set(y_true) | set(y_pred))
    expected = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )[1]
    for i, label in enumerate(labels):
        assert result["recall"][str(label)] == pytest.approx(expected[i], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_per_class_f1_matches_sklearn(seed: int) -> None:
    y_true, y_pred = _random_labels(200, seed)
    result = per_class_metrics(y_true, y_pred)
    labels = sorted(set(y_true) | set(y_pred))
    expected = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )[2]
    for i, label in enumerate(labels):
        assert result["f1"][str(label)] == pytest.approx(expected[i], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_per_class_support_matches_sklearn(seed: int) -> None:
    y_true, y_pred = _random_labels(200, seed)
    result = per_class_metrics(y_true, y_pred)
    labels = sorted(set(y_true) | set(y_pred))
    expected = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )[3]
    for i, label in enumerate(labels):
        assert result["support"][str(label)] == int(expected[i])


@pytest.mark.parametrize("seed", range(10))
def test_confusion_matrix_matches_sklearn(seed: int) -> None:
    y_true, y_pred = _random_labels(100, seed)
    class_names = [str(i) for i in sorted(set(y_true) | set(y_pred))]
    expected = sklearn_confusion_matrix(y_true, y_pred, labels=class_names)
    cm = confusion_matrix(y_true, y_pred, class_names)
    np.testing.assert_array_equal(cm, expected)


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


def test_empty_arrays() -> None:
    y_true: list[int] = []
    y_pred: list[int] = []
    assert macro_f1(y_true, y_pred) == 0.0
    assert weighted_f1(y_true, y_pred) == 0.0
    result = per_class_metrics(y_true, y_pred)
    assert result == {"precision": {}, "recall": {}, "f1": {}, "support": {}}


def test_single_class() -> None:
    y_true = ["A", "A", "A", "A"]
    y_pred = ["A", "A", "A", "A"]
    assert macro_f1(y_true, y_pred) == pytest.approx(1.0)
    assert weighted_f1(y_true, y_pred) == pytest.approx(1.0)


def test_all_predictions_wrong() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [1, 1, 0, 0]
    assert macro_f1(y_true, y_pred) == pytest.approx(0.0)
    assert weighted_f1(y_true, y_pred) == pytest.approx(0.0)


def test_per_class_metrics_structure() -> None:
    y_true = ["a", "a", "b", "b", "c"]
    y_pred = ["a", "b", "b", "c", "c"]
    result = per_class_metrics(y_true, y_pred)
    assert set(result.keys()) == {"precision", "recall", "f1", "support"}
    for values in result.values():
        assert isinstance(values, dict)


def test_confusion_matrix_shape_and_values() -> None:
    y_true = ["a", "a", "b", "b"]
    y_pred = ["a", "b", "a", "b"]
    class_names = ["a", "b"]
    cm = confusion_matrix(y_true, y_pred, class_names)
    assert cm.shape == (2, 2)
    expected = np.array([[1, 1], [1, 1]])
    np.testing.assert_array_equal(cm, expected)


def test_confusion_matrix_to_dict_roundtrip() -> None:
    class_names = ["x", "y"]
    cm = np.array([[3, 1], [0, 2]])
    dct = confusion_matrix_to_dict(cm, class_names)
    assert dct["class_names"] == class_names
    assert dct["matrix"] == [[3, 1], [0, 2]]
    assert dct["rows_true_cols_pred"]["x"]["y"] == 1
    json.dumps(dct)  # JSON serializable


# ---------------------------------------------------------------------------
# Top-K accuracy tests
# ---------------------------------------------------------------------------


def test_top_k_accuracy_perfect_predictions() -> None:
    class_names = ["c0", "c1", "c2"]
    y_true = ["c0", "c1", "c2"]
    probs = np.eye(3)
    assert top_k_accuracy(y_true, probs, k=1, class_names=class_names) == pytest.approx(1.0)


def test_top_k_accuracy_k1_matches_accuracy() -> None:
    class_names = ["c0", "c1", "c2"]
    y_true = ["c0", "c1", "c2", "c0"]
    probs = np.array(
        [
            [0.9, 0.05, 0.05],  # correct
            [0.2, 0.7, 0.1],  # correct
            [0.3, 0.3, 0.4],  # correct
            [0.1, 0.8, 0.1],  # wrong
        ]
    )
    assert top_k_accuracy(y_true, probs, k=1, class_names=class_names) == pytest.approx(0.75)


def test_top_k_accuracy_k_greater_than_classes() -> None:
    class_names = ["c0", "c1"]
    y_true = ["c0", "c1"]
    probs = np.array([[0.1, 0.9], [0.9, 0.1]])
    assert top_k_accuracy(y_true, probs, k=5, class_names=class_names) == pytest.approx(1.0)


def test_top_k_accuracy_empty() -> None:
    class_names = ["c0", "c1"]
    y_true: list[str] = []
    probs = np.zeros((0, 2))
    assert top_k_accuracy(y_true, probs, k=1, class_names=class_names) == pytest.approx(0.0)


def test_top_k_accuracy_inferred_class_names() -> None:
    y_true = [0, 1, 2]
    probs = np.eye(3)
    assert top_k_accuracy(y_true, probs, k=1) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Latency helper tests
# ---------------------------------------------------------------------------


def test_latency_percentiles_known_values() -> None:
    latencies = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = latency_percentiles(latencies)
    assert result["p50"] == pytest.approx(3.0)
    assert result["p95"] == pytest.approx(4.8)
    assert result["mean"] == pytest.approx(3.0)
    assert result["count"] == 5


def test_latency_percentiles_empty() -> None:
    result = latency_percentiles([])
    assert result == {"p50": 0.0, "p95": 0.0, "mean": 0.0, "count": 0}


def test_latency_percentiles_rounding() -> None:
    result = latency_percentiles([1.23456, 2.34567, 3.45678])
    assert len(str(result["p50"]).split(".")[-1]) <= 4
    assert len(str(result["p95"]).split(".")[-1]) <= 4
    assert len(str(result["mean"]).split(".")[-1]) <= 4


# ---------------------------------------------------------------------------
# Tracker integration tests
# ---------------------------------------------------------------------------


def test_log_metrics_to_tracker_calls_log_metrics() -> None:
    tracker = MagicMock(spec=LocalJsonExperimentTracker)
    metrics = {"macro_f1": 0.85, "weighted_f1": 0.87}
    log_metrics_to_tracker(tracker, metrics, step=3)
    tracker.log_metrics.assert_called_once_with(
        {"macro_f1": 0.85, "weighted_f1": 0.87}, step=3
    )
    tracker.log_artifact_ref.assert_not_called()


def test_log_metrics_to_tracker_flattens_nested() -> None:
    tracker = MagicMock(spec=LocalJsonExperimentTracker)
    metrics: dict[str, Any] = {
        "per_class": {
            "recall": {"tactic_A": 0.85, "tactic_B": 0.90},
            "precision": {"tactic_A": 0.80, "tactic_B": 0.95},
        },
        "macro_f1": 0.88,
    }
    log_metrics_to_tracker(tracker, metrics)
    called_args, called_kwargs = tracker.log_metrics.call_args
    flattened = called_args[0]
    assert flattened["per_class.recall.tactic_A"] == 0.85
    assert flattened["per_class.recall.tactic_B"] == 0.90
    assert flattened["per_class.precision.tactic_A"] == 0.80
    assert flattened["per_class.precision.tactic_B"] == 0.95
    assert flattened["macro_f1"] == 0.88


def test_log_metrics_to_tracker_logs_confusion_matrix() -> None:
    tracker = MagicMock(spec=LocalJsonExperimentTracker)
    cm = np.array([[3, 1], [0, 2]])
    metrics: dict[str, Any] = {"macro_f1": 0.88, "confusion_matrix": cm}
    log_metrics_to_tracker(tracker, metrics)
    tracker.log_metrics.assert_called_once_with({"macro_f1": 0.88}, step=None)
    tracker.log_artifact_ref.assert_called_once()
    name, json_str = tracker.log_artifact_ref.call_args[0]
    assert name == "confusion_matrix"
    parsed = json.loads(json_str)
    assert parsed["matrix"] == [[3, 1], [0, 2]]


def test_log_metrics_to_tracker_logs_cm_dict() -> None:
    tracker = MagicMock(spec=LocalJsonExperimentTracker)
    cm_dict = confusion_matrix_to_dict(np.array([[3, 1], [0, 2]]), ["a", "b"])
    metrics: dict[str, Any] = {"confusion_matrix": cm_dict}
    log_metrics_to_tracker(tracker, metrics)
    tracker.log_artifact_ref.assert_called_once_with("confusion_matrix", ANY)
    name, json_str = tracker.log_artifact_ref.call_args[0]
    assert json.loads(json_str)["class_names"] == ["a", "b"]


# ---------------------------------------------------------------------------
# Integration test with real LocalJsonExperimentTracker
# ---------------------------------------------------------------------------


def test_integration_local_json_tracker(tmp_path: Path) -> None:
    tracker = LocalJsonExperimentTracker(
        experiment_name="metrics_test",
        output_dir=str(tmp_path / "outputs"),
    )
    tracker.start_run("metrics_run")

    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 1, 2, 1, 1, 2]
    cm = confusion_matrix(y_true, y_pred, ["0", "1", "2"])

    metrics: dict[str, Any] = {
        "macro_f1": macro_f1(y_true, y_pred),
        "weighted_f1": weighted_f1(y_true, y_pred),
        "per_class": per_class_metrics(y_true, y_pred),
        "confusion_matrix": cm,
    }
    log_metrics_to_tracker(tracker, metrics, step=0)
    tracker.end_run()

    assert tracker.run_dir is not None
    metrics_file = tracker.run_dir / "metrics.json"
    assert metrics_file.exists()
    with open(metrics_file, "r", encoding="utf-8") as f:
        logged = json.load(f)
    assert any(entry.get("macro_f1") == metrics["macro_f1"] for entry in logged)
    assert any(entry.get("per_class.recall.1") is not None for entry in logged)
    artifact_file = tracker.run_dir / "artifact_refs.json"
    assert artifact_file.exists()


# ---------------------------------------------------------------------------
# Input validation / error tests
# ---------------------------------------------------------------------------


def test_top_k_accuracy_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same number of samples"):
        top_k_accuracy(["a", "b"], np.zeros((3, 2)), k=1, class_names=["a", "b"])


def test_top_k_accuracy_rejects_non_2d_probs() -> None:
    with pytest.raises(ValueError, match="2-D array"):
        top_k_accuracy(["a"], np.zeros(3), k=1)


def test_confusion_matrix_mismatched_input_lengths() -> None:
    with pytest.raises(ValueError):
        confusion_matrix([0, 1, 2], [0, 1], ["0", "1", "2"])
