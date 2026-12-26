"""Tests for R16.1: VertexMetricsCallback fail-safe tracker integration."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from transformers import TrainerControl, TrainingArguments

from soc_agent.tracking import LocalJsonExperimentTracker
from soc_agent.training.callback import VertexMetricsCallback, _extract_scalar_metrics


class FakeState:
    """Minimal stand-in for HF Trainer state."""

    def __init__(self, global_step: int = 7):
        self.global_step = global_step


def test_extract_scalar_metrics_filters_non_numeric():
    logs = {
        "loss": 0.42,
        "learning_rate": 1e-5,
        "epoch": 1.0,
        "grad_norm": 0.99,
        "text": "should be ignored",
        "flag": True,
    }
    result = _extract_scalar_metrics(logs)
    assert result == {
        "loss": 0.42,
        "learning_rate": 1e-5,
        "epoch": 1.0,
        "grad_norm": 0.99,
    }


def test_extract_scalar_metrics_empty():
    assert _extract_scalar_metrics({}) == {}
    assert _extract_scalar_metrics(None) == {}


def test_extract_scalar_metrics_handles_numpy_scalars():
    import numpy as np

    logs = {
        "loss": np.float32(0.42),
        "epoch": np.int64(2),
        "learning_rate": 1e-5,
        "ignored_array": np.array([1.0, 2.0]),
        "flag": True,
    }
    result = _extract_scalar_metrics(logs)
    assert result == {
        "loss": pytest.approx(0.42),
        "epoch": pytest.approx(2.0),
        "learning_rate": 1e-5,
    }


def test_on_log_streams_metrics(tmp_path):
    tracker = LocalJsonExperimentTracker(
        experiment_name="callback_test",
        output_dir=str(tmp_path / "outputs"),
    )
    tracker.start_run("callback_run")
    callback = VertexMetricsCallback(tracker)

    args = MagicMock(spec=TrainingArguments)
    state = FakeState(global_step=10)
    control = TrainerControl()

    callback.on_log(args, state, control, logs={"loss": 0.5, "learning_rate": 2e-5})

    assert tracker.run_dir is not None
    metrics_file = tracker.run_dir / "metrics.json"
    assert metrics_file.exists()
    logged = metrics_file.read_text(encoding="utf-8")
    assert '"loss": 0.5' in logged
    assert '"learning_rate": 2e-05' in logged


def test_on_evaluate_logs_metrics_and_confusion_matrix(tmp_path):
    tracker = LocalJsonExperimentTracker(
        experiment_name="callback_test",
        output_dir=str(tmp_path / "outputs"),
    )
    tracker.start_run("callback_eval_run")
    callback = VertexMetricsCallback(tracker)

    args = MagicMock(spec=TrainingArguments)
    state = FakeState(global_step=20)
    control = TrainerControl()

    callback.on_evaluate(
        args,
        state,
        control,
        metrics={
            "eval_loss": 0.3,
            "eval_macro_f1": 0.85,
            "eval_confusion_matrix": [[3, 1], [0, 2]],
        },
    )

    assert tracker.run_dir is not None
    metrics = tracker.run_dir / "metrics.json"
    assert metrics.exists()
    assert '"eval_loss": 0.3' in metrics.read_text(encoding="utf-8")

    refs = tracker.run_dir / "artifact_refs.json"
    assert refs.exists()
    assert "eval_confusion_matrix" in refs.read_text(encoding="utf-8")


def test_on_train_end_logs_status(tmp_path):
    tracker = LocalJsonExperimentTracker(
        experiment_name="callback_test",
        output_dir=str(tmp_path / "outputs"),
    )
    tracker.start_run("callback_end_run")
    callback = VertexMetricsCallback(tracker)

    args = MagicMock(spec=TrainingArguments)
    state = FakeState(global_step=100)
    control = TrainerControl()

    callback.on_train_end(args, state, control)

    metrics = tracker.run_dir / "metrics.json"
    assert metrics.exists()
    assert '"train_status": 1.0' in metrics.read_text(encoding="utf-8")


def test_on_log_is_fail_safe():
    tracker = MagicMock(spec=LocalJsonExperimentTracker)
    tracker.log_metrics.side_effect = RuntimeError("Vertex AI unavailable")
    callback = VertexMetricsCallback(tracker)

    args = MagicMock(spec=TrainingArguments)
    state = FakeState(global_step=5)
    control = TrainerControl()

    # Should not raise
    callback.on_log(args, state, control, logs={"loss": 0.1})


def test_on_evaluate_is_fail_safe():
    tracker = MagicMock(spec=LocalJsonExperimentTracker)
    tracker.log_metrics.side_effect = RuntimeError("Vertex AI quota exceeded")
    callback = VertexMetricsCallback(tracker)

    args = MagicMock(spec=TrainingArguments)
    state = FakeState(global_step=5)
    control = TrainerControl()

    # Should not raise
    callback.on_evaluate(args, state, control, metrics={"eval_loss": 0.2})


def test_on_train_end_is_fail_safe():
    tracker = MagicMock(spec=LocalJsonExperimentTracker)
    tracker.log_metrics.side_effect = ConnectionError("Network down")
    callback = VertexMetricsCallback(tracker)

    args = MagicMock(spec=TrainingArguments)
    state = FakeState(global_step=5)
    control = TrainerControl()

    # Should not raise
    callback.on_train_end(args, state, control)
