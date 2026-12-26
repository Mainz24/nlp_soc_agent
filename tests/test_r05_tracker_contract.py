"""Tests for R05: Pluggable experiment-tracking interface BaseExperimentTracker contract."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from soc_agent.utils.tracker import (
    BaseExperimentTracker,
    LocalJsonExperimentTracker,
    VertexAIExperimentTracker,
)


def test_r05_base_tracker_is_abstract():
    """Asserts that BaseExperimentTracker cannot be instantiated directly."""
    with pytest.raises(TypeError):
        BaseExperimentTracker("test_exp")  # type: ignore[abstract]


@pytest.fixture(params=["local_json", "vertex_ai"])
def tracker_instance(request, tmp_path: Path):
    """Provides instances of all tracker backends for contract testing."""
    if request.param == "local_json":
        tracker = LocalJsonExperimentTracker(
            experiment_name="test_experiment",
            output_dir=str(tmp_path / "runs"),
        )
        yield tracker
    elif request.param == "vertex_ai":
        mock_aiplatform = MagicMock()
        tracker = VertexAIExperimentTracker(
            experiment_name="test_experiment",
            project_id="test-project",
            location="us-central1",
            aiplatform_module=mock_aiplatform,
        )
        yield tracker


def test_r05_tracker_lifecycle_contract(tracker_instance: BaseExperimentTracker):
    """Contract test: start_run, is_active, current_run_name, end_run."""
    tracker = tracker_instance
    assert not tracker.is_active

    tracker.start_run("run-contract-01", tags={"tier": "test"})
    assert tracker.is_active
    assert tracker.current_run_name == "run-contract-01"

    tracker.end_run()
    assert not tracker.is_active


def test_r05_tracker_logging_methods_contract(tracker_instance: BaseExperimentTracker):
    """Contract test: log_params, log_metrics, log_artifact_ref, log_model_checkpoint."""
    tracker = tracker_instance
    tracker.start_run("run-logging-test")

    # 1. log_params
    tracker.log_params({"lr": 0.001, "batch_size": 16, "nested": {"k": "v"}})

    # 2. log_metrics (scalar and with step)
    tracker.log_metrics({"train/loss": 0.542, "eval/macro_f1": 0.812}, step=1)
    tracker.log_metric("eval/accuracy", 0.89, step=1)

    # 3. log_artifact_ref
    tracker.log_artifact_ref(
        "s3_parquet",
        "s3://soc-telemetry/processed/tactics_v1.parquet",
    )
    tracker.log_artifact_ref(
        "kaggle_dataset",
        "kaggle://mainz24/soc-telemetry-parquet",
    )

    # 4. set_tag and set_tags
    tracker.set_tag("fold", "0")
    tracker.set_tags({"arch": "secbert", "compute": "kaggle"})

    # 5. log_classification_report
    report = {
        "Discovery": {"precision": 0.9, "recall": 0.85, "f1-score": 0.87, "support": 100},
        "Execution": {"precision": 0.8, "recall": 0.75, "f1-score": 0.77, "support": 50},
        "macro avg": {"precision": 0.85, "recall": 0.80, "f1-score": 0.82, "support": 150},
        "weighted avg": {"precision": 0.86, "recall": 0.81, "f1-score": 0.83, "support": 150},
    }
    tracker.log_classification_report(report)

    # 6. log_model_checkpoint
    tracker.log_model_checkpoint(
        model_name="secbert-soc",
        hf_repo_id="mainz24/secbert-soc-tactic",
        commit_sha="a1b2c3d4e5f6",
        s3_backup_uri="s3://soc-models/checkpoints/run-logging-test/model.safetensors",
    )

    tracker.finish()
    assert not tracker.is_active


def test_r05_tracker_context_manager_contract(tracker_instance: BaseExperimentTracker):
    """Contract test: tracker acts as a context manager and auto-closes."""
    tracker = tracker_instance
    with tracker.start_run("context-run") as run:
        assert run.is_active
        run.log_params({"env": "test"})
        run.log_metrics({"step_loss": 0.12}, step=10)

    assert not tracker.is_active
