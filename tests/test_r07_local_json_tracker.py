"""Tests for R07: LocalJsonExperimentTracker offline file logger."""

import csv
import json
from pathlib import Path

from soc_agent.utils.tracker import LocalJsonExperimentTracker


def test_r07_structured_file_outputs(tmp_path: Path):
    """Asserts that params.json, metrics.json, metrics.csv, and classification_report.json are created."""
    output_dir = tmp_path / "outputs"
    tracker = LocalJsonExperimentTracker(
        experiment_name="mitre_tactic_triage",
        output_dir=str(output_dir),
    )
    tracker.start_run("smoke_run_01", tags={"runner": "local_cpu"})

    # 1. Log parameters
    tracker.log_params(
        {
            "learning_rate": 0.0001,
            "batch_size": 8,
            "model": "secbert",
            "num_classes": 14,
        }
    )

    # 2. Log step-wise metrics
    tracker.log_metrics({"train/loss": 0.95, "eval/macro_f1": 0.65}, step=1)
    tracker.log_metrics({"train/loss": 0.45, "eval/macro_f1": 0.82}, step=2)

    # 3. Log classification report
    report = {
        "Initial Access": {"precision": 0.85, "recall": 0.80, "f1-score": 0.82, "support": 40},
        "Execution": {"precision": 0.90, "recall": 0.88, "f1-score": 0.89, "support": 60},
        "macro avg": {"precision": 0.875, "recall": 0.84, "f1-score": 0.855, "support": 100},
        "weighted avg": {"precision": 0.88, "recall": 0.85, "f1-score": 0.86, "support": 100},
    }
    tracker.log_classification_report(report)

    # 4. Log artifact ref and model checkpoint
    tracker.log_artifact_ref("data_source", "s3://soc-telemetry/processed/tactics_v1.parquet")
    tracker.log_model_checkpoint(
        model_name="secbert-soc",
        hf_repo_id="mainz24/secbert-soc-tactic",
        commit_sha="fedcba987654",
        s3_backup_uri="s3://soc-models/checkpoints/smoke_run_01/model.safetensors",
    )

    tracker.end_run()

    # Verify run directory structure
    run_dir = tracker.run_dir
    assert run_dir is not None
    assert run_dir.exists()

    # Check params.json
    params_file = run_dir / "params.json"
    assert params_file.exists()
    with open(params_file, "r", encoding="utf-8") as f:
        params_data = json.load(f)
    assert params_data["learning_rate"] == 0.0001
    assert params_data["model"] == "secbert"
    assert (
        params_data["artifact_ref_data_source"] == "s3://soc-telemetry/processed/tactics_v1.parquet"
    )

    # Check metrics.json
    metrics_file = run_dir / "metrics.json"
    assert metrics_file.exists()
    with open(metrics_file, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)
    assert len(metrics_data) >= 2
    assert metrics_data[0]["step"] == 1
    assert metrics_data[0]["train/loss"] == 0.95
    assert metrics_data[1]["step"] == 2
    assert metrics_data[1]["train/loss"] == 0.45

    # Check metrics.csv
    csv_file = run_dir / "metrics.csv"
    assert csv_file.exists()
    with open(csv_file, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) >= 2
    assert "train/loss" in reader[0]
    assert "eval/macro_f1" in reader[0]
    assert float(reader[0]["train/loss"]) == 0.95

    # Check classification_report.json
    report_file = run_dir / "classification_report.json"
    assert report_file.exists()
    with open(report_file, "r", encoding="utf-8") as f:
        report_data = json.load(f)
    assert "Initial Access" in report_data
    assert report_data["Initial Access"]["f1-score"] == 0.82

    # Check Overleaf LaTeX table export
    tex_file = run_dir / "table_results.tex"
    assert tex_file.exists()
    tex_content = tex_file.read_text(encoding="utf-8")
    assert "\\begin{table}" in tex_content
    assert "Initial Access" in tex_content
    assert "\\textbf{0.820}" in tex_content


def test_r07_environment_detection_in_tags(monkeypatch, tmp_path: Path):
    """Asserts that execution environment (kaggle, colab, vps) is properly recorded in tags.json."""
    output_dir = tmp_path / "runs"

    # Default: VPS control plane
    tracker = LocalJsonExperimentTracker("test_env", output_dir=str(output_dir))
    tracker.start_run("run_vps")
    tags_file = tracker.run_dir / "tags.json"
    assert tags_file.exists()
    with open(tags_file, "r", encoding="utf-8") as f:
        tags = json.load(f)
    assert tags["env"] == "vps_control_plane"
    tracker.end_run()

    # Kaggle environment
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    tracker_kaggle = LocalJsonExperimentTracker("test_env", output_dir=str(output_dir))
    tracker_kaggle.start_run("run_kaggle")
    with open(tracker_kaggle.run_dir / "tags.json", "r", encoding="utf-8") as f:
        tags_k = json.load(f)
    assert tags_k["env"] == "kaggle"
    tracker_kaggle.end_run()


def test_r07_log_artifact_file(tmp_path: Path):
    """Asserts that local file artifacts are safely copied into the run artifacts folder."""
    output_dir = tmp_path / "runs"
    tracker = LocalJsonExperimentTracker("test_artifacts", output_dir=str(output_dir))
    tracker.start_run("run_art")

    dummy_plot = tmp_path / "confusion_matrix.png"
    dummy_plot.write_bytes(b"\x89PNG\r\n\x1a\nfakeimagebytes")

    tracker.log_artifact(str(dummy_plot), artifact_subpath="plots")
    copied = tracker.run_dir / "artifacts" / "plots" / "confusion_matrix.png"
    assert copied.exists()
    assert copied.read_bytes() == b"\x89PNG\r\n\x1a\nfakeimagebytes"
    tracker.end_run()
