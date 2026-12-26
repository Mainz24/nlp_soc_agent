"""Tests for R06: VertexAIExperimentTracker remote backend integration."""

import ast
import json
import re
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

from soc_agent.dispatch import KernelBuilder
from soc_agent.utils.tracker import (
    VertexAIExperimentTracker,
    build_run_name,
    get_tracker,
    sanitize_vertex_experiment_id,
)


def test_r06_run_name_pattern():
    """Asserts that build_run_name formats run name according to {model}-{fold}-{gitsha}."""
    run_name = build_run_name("secbert", fold=0, git_sha="76a3252")
    assert run_name == "secbert-0-76a3252"

    pattern = re.compile(r"^[a-zA-Z0-9_\-]+-\d+-[a-zA-Z0-9]+$")
    assert pattern.match(run_name)

    # Dynamic default git sha resolution
    auto_run_name = build_run_name("minilm", fold=2)
    assert auto_run_name.startswith("minilm-2-")


def test_r06_vertex_lazy_initialization():
    """Asserts that aiplatform.init and start_run are called lazily in us-central1."""
    mock_aiplatform = MagicMock()

    tracker = VertexAIExperimentTracker(
        experiment_name="mitre_tactic_triage",
        location="us-central1",
        project_id="test-nlp-project",
        aiplatform_module=mock_aiplatform,
    )

    # Init should not be triggered before start_run
    mock_aiplatform.init.assert_not_called()
    mock_aiplatform.start_run.assert_not_called()

    # Call start_run
    tracker.start_run("secbert-0-a1b2c3d")
    mock_aiplatform.init.assert_called_once_with(
        project="test-nlp-project",
        location="us-central1",
        experiment="mitre-tactic-triage",
        credentials=None,
    )
    mock_aiplatform.start_run.assert_called_once_with(run="secbert-0-a1b2c3d")


def test_r06_logs_hf_sha_and_dataset_uris_as_params():
    """Asserts that HF Hub commit SHA and Garage S3 / Kaggle dataset URIs are logged as run parameters."""
    mock_aiplatform = MagicMock()

    tracker = VertexAIExperimentTracker(
        experiment_name="mitre_tactic_triage",
        aiplatform_module=mock_aiplatform,
    )
    tracker.start_run("minilm-fold1-abc1234")

    # Log artifact refs
    tracker.log_artifact_ref(
        "garage_s3",
        "s3://soc-telemetry/processed/tactics_v1.parquet",
    )
    tracker.log_artifact_ref(
        "kaggle_dataset",
        "kaggle://mainz24/soc-telemetry-parquet",
    )

    # Log model checkpoint with HF commit SHA
    tracker.log_model_checkpoint(
        model_name="minilm-soc",
        hf_repo_id="mainz24/minilm-soc-tactic",
        commit_sha="c9d8e7f6a5b4",
        s3_backup_uri="s3://soc-models/checkpoints/minilm-1/model.safetensors",
    )

    # Verify calls to mock_aiplatform.log_params
    all_logged_params = {}
    for call in mock_aiplatform.log_params.call_args_list:
        args, _ = call
        if args and isinstance(args[0], dict):
            all_logged_params.update(args[0])

    assert (
        all_logged_params.get("artifact_ref_garage_s3")
        == "s3://soc-telemetry/processed/tactics_v1.parquet"
    )
    assert (
        all_logged_params.get("artifact_ref_kaggle_dataset")
        == "kaggle://mainz24/soc-telemetry-parquet"
    )
    assert all_logged_params.get("hf_repo_id") == "mainz24/minilm-soc-tactic"
    assert all_logged_params.get("hf_commit_sha") == "c9d8e7f6a5b4"
    assert (
        all_logged_params.get("s3_backup_uri")
        == "s3://soc-models/checkpoints/minilm-1/model.safetensors"
    )


def test_r06_credential_resolution_from_env_var(monkeypatch):
    """Asserts that service account credentials can be resolved from GCP_SA_KEY_JSON."""
    sa_payload = {
        "type": "service_account",
        "project_id": "env-project-soc",
        "private_key_id": "testkeyid",
        "private_key": "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA0\n-----END RSA PRIVATE KEY-----\n",
        "client_email": "soc-sa@env-project-soc.iam.gserviceaccount.com",
    }
    monkeypatch.setenv("GCP_SA_KEY_JSON", json.dumps(sa_payload))

    mock_aiplatform = MagicMock()
    with patch(
        "google.oauth2.service_account.Credentials.from_service_account_info"
    ) as mock_from_sa:
        mock_creds = MagicMock()
        mock_from_sa.return_value = mock_creds

        tracker = VertexAIExperimentTracker(
            experiment_name="mitre_tactic_triage",
            aiplatform_module=mock_aiplatform,
        )
        tracker.start_run("test-cred-run")

        assert tracker.project_id == "env-project-soc"
        mock_aiplatform.init.assert_called_once_with(
            project="env-project-soc",
            location="us-central1",
            experiment="mitre-tactic-triage",
            credentials=mock_creds,
        )


def test_r06_factory_fallback_on_init_failure():
    """Asserts that get_tracker falls back to LocalJsonExperimentTracker if Vertex init fails."""
    with patch("soc_agent.utils.tracker.VertexAIExperimentTracker") as mock_vertex_cls:
        mock_vertex_cls.side_effect = RuntimeError("GCP ADC credentials missing")

        tracker = get_tracker(backend="vertex_ai", experiment_name="fallback_exp")
        assert tracker is not None
        assert tracker.__class__.__name__ == "LocalJsonExperimentTracker"


def test_r06_sanitize_vertex_experiment_id():
    """Asserts sanitize_vertex_experiment_id enforces Vertex AI resource ID regex."""
    vertex_id_re = re.compile(r"^[a-z0-9][a-z0-9-]{0,127}$")

    assert sanitize_vertex_experiment_id("mitre_tactic_triage") == "mitre-tactic-triage"
    assert sanitize_vertex_experiment_id("preflight_dry_run") == "preflight-dry-run"

    edge = sanitize_vertex_experiment_id("__My_Exp 1__")
    assert vertex_id_re.fullmatch(edge)
    assert edge.startswith("my-exp-1")
    assert "--" not in edge

    long_name = "My_Very_Long_Experiment_" + ("A1_" * 60)
    sanitized_long = sanitize_vertex_experiment_id(long_name)
    assert len(sanitized_long) <= 128
    assert vertex_id_re.fullmatch(sanitized_long)

    assert sanitize_vertex_experiment_id("") == "default"
    assert sanitize_vertex_experiment_id("___---!!!@@@") == "default"


def test_r06_kaggle_secrets_requests_gcp_sa_key_json_first(monkeypatch):
    """Asserts Kaggle Secrets fallback requests GCP_SA_KEY_JSON before legacy GCP_SA_KEY."""
    sa_payload = {
        "type": "service_account",
        "project_id": "kaggle-secret-project",
        "private_key_id": "key1",
        "private_key": "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA0\n-----END RSA PRIVATE KEY-----\n",
        "client_email": "soc-sa@kaggle-secret-project.iam.gserviceaccount.com",
    }
    monkeypatch.delenv("GCP_SA_KEY_JSON", raising=False)
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")

    mock_client = MagicMock()
    mock_client.get_secret.return_value = json.dumps(sa_payload)
    fake_module = types.ModuleType("kaggle_secrets")
    fake_module.UserSecretsClient = MagicMock(return_value=mock_client)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle_secrets", fake_module)

    mock_aiplatform = MagicMock()
    with patch(
        "google.oauth2.service_account.Credentials.from_service_account_info"
    ) as mock_from_sa:
        mock_creds = MagicMock()
        mock_from_sa.return_value = mock_creds

        tracker = VertexAIExperimentTracker(
            experiment_name="mitre_tactic_triage",
            aiplatform_module=mock_aiplatform,
        )
        tracker.start_run("kaggle-secret-run")

        mock_client.get_secret.assert_called_once_with("GCP_SA_KEY_JSON")
        assert tracker.project_id == "kaggle-secret-project"
        mock_aiplatform.init.assert_called_once_with(
            project="kaggle-secret-project",
            location="us-central1",
            experiment="mitre-tactic-triage",
            credentials=mock_creds,
        )


def test_r06_generated_kernel_script_has_vertex_fallback_to_local(tmp_path: Path):
    """Asserts generated kernel script wraps Vertex tracker startup and falls back to LocalJsonExperimentTracker."""
    builder = KernelBuilder(username="mainz24", output_dir=tmp_path / "kaggle")
    script = builder.build_script(model_name="secbert", fold=0)

    # Generated script must be valid Python syntax
    ast.parse(script)

    vertex_idx = script.index("tracker = VertexAIExperimentTracker(")
    fallback_window = script[vertex_idx : vertex_idx + 900]
    assert "except Exception" in fallback_window
    assert "logger.warning(" in fallback_window
    assert "LocalJsonExperimentTracker(" in fallback_window
    assert "tracker.start_run(" in fallback_window
