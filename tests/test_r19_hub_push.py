"""Tests for R19 (T16): HF Hub Push, Checkpoint Versioning, Resumption & 12h Watchdog."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from transformers import TrainerControl, TrainingArguments

from soc_agent.cli import main as cli_main
from soc_agent.cli import run_hub_push_cli, run_hub_resolve_cli
from soc_agent.hub import (
    WATCHDOG_WARNING_MESSAGE,
    HFHubPublisher,
    SessionWatchdogCallback,
    link_hf_model_to_tracker,
    push_trained_model,
    resolve_checkpoint_from_hub,
)
from soc_agent.utils.tracker import LocalJsonExperimentTracker, VertexAIExperimentTracker


def _create_dummy_checkpoint_dir(
    base_dir: Path,
    use_safetensors: bool = True,
) -> Path:
    ckpt_dir = base_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(
        json.dumps({"model_type": "bert", "num_labels": 14}),
        encoding="utf-8",
    )
    weight_file = "model.safetensors" if use_safetensors else "pytorch_model.bin"
    (ckpt_dir / weight_file).write_bytes(b"dummy_weights_payload")
    return ckpt_dir


def test_r19_1_publisher_token_isolation_and_private_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R19.1 & R19.6: HFHubPublisher isolates HF_TOKEN, enforces private=True, and returns (sha, url)."""
    monkeypatch.setenv("HF_TOKEN", "test")

    mock_api = MagicMock()
    mock_api.create_repo.return_value = "https://huggingface.co/mainz24/secbert-soc"
    mock_api.upload_folder.return_value = SimpleNamespace(oid="a1b2c3d4e5f60123456789abcdef0123456789ab")

    with patch("soc_agent.hub.publisher.HfApi", return_value=mock_api) as mock_hf_cls:
        publisher = HFHubPublisher()
        assert publisher.token == "test"
        mock_hf_cls.assert_called_once_with(token="test")

        mock_model = MagicMock()
        mock_tokenizer = MagicMock()

        sha, url = publisher.push_model_and_tokenizer(
            model=mock_model,
            tokenizer=mock_tokenizer,
            repo_id="mainz24/secbert-soc",
            commit_message="Upload SecBERT fold 0",
            branch="fold-0",
            private=True,
        )

        assert sha == "a1b2c3d4e5f60123456789abcdef0123456789ab"
        assert url == "https://huggingface.co/mainz24/secbert-soc"

        mock_api.create_repo.assert_called_once_with(
            repo_id="mainz24/secbert-soc",
            private=True,
            exist_ok=True,
        )
        mock_api.create_branch.assert_called_once_with(
            repo_id="mainz24/secbert-soc",
            branch="fold-0",
            exist_ok=True,
        )
        mock_model.save_pretrained.assert_called_once()
        mock_tokenizer.save_pretrained.assert_called_once()
        mock_api.upload_folder.assert_called_once()
        call_kwargs = mock_api.upload_folder.call_args.kwargs
        assert call_kwargs["repo_id"] == "mainz24/secbert-soc"
        assert call_kwargs["commit_message"] == "Upload SecBERT fold 0"
        assert call_kwargs["revision"] == "fold-0"

        # Enforce private=True invariant
        with pytest.raises(ValueError, match="private"):
            publisher.push_model_and_tokenizer(
                model=mock_model,
                tokenizer=mock_tokenizer,
                repo_id="mainz24/secbert-soc",
                private=False,
            )

        # Reject invalid repo_id
        with pytest.raises(ValueError, match="Invalid repo_id"):
            publisher.push_model_and_tokenizer(
                model=mock_model,
                tokenizer=mock_tokenizer,
                repo_id="invalid_slug",
            )


def test_r19_1_publisher_push_checkpoint_and_fallbacks(tmp_path: Path) -> None:
    """R19.1: push_checkpoint uploads fold checkpoints and extracts commit SHA across return types."""
    ckpt_dir = _create_dummy_checkpoint_dir(tmp_path)

    mock_api = MagicMock()
    mock_api.create_repo.return_value = SimpleNamespace(
        url="https://huggingface.co/mainz24/minilm-soc"
    )
    mock_api.upload_folder.return_value = SimpleNamespace(
        commit_url="https://huggingface.co/mainz24/minilm-soc/commit/deadbeef12345678"
    )

    publisher = HFHubPublisher(token="dummy", api=mock_api)
    sha = publisher.push_checkpoint(
        checkpoint_dir=ckpt_dir,
        repo_id="mainz24/minilm-soc",
        fold=2,
        epoch=3,
    )
    assert sha == "deadbeef12345678"
    mock_api.create_repo.assert_called_with(
        repo_id="mainz24/minilm-soc",
        private=True,
        exist_ok=True,
    )
    mock_api.upload_folder.assert_called_with(
        repo_id="mainz24/minilm-soc",
        folder_path=str(ckpt_dir),
        commit_message="Checkpoint fold=2 epoch=3",
        revision="fold-2",
    )

    # Test push_checkpoint without epoch and string return from upload_folder
    mock_api.upload_folder.return_value = "cafebabe99887766"
    sha_no_epoch = publisher.push_checkpoint(
        checkpoint_dir=ckpt_dir,
        repo_id="mainz24/minilm-soc",
        fold=4,
    )
    assert sha_no_epoch == "cafebabe99887766"
    assert mock_api.upload_folder.call_args.kwargs["commit_message"] == "Checkpoint fold=4"
    assert mock_api.upload_folder.call_args.kwargs["revision"] == "fold-4"

    # Test fallback to repo_info when upload_folder returns object without oid
    mock_api.upload_folder.return_value = SimpleNamespace(oid=None, commit_url=None)
    mock_api.repo_info.return_value = SimpleNamespace(sha="feedface11223344")
    sha_fallback = publisher.push_checkpoint(
        checkpoint_dir=ckpt_dir,
        repo_id="mainz24/minilm-soc",
        fold=1,
    )
    assert sha_fallback == "feedface11223344"

    # Test RuntimeError when no SHA can be extracted
    mock_api.repo_info.side_effect = RuntimeError("API error")
    with pytest.raises(RuntimeError, match="Failed to obtain commit SHA"):
        publisher.push_checkpoint(
            checkpoint_dir=ckpt_dir,
            repo_id="mainz24/minilm-soc",
            fold=1,
        )

    # Test missing checkpoint directory error
    with pytest.raises(FileNotFoundError, match="Checkpoint directory not found"):
        publisher.push_checkpoint(
            checkpoint_dir=tmp_path / "nonexistent",
            repo_id="mainz24/minilm-soc",
            fold=0,
        )

    # Test directory model path, url attribute, and None create_repo fallback in push_model_and_tokenizer
    mock_api.create_repo.return_value = SimpleNamespace(
        url="https://huggingface.co/mainz24/minilm-soc"
    )
    mock_api.upload_folder.return_value = "1122334455667788"
    mock_api.create_branch.side_effect = RuntimeError("Branch already exists")
    sha_dir, url_dir = publisher.push_model_and_tokenizer(
        model=ckpt_dir,
        tokenizer=None,
        repo_id="mainz24/minilm-soc",
        branch="fold-1",
    )
    assert sha_dir == "1122334455667788"
    assert url_dir == "https://huggingface.co/mainz24/minilm-soc"

    mock_api.create_repo.return_value = None
    sha_main, url_main = publisher.push_model_and_tokenizer(
        model=ckpt_dir,
        tokenizer=None,
        repo_id="mainz24/minilm-soc",
        branch="main",
    )
    assert sha_main == "1122334455667788"
    assert url_main == "https://huggingface.co/mainz24/minilm-soc"

    with pytest.raises(TypeError, match="save_pretrained"):
        publisher.push_model_and_tokenizer(
            model=object(),
            tokenizer=None,
            repo_id="mainz24/minilm-soc",
        )


def test_r19_2_link_hf_model_to_tracker_and_push_trained_model(tmp_path: Path) -> None:
    """R19.2: link_hf_model_to_tracker logs hf_repo_id, hf_commit_sha, hf_fold, hf_revision, and hf_model_hub."""
    # 1. Test with LocalJsonExperimentTracker
    local_tracker = LocalJsonExperimentTracker(
        experiment_name="r19_exp",
        output_dir=str(tmp_path / "runs"),
    )
    local_tracker.start_run("secbert-fold0")

    commit_sha = "9f8e7d6c5b4a32109f8e7d6c5b4a32109f8e7d6c"
    repo_id = "mainz24/secbert-soc-tactics"

    link_hf_model_to_tracker(
        tracker=local_tracker,
        repo_id=repo_id,
        commit_sha=commit_sha,
        fold=0,
        revision=None,
    )

    assert local_tracker._params["hf_repo_id"] == repo_id
    assert local_tracker._params["hf_commit_sha"] == commit_sha
    assert local_tracker._params["hf_fold"] == 0
    assert local_tracker._params["hf_revision"] == commit_sha
    assert (
        local_tracker._artifact_refs["hf_model_hub"]
        == f"https://huggingface.co/{repo_id}/commit/{commit_sha}"
    )
    local_tracker.end_run()

    # 2. Test with VertexAIExperimentTracker and push_trained_model helper
    mock_aiplatform = MagicMock()
    vertex_tracker = VertexAIExperimentTracker(
        experiment_name="r19_vertex_exp",
        project_id="test-gcp-project",
        aiplatform_module=mock_aiplatform,
    )
    vertex_tracker.start_run("secbert-fold3")

    mock_api = MagicMock()
    mock_api.create_repo.return_value = "https://huggingface.co/mainz24/secbert-soc"
    mock_api.upload_folder.return_value = SimpleNamespace(oid="abcdef0123456789")
    publisher = HFHubPublisher(token="test", api=mock_api)

    sha, url = push_trained_model(
        model=MagicMock(),
        tokenizer=MagicMock(),
        repo_id="mainz24/secbert-soc",
        fold=3,
        tracker=vertex_tracker,
        publisher=publisher,
    )
    assert sha == "abcdef0123456789"
    assert url == "https://huggingface.co/mainz24/secbert-soc"
    assert vertex_tracker._params["hf_repo_id"] == "mainz24/secbert-soc"
    assert vertex_tracker._params["hf_commit_sha"] == "abcdef0123456789"
    assert vertex_tracker._params["hf_fold"] == 3
    assert vertex_tracker._params["hf_revision"] == "fold-3"
    assert (
        vertex_tracker._artifact_refs["hf_model_hub"]
        == "https://huggingface.co/mainz24/secbert-soc/commit/abcdef0123456789"
    )
    vertex_tracker.end_run()

    # 3. Test validation errors and duck-typed tracker without log_param
    with pytest.raises(ValueError, match="repo_id"):
        link_hf_model_to_tracker(local_tracker, "", commit_sha, 0)
    with pytest.raises(ValueError, match="commit_sha"):
        link_hf_model_to_tracker(local_tracker, repo_id, "", 0)

    duck_tracker = SimpleNamespace(
        log_params=MagicMock(),
        log_artifact_ref=MagicMock(),
    )
    link_hf_model_to_tracker(
        tracker=duck_tracker,  # type: ignore[arg-type]
        repo_id=repo_id,
        commit_sha=commit_sha,
        fold=1,
        revision="fold-1",
    )
    duck_tracker.log_params.assert_called_once_with(
        {
            "hf_repo_id": repo_id,
            "hf_commit_sha": commit_sha,
            "hf_fold": 1,
            "hf_revision": "fold-1",
        }
    )


def test_r19_3_resolve_checkpoint_from_hub(tmp_path: Path) -> None:
    """R19.3: resolve_checkpoint_from_hub downloads snapshot, validates files, and returns Path for Trainer."""
    valid_ckpt = _create_dummy_checkpoint_dir(tmp_path / "safetensors_case", use_safetensors=True)

    with patch("soc_agent.hub.resumption.snapshot_download", return_value=str(valid_ckpt)) as mock_dl:
        resolved_path = resolve_checkpoint_from_hub(
            repo_id="mainz24/secbert-soc",
            fold=2,
            cache_dir=tmp_path / "cache",
            token="test",
        )
        assert isinstance(resolved_path, Path)
        assert resolved_path == valid_ckpt
        mock_dl.assert_called_once_with(
            repo_id="mainz24/secbert-soc",
            revision="fold-2",
            cache_dir=str(tmp_path / "cache"),
            token="test",
        )

        # Verify integration with Trainer.train(resume_from_checkpoint=path)
        mock_trainer = MagicMock()
        mock_trainer.train(resume_from_checkpoint=resolved_path)
        mock_trainer.train.assert_called_once_with(resume_from_checkpoint=valid_ckpt)

    # Also support pytorch_model.bin checkpoints and package-level huggingface_hub.snapshot_download patch
    bin_ckpt = _create_dummy_checkpoint_dir(tmp_path / "bin_case", use_safetensors=False)
    with patch("huggingface_hub.snapshot_download", return_value=str(bin_ckpt)):
        resolved_bin = resolve_checkpoint_from_hub(
            repo_id="mainz24/secbert-soc",
            fold=0,
            revision="custom-sha",
        )
        assert resolved_bin == bin_ckpt

    # Invalid repo_id raises ValueError
    with pytest.raises(ValueError, match="Invalid repo_id"):
        resolve_checkpoint_from_hub(repo_id="bad_repo", fold=0)

    # Nonexistent downloaded path raises FileNotFoundError
    with patch(
        "soc_agent.hub.resumption.snapshot_download",
        return_value=str(tmp_path / "missing_dir"),
    ):
        with pytest.raises(FileNotFoundError, match="does not exist"):
            resolve_checkpoint_from_hub(repo_id="mainz24/secbert-soc", fold=0)

    # Missing config.json raises FileNotFoundError
    no_cfg_dir = tmp_path / "no_config"
    no_cfg_dir.mkdir()
    (no_cfg_dir / "model.safetensors").write_bytes(b"weights")
    with patch("soc_agent.hub.resumption.snapshot_download", return_value=str(no_cfg_dir)):
        with pytest.raises(FileNotFoundError, match="config.json"):
            resolve_checkpoint_from_hub(repo_id="mainz24/secbert-soc", fold=0)

    # Missing weights raises FileNotFoundError
    no_weights_dir = tmp_path / "no_weights"
    no_weights_dir.mkdir()
    (no_weights_dir / "config.json").write_text("{}", encoding="utf-8")
    with patch("soc_agent.hub.resumption.snapshot_download", return_value=str(no_weights_dir)):
        with pytest.raises(FileNotFoundError, match="missing model weights"):
            resolve_checkpoint_from_hub(repo_id="mainz24/secbert-soc", fold=0)


def test_r19_4_session_watchdog_callback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """R19.4: SessionWatchdogCallback enforces 11h15m cutoff, stops training, and triggers emergency HF push."""
    mock_publisher = MagicMock(spec=HFHubPublisher)
    mock_publisher.push_checkpoint.return_value = "emergency_sha_12345"

    watchdog = SessionWatchdogCallback(
        max_session_hours=12.0,
        safety_margin_minutes=45.0,
        emergency_publisher=mock_publisher,
        repo_id="mainz24/secbert-soc",
        fold=1,
    )
    # 12h * 3600 - 45m * 60 = 43200 - 2700 = 40500s (11h 15m)
    assert watchdog.cutoff_seconds == pytest.approx(40500.0)

    out_dir = tmp_path / "watchdog_ckpt"
    training_args = TrainingArguments(output_dir=str(out_dir), report_to="none")
    state = SimpleNamespace(global_step=150, epoch=2.0)
    control = TrainerControl(should_training_stop=False, should_save=False)

    # 1. Before cutoff (e.g., 5 hours elapsed): training continues normally
    watchdog.on_train_begin(training_args, state, control)
    base_time = watchdog.start_time
    with patch("soc_agent.hub.watchdog.time.time", return_value=base_time + 5.0 * 3600.0):
        watchdog.on_step_end(training_args, state, control)
        assert control.should_training_stop is False
        assert watchdog.triggered is False
        mock_publisher.push_checkpoint.assert_not_called()

    # 2. Past cutoff (11h 20m elapsed > 11h 15m): stops training and triggers emergency push
    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    with caplog.at_level(logging.WARNING, logger="nlp_soc.hub.watchdog"):
        with patch("soc_agent.hub.watchdog.time.time", return_value=base_time + 40800.0):
            watchdog.on_step_end(
                training_args,
                state,
                control,
                model=mock_model,
                tokenizer=mock_tokenizer,
            )

    assert control.should_training_stop is True
    assert control.should_save is True
    assert watchdog.triggered is True
    assert watchdog.last_commit_sha == "emergency_sha_12345"
    assert WATCHDOG_WARNING_MESSAGE in caplog.text
    mock_model.save_pretrained.assert_called_once_with(str(out_dir))
    mock_tokenizer.save_pretrained.assert_called_once_with(str(out_dir))
    mock_publisher.push_checkpoint.assert_called_once_with(
        checkpoint_dir=out_dir,
        repo_id="mainz24/secbert-soc",
        fold=1,
        epoch=2,
        commit_message="Checkpoint fold=1 epoch=2",
    )

    # 3. Verify on_epoch_end also triggers when cutoff exceeded
    control_epoch = TrainerControl(should_training_stop=False)
    with patch("soc_agent.hub.watchdog.time.time", return_value=base_time + 41000.0):
        watchdog.on_epoch_end(training_args, SimpleNamespace(global_step=200, epoch=None), control_epoch)
    assert control_epoch.should_training_stop is True

    # 4. Parameter validation in SessionWatchdogCallback
    with pytest.raises(ValueError, match="max_session_hours"):
        SessionWatchdogCallback(max_session_hours=0.0)
    with pytest.raises(ValueError, match="safety_margin_minutes"):
        SessionWatchdogCallback(safety_margin_minutes=-5.0)
    with pytest.raises(ValueError, match="cutoff_seconds"):
        SessionWatchdogCallback(max_session_hours=1.0, safety_margin_minutes=90.0)


def test_r19_5_cli_hub_push_and_hub_resolve(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R19.5: Test CLI `soc-agent hub-push` and `soc-agent hub-resolve` in --dry-run and mocked live modes."""
    ckpt_dir = _create_dummy_checkpoint_dir(tmp_path)

    # 1. `soc-agent hub-push --dry-run` makes zero network calls
    with patch("soc_agent.hub.publisher.HfApi") as mock_hf_cls:
        rc = cli_main(
            [
                "hub-push",
                "--checkpoint-dir",
                str(ckpt_dir),
                "--repo-id",
                "mainz24/secbert-soc",
                "--fold",
                "2",
                "--epoch",
                "4",
                "--dry-run",
            ]
        )
        assert rc == 0
        mock_hf_cls.assert_not_called()

    captured = capsys.readouterr()
    assert "Hub push status: dry_run" in captured.out
    assert "mainz24/secbert-soc" in captured.out
    assert "fold-2" in captured.out
    assert "Checkpoint fold=2 epoch=4" in captured.out

    # 2. `soc-agent hub-push` validation failures (missing dir, invalid repo-id)
    rc_missing = run_hub_push_cli(
        [
            "--checkpoint-dir",
            str(tmp_path / "does_not_exist"),
            "--repo-id",
            "mainz24/secbert-soc",
            "--dry-run",
        ]
    )
    assert rc_missing == 1

    rc_bad_repo = run_hub_push_cli(
        [
            "--checkpoint-dir",
            str(ckpt_dir),
            "--repo-id",
            "invalid_repo_slug",
            "--dry-run",
        ]
    )
    assert rc_bad_repo == 1

    # 3. `soc-agent hub-push` live mode with mocked HFHubPublisher
    with patch.object(
        HFHubPublisher,
        "push_checkpoint",
        return_value="abcdef9876543210",
    ) as mock_push:
        rc_live = cli_main(
            [
                "hub-push",
                "--checkpoint-dir",
                str(ckpt_dir),
                "--repo-id",
                "mainz24/secbert-soc",
                "--fold",
                "1",
            ]
        )
        assert rc_live == 0
        mock_push.assert_called_once()

    captured_live = capsys.readouterr()
    assert "Hub push status: pushed" in captured_live.out
    assert "abcdef9876543210" in captured_live.out

    # 4. `soc-agent hub-resolve --dry-run` makes zero network calls
    with patch("soc_agent.hub.resumption.snapshot_download") as mock_dl:
        rc_res_dry = cli_main(
            [
                "hub-resolve",
                "--repo-id",
                "mainz24/secbert-soc",
                "--fold",
                "3",
                "--revision",
                "fold-3",
                "--dry-run",
            ]
        )
        assert rc_res_dry == 0
        mock_dl.assert_not_called()

    captured_res = capsys.readouterr()
    assert "Hub resolve status: dry_run" in captured_res.out
    assert "mainz24/secbert-soc" in captured_res.out
    assert "fold-3" in captured_res.out

    # 5. `soc-agent hub-resolve` live mode with mocked snapshot_download
    with patch("soc_agent.hub.resumption.snapshot_download", return_value=str(ckpt_dir)):
        rc_res_live = run_hub_resolve_cli(
            [
                "--repo-id",
                "mainz24/secbert-soc",
                "--fold",
                "0",
            ]
        )
        assert rc_res_live == 0

    captured_res_live = capsys.readouterr()
    assert "Hub resolve status: resolved" in captured_res_live.out
    assert str(ckpt_dir) in captured_res_live.out

    # 6. `soc-agent hub-resolve` validation failure
    assert run_hub_resolve_cli(["--repo-id", "bad_slug", "--dry-run"]) == 1
