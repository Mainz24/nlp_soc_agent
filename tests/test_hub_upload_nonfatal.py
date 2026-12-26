"""Tests for non-fatal per-fold Hugging Face Hub upload handling in Kaggle runner scripts."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from soc_agent.dispatch import KernelBuilder
from soc_agent.hub import publisher as publisher_mod
from soc_agent.hub import push_trained_model_safe


def test_push_trained_model_safe_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Helper returns (commit_sha, None) when push_trained_model succeeds."""
    expected_sha = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"
    mock_push = MagicMock(
        return_value=(expected_sha, "https://huggingface.co/mainz24/secbert-soc-tactic")
    )
    monkeypatch.setattr(publisher_mod, "push_trained_model", mock_push)

    commit_sha, err = push_trained_model_safe(
        model=MagicMock(),
        tokenizer=MagicMock(),
        repo_id="mainz24/secbert-soc-tactic",
        fold=0,
        branch="fold-0",
        private=True,
    )

    assert commit_sha == expected_sha
    assert err is None
    mock_push.assert_called_once()


def test_push_trained_model_safe_failure_logs_warning_and_returns_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Helper catches exceptions, logs a warning with fold/repo@rev/error, and returns (None, msg)."""
    monkeypatch.setenv("HF_TOKEN", "hf_dummy_token_for_test")
    mock_push = MagicMock(
        side_effect=RuntimeError(
            '403 Forbidden: You don\'t have the rights to create a model under the namespace "mainz24"'
        )
    )
    monkeypatch.setattr(publisher_mod, "push_trained_model", mock_push)

    with caplog.at_level(logging.WARNING, logger="nlp_soc.hub.publisher"):
        commit_sha, err = push_trained_model_safe(
            model=MagicMock(),
            tokenizer=MagicMock(),
            repo_id="mainz24/secbert-soc-tactic",
            fold=0,
            branch="fold-0",
            private=True,
        )

    assert commit_sha is None
    assert err is not None
    assert "RuntimeError" in err
    assert "403 Forbidden" in err

    warning_records = [rec for rec in caplog.records if rec.levelno == logging.WARNING]
    assert len(warning_records) == 1
    warning_text = warning_records[0].getMessage()
    assert "fold=0" in warning_text
    assert "mainz24/secbert-soc-tactic@fold-0" in warning_text
    assert "RuntimeError" in warning_text
    assert "403 Forbidden" in warning_text


@pytest.mark.parametrize(
    ("model_name", "fold"),
    [
        ("secbert", "all"),
        ("secbert", 0),
        ("minilm", "all"),
    ],
)
def test_generated_kernel_script_uses_safe_hub_upload_without_reraise(
    tmp_path: Path,
    model_name: str,
    fold: int | str,
) -> None:
    """Generated kernel script uses push_trained_model_safe and never re-raises on Hub upload/link errors."""
    builder = KernelBuilder(username="mainz24", output_dir=tmp_path / "kaggle")
    script = builder.build_script(model_name=model_name, fold=fold)

    assert "push_trained_model_safe(" in script
    assert "Skipping HF Hub tracker link for fold=%d (%s@%s)" in script
    assert "Failed to link HF Hub model to tracker for fold=%d (%s@%s)" in script
    assert 'if os.environ.get("HF_TOKEN", "").strip():' not in script

    tree = ast.parse(script)
    run_training_fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "run_training"
    )

    hub_try_nodes: list[ast.Try] = []
    for node in ast.walk(run_training_fn):
        if isinstance(node, ast.Try):
            segment = ast.get_source_segment(script, node) or ""
            if "link_hf_model_to_tracker" in segment or "push_trained_model" in segment:
                hub_try_nodes.append(node)

    assert hub_try_nodes, "Expected a try/except guarding link_hf_model_to_tracker in run_training"
    for try_node in hub_try_nodes:
        for handler in try_node.handlers:
            raises = [n for n in ast.walk(handler) if isinstance(n, ast.Raise)]
            assert not raises, f"Hub upload/link except handler must not re-raise: {ast.dump(handler)}"
