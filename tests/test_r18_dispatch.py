"""Tests for R18 & R08 (T15): Kaggle GPU Dispatch, Pre-Flight Gatekeeper & 22h Budget Ledger."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from soc_agent.cli import main as cli_main
from soc_agent.cli import run_dispatch_cli
from soc_agent.dispatch import (
    DEFAULT_DATASET_SOURCES,
    MAX_GPU_BUDGET_HOURS,
    PLANNED_QUOTAS,
    BudgetExceededError,
    DatasetStagingError,
    DispatchError,
    GPUBudgetLedger,
    KaggleDispatcher,
    KernelBuilder,
    PreflightGateError,
    dispatch_job,
)
from soc_agent.preflight import generate_preflight_stamp


def test_budget_ledger_initialization_and_cap(tmp_path: Path) -> None:
    """R18.1: Verify gpu_budget.json creation, 22.0h cap, planned quotas, and rejection on overflow."""
    ledger_file = tmp_path / "gpu_budget.json"
    assert not ledger_file.exists()

    ledger = GPUBudgetLedger(ledger_path=ledger_file)
    assert ledger_file.is_file()

    summary = ledger.get_summary()
    assert summary["total_budget_hours"] == pytest.approx(22.0)
    assert MAX_GPU_BUDGET_HOURS == pytest.approx(22.0)
    assert summary["used_hours"] == pytest.approx(0.0)
    assert summary["remaining_hours"] == pytest.approx(22.0)
    assert summary["planned_quotas"] == {
        "T15_smoke": 0.5,
        "T17_minilm": 3.0,
        "T18_secbert": 6.0,
        "T19_hierarchical_secbert": 9.0,
        "reserve": 3.5,
    }
    assert sum(PLANNED_QUOTAS.values()) == pytest.approx(22.0)

    # Valid request within 22h cap
    ok_smoke, reason_smoke = ledger.can_dispatch("T15_smoke", 0.5)
    assert ok_smoke is True
    assert reason_smoke == "OK"

    # Exactly 22.0h is allowed
    ok_exact, reason_exact = ledger.can_dispatch("T19_hierarchical_secbert", 22.0)
    assert ok_exact is True
    assert reason_exact == "OK"

    # Request > 22.0h is rejected
    ok_over, reason_over = ledger.can_dispatch("T19_hierarchical_secbert", 22.5)
    assert ok_over is False
    assert "exceeded" in reason_over.lower()
    assert "22" in reason_over

    # Negative hours rejected in can_dispatch and record_usage
    ok_neg, _ = ledger.can_dispatch("T15_smoke", -1.0)
    assert ok_neg is False
    with pytest.raises(ValueError, match="non-negative"):
        ledger.record_usage("T15_smoke", "mainz24/soc-agent-smoke", -0.5)

    # Planned quota lookup helper
    assert ledger.get_planned_quota("minilm") == pytest.approx(3.0)
    assert ledger.get_planned_quota("T18_secbert") == pytest.approx(6.0)

    # Corrupted non-dict JSON raises ValueError
    corrupted_file = tmp_path / "corrupted_budget.json"
    corrupted_file.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid GPU budget ledger format"):
        GPUBudgetLedger(ledger_path=corrupted_file)


def test_budget_ledger_recording(tmp_path: Path) -> None:
    """R18.1: Verify recording GPU usage updates used_hours, remaining_hours, and persists across reloads."""
    ledger_file = tmp_path / "gpu_budget.json"
    ledger = GPUBudgetLedger(ledger_path=ledger_file)

    entry1 = ledger.record_usage("T15_smoke", "mainz24/soc-agent-smoke", 0.5, status="success")
    assert entry1["task_name"] == "T15_smoke"
    assert entry1["actual_hours"] == pytest.approx(0.5)
    assert entry1["hours_spent"] == pytest.approx(0.5)
    assert ledger.used_hours == pytest.approx(0.5)
    assert ledger.remaining_hours == pytest.approx(21.5)

    entry2 = ledger.record_run("minilm", "mainz24/soc-agent-minilm", 3.0, status="success")
    assert entry2["task_name"] == "T17_minilm"
    assert ledger.used_hours == pytest.approx(3.5)
    assert ledger.remaining_hours == pytest.approx(18.5)

    # Reload from disk and verify persistence
    reloaded = GPUBudgetLedger(ledger_path=ledger_file)
    assert reloaded.used_hours == pytest.approx(3.5)
    assert reloaded.remaining_hours == pytest.approx(18.5)
    assert len(reloaded.entries) == 2

    # Requesting 19.0h when only 18.5h remain must be rejected
    can_run, msg = reloaded.can_dispatch("T19_hierarchical_secbert", 19.0)
    assert can_run is False
    assert "18.50h remaining" in msg


def test_preflight_gate_enforcement(tmp_path: Path) -> None:
    """R18.2: Dispatcher blocks execution when .preflight_passed is missing, expired, or SHA-mismatched."""
    stamp_file = tmp_path / ".preflight_passed"
    ledger_file = tmp_path / "gpu_budget.json"
    out_dir = tmp_path / "kaggle_out"

    dispatcher = KaggleDispatcher(
        stamp_path=stamp_file,
        ledger_path=ledger_file,
        output_dir=out_dir,
    )

    # 1. Missing stamp -> PreflightGateError
    with pytest.raises(PreflightGateError, match="make preflight"):
        dispatcher.dispatch(model="smoke", dry_run=True)

    # 2. Expired stamp (> 24h) -> PreflightGateError
    expired_ts = (datetime.now(timezone.utc) - timedelta(hours=26)).isoformat()
    generate_preflight_stamp(output_path=stamp_file, timestamp_utc=expired_ts)
    with pytest.raises(PreflightGateError, match="expired"):
        dispatcher.dispatch(model="smoke", dry_run=True)

    # 3. Mismatched commit SHA -> PreflightGateError
    generate_preflight_stamp(
        output_path=stamp_file,
        commit_sha="deadbeef" * 5,
    )
    with pytest.raises(PreflightGateError, match="SHA mismatch"):
        dispatcher.dispatch(model="smoke", dry_run=True)

    # 4. Non-git repo_root fallback in _resolve_git_head_sha
    non_git_dispatcher = KaggleDispatcher(
        stamp_path=stamp_file,
        ledger_path=ledger_file,
        output_dir=out_dir,
        repo_root=tmp_path,
    )
    with pytest.raises(PreflightGateError):
        non_git_dispatcher.dispatch(model="smoke", dry_run=True)

    # 5. Valid fresh stamp matching HEAD -> succeeds in dry-run
    generate_preflight_stamp(output_path=stamp_file, runtime_seconds=4.2)
    result = dispatcher.dispatch(model="smoke", dry_run=True)
    assert result.status == "dry_run"
    assert result.kernel_id == "mainz24/soc-agent-smoke"
    assert result["kernel_id"] == "mainz24/soc-agent-smoke"
    assert result.get("status") == "dry_run"
    assert "kernel_id" in result.keys()
    assert result.metadata_path.is_file()
    assert result.script_path.is_file()


def test_kernel_metadata_builder(tmp_path: Path) -> None:
    """R18.3 & R18.5: KernelBuilder enforces ADR-003 invariants and UserSecretsClient secret isolation."""
    builder = KernelBuilder(username="mainz24", output_dir=tmp_path / "kernel_pkg")
    assets = builder.build(model_or_task="soc-agent-secbert")

    meta_path = assets["metadata_path"]
    script_path = assets["script_path"]
    assert meta_path.is_file()
    assert script_path.is_file()

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata["id"] == "mainz24/soc-agent-secbert"
    assert metadata["code_file"] == "main.py"
    assert metadata["language"] == "python"
    assert metadata["kernel_type"] == "script"
    assert metadata["is_private"] is True
    assert metadata["enable_gpu"] is True
    assert metadata["enable_internet"] is True
    assert metadata["dataset_sources"] == DEFAULT_DATASET_SOURCES
    assert "mainz24/soc-dsl-parquet" in metadata["dataset_sources"]

    # Verify ADR-003 invariant validation rejects invalid flags and fields
    with pytest.raises(ValueError, match="missing required fields"):
        builder.validate_metadata({})
    with pytest.raises(ValueError, match="enable_gpu MUST be True"):
        builder.build_metadata(task_slug="smoke", enable_gpu=False)
    with pytest.raises(ValueError, match="enable_internet MUST be True"):
        builder.build_metadata(task_slug="smoke", enable_internet=False)
    with pytest.raises(ValueError, match="is_private MUST be True"):
        builder.build_metadata(task_slug="smoke", is_private=False)

    valid_base = builder.build_metadata(task_slug="smoke")
    with pytest.raises(ValueError, match="code_file MUST be 'main.py'"):
        builder.validate_metadata({**valid_base, "code_file": "other.py"})
    with pytest.raises(ValueError, match="language MUST be 'python'"):
        builder.validate_metadata({**valid_base, "language": "r"})
    with pytest.raises(ValueError, match="kernel_type MUST be 'script'"):
        builder.validate_metadata({**valid_base, "kernel_type": "notebook"})
    with pytest.raises(ValueError, match="dataset_sources MUST be a non-empty list"):
        builder.validate_metadata({**valid_base, "dataset_sources": []})

    # Verify secret detector blocks live token patterns
    fake_tok = "hf_" + ("a" * 32)
    with pytest.raises(ValueError, match="R18.5 violation"):
        builder._assert_no_secrets(fake_tok)

    # Verify generated main.py uses UserSecretsClient, WeightedTrainer, VertexMetricsCallback, and /kaggle/input
    script_code = script_path.read_text(encoding="utf-8")
    assert '_EMBEDDED_PKG_B64 = b"' in script_code
    assert '_pkg_dest = Path("/kaggle/working/_embedded_soc_agent")' in script_code
    assert (
        "with zipfile.ZipFile(io.BytesIO(base64.b64decode(_EMBEDDED_PKG_B64))) as _zf:"
        in script_code
    )
    assert script_code.index("_EMBEDDED_PKG_B64") < script_code.index(
        "from soc_agent.data.kaggle_source"
    )
    assert "UserSecretsClient" in script_code
    assert "/kaggle/input" in script_code
    assert "WeightedTrainer" in script_code
    assert "VertexMetricsCallback" in script_code
    assert "jackaduma/SecBERT" in script_code


def test_cli_dispatch_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """R18.4: Full end-to-end CLI test of `soc-agent dispatch --model smoke --dry-run`."""
    stamp_file = tmp_path / ".preflight_passed"
    ledger_file = tmp_path / "gpu_budget.json"
    out_dir = tmp_path / "kaggle_cli_out"

    # Without stamp, CLI returns non-zero exit code
    rc_fail = cli_main(
        [
            "dispatch",
            "--model",
            "smoke",
            "--dry-run",
            "--stamp-path",
            str(stamp_file),
            "--budget-path",
            str(ledger_file),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc_fail == 1

    # Generate valid preflight stamp and re-run CLI
    generate_preflight_stamp(output_path=stamp_file, runtime_seconds=3.1)
    rc_ok = cli_main(
        [
            "dispatch",
            "--model",
            "smoke",
            "--compute",
            "kaggle",
            "--dry-run",
            "--stamp-path",
            str(stamp_file),
            "--budget-path",
            str(ledger_file),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc_ok == 0

    captured = capsys.readouterr()
    assert "Dispatch status: dry_run" in captured.out
    assert "mainz24/soc-agent-smoke" in captured.out
    assert (out_dir / "kernel-metadata.json").is_file()
    assert (out_dir / "main.py").is_file()


def test_cli_check_budget(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """R18.4: Verify `soc-agent dispatch --check-budget` outputs budget summary table."""
    ledger_file = tmp_path / "gpu_budget.json"
    ledger = GPUBudgetLedger(ledger_path=ledger_file)
    ledger.record_usage("T15_smoke", "mainz24/soc-agent-smoke", 0.5, status="success")

    rc = run_dispatch_cli(
        [
            "--check-budget",
            "--budget-path",
            str(ledger_file),
        ]
    )
    assert rc == 0

    captured = capsys.readouterr()
    assert "GPU Budget Ledger Summary (22.0h Cap)" in captured.out
    assert "22.00 h" in captured.out
    assert "0.50 h" in captured.out
    assert "21.50 h" in captured.out
    assert "T15_smoke" in captured.out


def test_live_dispatch_push_and_gates(tmp_path: Path) -> None:
    """Verify non-dry-run subprocess push, budget deduction, BudgetExceededError, and DatasetStagingError."""
    stamp_file = tmp_path / ".preflight_passed"
    ledger_file = tmp_path / "gpu_budget.json"
    out_dir = tmp_path / "kaggle_live"
    generate_preflight_stamp(output_path=stamp_file, runtime_seconds=2.0)

    # 1. Successful mocked `kaggle kernels push`
    mock_proc = MagicMock(returncode=0, stdout="Kernel version 1 successfully pushed", stderr="")
    with patch("soc_agent.dispatch.dispatcher.subprocess.run", return_value=mock_proc) as mock_run:
        res = dispatch_job(
            model="minilm",
            compute="kaggle",
            dry_run=False,
            stamp_path=stamp_file,
            ledger_path=ledger_file,
            output_dir=out_dir,
        )
        assert res.status == "dispatched"
        assert res.requested_hours == pytest.approx(3.0)
        assert res.used_hours == pytest.approx(3.0)
        assert res.remaining_hours == pytest.approx(19.0)
        mock_run.assert_called_once_with(
            ["kaggle", "kernels", "push", "-p", str(out_dir)],
            capture_output=True,
            text=True,
            check=False,
        )

    # 2. Exceeding remaining 19.0h raises BudgetExceededError
    with pytest.raises(BudgetExceededError, match="GPU budget exceeded"):
        dispatch_job(
            model="hierarchical_secbert",
            budget_hours=20.0,
            dry_run=True,
            stamp_path=stamp_file,
            ledger_path=ledger_file,
            output_dir=out_dir,
        )

    # 3. Failed subprocess push raises DispatchError
    fail_proc = MagicMock(returncode=1, stdout="", stderr="401 Unauthorized")
    with patch("soc_agent.dispatch.dispatcher.subprocess.run", return_value=fail_proc):
        with pytest.raises(DispatchError, match="kaggle kernels push failed"):
            dispatch_job(
                model="smoke",
                dry_run=False,
                stamp_path=stamp_file,
                ledger_path=ledger_file,
                output_dir=out_dir,
            )

    # 4. Malformed dataset slugs and unsupported compute provider
    bad_dispatcher = KaggleDispatcher(
        stamp_path=stamp_file,
        ledger_path=ledger_file,
        output_dir=out_dir,
        dataset_sources=["invalid_slug_without_slash"],
    )
    with pytest.raises(DatasetStagingError, match="Invalid Kaggle dataset slug"):
        bad_dispatcher.dispatch(model="smoke", dry_run=True)

    with pytest.raises(DatasetStagingError, match="No Kaggle dataset_sources"):
        bad_dispatcher.verify_dataset_staging(dataset_sources=[])

    with pytest.raises(DatasetStagingError, match="Malformed Kaggle dataset slug"):
        bad_dispatcher.verify_dataset_staging(dataset_sources=["/empty_owner"])

    with pytest.raises(ValueError, match="Unsupported compute provider"):
        bad_dispatcher.dispatch(model="smoke", compute="aws", dry_run=True)

