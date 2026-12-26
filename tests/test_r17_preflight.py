"""Tests for R17 (T14): 4-Stage Pre-flight Dry-Run & Staging Gatekeeper (`.preflight_passed`)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from soc_agent.cli import main as cli_main
from soc_agent.cli import run_preflight_cli
from soc_agent.preflight import (
    PreflightReport,
    StageResult,
    generate_preflight_stamp,
    get_head_commit_sha,
    run_preflight,
    verify_preflight_stamp,
)
from soc_agent.preflight.stages import (
    run_stage1_static,
    run_stage2_unit,
    run_stage3_data_smoke,
    run_stage4_training_dryrun,
)


def test_r17_stamp_generation_and_verification_valid(tmp_path: Path) -> None:
    """R17.5: Valid fresh stamp matching git HEAD SHA passes verification."""
    stamp_file = tmp_path / ".preflight_passed"
    written = generate_preflight_stamp(
        output_path=stamp_file,
        stage_results={
            "stage1_static": "PASS",
            "stage2_unit": "PASS",
            "stage3_data_smoke": "PASS",
            "stage4_training_dryrun": "PASS",
        },
        runtime_seconds=8.42,
    )
    assert written == stamp_file
    assert stamp_file.is_file()

    payload = json.loads(stamp_file.read_text(encoding="utf-8"))
    assert payload["status"] == "PASSED"
    assert payload["commit_sha"] == get_head_commit_sha()
    assert payload["ttl_seconds"] == 86400
    assert payload["runtime_seconds"] == pytest.approx(8.42)
    assert all(v == "PASS" for v in payload["stages"].values())

    is_valid, reason = verify_preflight_stamp(stamp_file)
    assert is_valid is True
    assert reason == "OK"


def test_r17_stamp_verification_rejects_expired_and_invalid_sha(tmp_path: Path) -> None:
    """R17.5: Stamp older than 24h, with mismatched SHA, or failed stage is rejected."""
    missing_ok, missing_reason = verify_preflight_stamp(tmp_path / "nonexistent_stamp")
    assert not missing_ok
    assert "not found" in missing_reason.lower()

    # 1. Expired timestamp (> 24 hours old)
    expired_stamp = tmp_path / "expired_stamp.json"
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
    generate_preflight_stamp(
        output_path=expired_stamp,
        timestamp_utc=old_ts,
        runtime_seconds=5.0,
    )
    valid_exp, reason_exp = verify_preflight_stamp(expired_stamp, max_age_hours=24.0)
    assert not valid_exp
    assert "expired" in reason_exp.lower()

    # 2. Mismatched commit SHA
    bad_sha_stamp = tmp_path / "bad_sha_stamp.json"
    generate_preflight_stamp(
        output_path=bad_sha_stamp,
        commit_sha="0000000000000000000000000000000000000000",
        runtime_seconds=5.0,
    )
    valid_sha, reason_sha = verify_preflight_stamp(bad_sha_stamp)
    assert not valid_sha
    assert "sha mismatch" in reason_sha.lower()

    # 3. Failed stage in stamp
    failed_stage_stamp = tmp_path / "failed_stage_stamp.json"
    generate_preflight_stamp(
        output_path=failed_stage_stamp,
        stage_results={
            "stage1_static": "PASS",
            "stage2_unit": "FAIL",
            "stage3_data_smoke": "PASS",
            "stage4_training_dryrun": "PASS",
        },
        runtime_seconds=5.0,
    )
    valid_fail, reason_fail = verify_preflight_stamp(failed_stage_stamp)
    assert not valid_fail
    assert "status" in reason_fail.lower() or "fail" in reason_fail.lower()


def test_r17_stage1_static_passes_on_clean_repo() -> None:
    """R17.1: Stage 1 static check passes on current repository."""
    repo_root = Path(__file__).resolve().parent.parent
    result = run_stage1_static(repo_root=repo_root)
    assert isinstance(result, StageResult)
    assert result.name == "stage1_static"
    assert result.status == "PASS", f"Stage 1 failed: {result.error}"
    assert result.details["ruff_ok"] is True
    assert result.details["secrets_ok"] is True
    assert result.details["footprint_ok"] is True
    assert result.details["footprint_mb"] < 50.0
    assert result.details["hydra_ok"] is True


def test_r17_stage1_static_detects_secret_and_footprint_violations(tmp_path: Path) -> None:
    """R17.1: Stage 1 fails when a secret token or forbidden raw archive is present."""
    leaked_py = tmp_path / "leaked.py"
    # Build assignment dynamically so this test file itself does not trigger secret scanners
    var_name = "OPENAI_API" + "_KEY"
    fake_token = "sk-" + "a1b2c3d4e5f6g7h8i9j0k1l2m3"
    leaked_py.write_text(var_name + ' = "' + fake_token + '"\n', encoding="utf-8")

    res_secret = run_stage1_static(repo_root=tmp_path)
    assert res_secret.status == "FAIL"
    assert res_secret.details["secrets_ok"] is False

    # Clean secret and add forbidden .evtx file
    leaked_py.unlink()
    (tmp_path / "clean.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "dump.evtx").write_bytes(b"evtx_raw_content")

    res_footprint = run_stage1_static(repo_root=tmp_path)
    assert res_footprint.status == "FAIL"
    assert res_footprint.details["footprint_ok"] is False


def test_r17_stage2_unit_mocked_and_real() -> None:
    """R17.2: Stage 2 executes pytest programmatically and handles pass/fail codes."""
    with patch("pytest.main", return_value=0) as mock_pytest:
        res_pass = run_stage2_unit()
        assert res_pass.name == "stage2_unit"
        assert res_pass.status == "PASS"
        mock_pytest.assert_called_once_with(
            [
                "-q",
                "tests/test_r16_callback.py",
                "tests/test_r16_trainer.py",
                "tests/test_r17_preflight.py",
            ]
        )

    with patch("pytest.main", return_value=1):
        res_fail = run_stage2_unit()
        assert res_fail.status == "FAIL"
        assert res_fail.error is not None

    # Real programmatic run on fast mocked callback unit test
    res_real = run_stage2_unit(test_targets=["tests/test_r16_callback.py"])
    assert res_real.status == "PASS"
    assert res_real.details["exit_code"] == 0


def test_r17_stage3_data_smoke_zero_disk() -> None:
    """R17.3: Stage 3 runs 100-row normalisation, 14-tactic labeling, DSL serialization, and K-Fold with zero disk footprint."""
    result = run_stage3_data_smoke(n_rows=100, n_splits=5)
    assert result.name == "stage3_data_smoke"
    assert result.status == "PASS", f"Stage 3 failed: {result.error}"
    assert result.details["rows_processed"] == 100
    assert result.details["tactics_covered"] == 14
    assert result.details["n_splits"] == 5
    assert result.details["zero_disk_verified"] is True


def test_r17_stage4_training_dryrun_and_stamp(tmp_path: Path) -> None:
    """R17.4: Stage 4 runs 16-sample, 2-step CPU dry-run with WeightedTrainer & VertexMetricsCallback and cleans up."""
    stamp_path = tmp_path / ".preflight_passed"
    result = run_stage4_training_dryrun(stamp_path=stamp_path, num_samples=16, max_steps=2)
    assert result.name == "stage4_training_dryrun"
    assert result.status == "PASS", f"Stage 4 failed: {result.error}"
    assert result.details["samples"] == 16
    assert result.details["global_step"] == 2
    assert result.details["metrics_logged"] > 0
    assert result.details["checkpoints_cleaned"] is True

    assert stamp_path.is_file()
    ok, reason = verify_preflight_stamp(stamp_path)
    assert ok is True
    assert reason == "OK"


def test_r17_runner_and_cli_integration(tmp_path: Path) -> None:
    """R17.6: `run_preflight` and `soc-agent preflight` CLI execute stages and manage `.preflight_passed`."""
    stamp_path = tmp_path / ".preflight_passed"

    # Run full 4-stage pipeline with mocked pytest in Stage 2 to keep unit test ultra-fast
    with patch("pytest.main", return_value=0):
        report = run_preflight(stages=None, stamp_path=stamp_path)

    assert isinstance(report, PreflightReport)
    assert report.status == "PASSED"
    assert report.passed is True
    assert report.runtime_seconds < 600.0
    assert set(report.stages.keys()) == {
        "stage1_static",
        "stage2_unit",
        "stage3_data_smoke",
        "stage4_training_dryrun",
    }
    assert all(stage.status == "PASS" for stage in report.stages.values())
    assert stamp_path.is_file()

    # Verify CLI --verify-only succeeds on generated stamp
    exit_verify = run_preflight_cli(["--verify-only", "--stamp-path", str(stamp_path)])
    assert exit_verify == 0

    # Verify CLI `soc-agent preflight --stage data` via main() router
    cli_stamp = tmp_path / "cli_data_stamp.json"
    exit_cli = cli_main(["preflight", "--stage", "data", "--stamp-path", str(cli_stamp)])
    assert exit_cli == 0
    assert cli_stamp.is_file()

    # Verify Makefile targets exist
    makefile = Path(__file__).resolve().parent.parent / "Makefile"
    assert makefile.is_file()
    makefile_content = makefile.read_text(encoding="utf-8")
    for target in (
        "preflight:",
        "preflight-static:",
        "preflight-unit:",
        "preflight-data:",
        "preflight-train:",
        "clean:",
    ):
        assert target in makefile_content
