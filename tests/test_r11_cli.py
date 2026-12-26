"""Tests for R11.6: soc-agent serialize CLI subcommand."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SOC_AGENT = [sys.executable, "-m", "soc_agent.cli"]
FIXTURE_PARQUET = "tests/fixtures/events_v1_sample.parquet"


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        SOC_AGENT + args,
        capture_output=True,
        text=True,
        check=False,
    )


def test_r11_cli_serialize_single_stdout():
    result = _run(["serialize", "--input", FIXTURE_PARQUET, "--mode", "single", "--output", "-"])
    assert result.returncode == 0, result.stderr
    assert "host=" in result.stdout
    assert "---" in result.stdout


def test_r11_cli_serialize_window_stdout():
    result = _run(
        [
            "serialize",
            "--input",
            FIXTURE_PARQUET,
            "--mode",
            "window",
            "--window-size",
            "5",
            "--output",
            "-",
        ]
    )
    assert result.returncode == 0, result.stderr
    assert "<W5>" in result.stdout
    assert "</W5>" in result.stdout
    assert " || " in result.stdout


def test_r11_cli_serialize_to_file(tmp_path: Path):
    out = tmp_path / "out.txt"
    result = _run(
        [
            "serialize",
            "--input",
            FIXTURE_PARQUET,
            "--mode",
            "single",
            "--output",
            str(out),
        ]
    )
    assert result.returncode == 0, result.stderr
    assert out.is_file()
    assert "host=" in out.read_text()


def test_r11_cli_serialize_invalid_window_size():
    result = _run(
        [
            "serialize",
            "--input",
            FIXTURE_PARQUET,
            "--mode",
            "window",
            "--window-size",
            "3",
            "--output",
            "-",
        ]
    )
    assert result.returncode != 0


def test_r11_cli_serialize_missing_input():
    result = _run(["serialize", "--input", "does_not_exist.parquet", "--output", "-"])
    assert result.returncode != 0


def test_r11_cli_help():
    result = _run(["serialize", "--help"])
    assert result.returncode == 0
    assert "--input" in result.stdout
    assert "--mode" in result.stdout
    assert "--max-tokens" in result.stdout
