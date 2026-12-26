"""Tests for R12.5: soc-agent split CLI subcommand."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from soc_agent.splitting import load_manifest

SOC_AGENT = [sys.executable, "-m", "soc_agent.cli"]


def _make_parquet(path: Path, n_groups: int = 25) -> Path:
    """Write a deterministic multi-group Parquet fixture for CLI tests."""
    rows: list[dict[str, object]] = []
    for g in range(n_groups):
        host = f"host{g}"
        session_id = f"sess{g}"
        label_tactic = f"T{(g % 5) + 1:02d}"
        for r in range(4):
            rows.append(
                {
                    "event_id": f"e{g}_{r}",
                    "ts": pd.Timestamp("2024-01-01") + pd.Timedelta(seconds=g * 10 + r),
                    "host": host,
                    "image": "c:\\windows\\system32\\cmd.exe",
                    "cmdline": "cmd.exe /c echo test",
                    "parent_image": "c:\\windows\\explorer.exe",
                    "hashes": None,
                    "src_ip": None,
                    "dst_ip": None,
                    "session_id": session_id,
                    "label_tactic": label_tactic,
                    "label_technique": "T1059.001",
                }
            )
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        SOC_AGENT + args,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def sample_parquet(tmp_path: Path) -> Path:
    return _make_parquet(tmp_path / "events_labeled.parquet")


def test_cli_split_success(sample_parquet: Path, tmp_path: Path) -> None:
    out_parquet = tmp_path / "events_with_folds.parquet"
    manifest_path = tmp_path / "fold_manifest.json"
    result = _run(
        [
            "split",
            "--input",
            str(sample_parquet),
            "--output",
            str(out_parquet),
            "--manifest-output",
            str(manifest_path),
            "--n-splits",
            "5",
            "--group-by",
            "host",
            "--seed",
            "42",
        ]
    )
    assert result.returncode == 0, result.stderr

    assert out_parquet.is_file()
    out_df = pd.read_parquet(out_parquet)
    assert "fold" in out_df.columns
    assert set(out_df["fold"].unique()) == {0, 1, 2, 3, 4}

    assert manifest_path.is_file()
    manifest = load_manifest(manifest_path)
    assert manifest.n_splits == 5
    assert manifest.total_samples == len(out_df)


def test_cli_split_default_paths(sample_parquet: Path) -> None:
    result = _run(
        [
            "split",
            "--input",
            str(sample_parquet),
            "--n-splits",
            "5",
        ]
    )
    assert result.returncode == 0, result.stderr

    default_parquet = sample_parquet.parent / f"{sample_parquet.stem}_folds{sample_parquet.suffix}"
    default_manifest = sample_parquet.parent / f"{sample_parquet.stem}_fold_manifest.json"
    assert default_parquet.is_file()
    assert default_manifest.is_file()


def test_cli_split_missing_input() -> None:
    result = _run(
        [
            "split",
            "--input",
            "does_not_exist.parquet",
        ]
    )
    assert result.returncode != 0


def test_cli_split_invalid_n_splits(sample_parquet: Path) -> None:
    result = _run(
        [
            "split",
            "--input",
            str(sample_parquet),
            "--n-splits",
            "100",
        ]
    )
    assert result.returncode != 0


def test_cli_split_help() -> None:
    result = _run(["split", "--help"])
    assert result.returncode == 0
    assert "--input" in result.stdout
    assert "--manifest-output" in result.stdout
    assert "--group-by" in result.stdout


def test_cli_main_help_lists_split() -> None:
    result = _run(["--help"])
    assert result.returncode == 0
    assert "split" in result.stdout


def test_cli_split_with_session_grouping(sample_parquet: Path, tmp_path: Path) -> None:
    out_parquet = tmp_path / "out.parquet"
    result = _run(
        [
            "split",
            "--input",
            str(sample_parquet),
            "--output",
            str(out_parquet),
            "--group-by",
            "session",
        ]
    )
    assert result.returncode == 0, result.stderr
    df = pd.read_parquet(out_parquet)
    assert "fold" in df.columns


def test_cli_split_no_shuffle(sample_parquet: Path, tmp_path: Path) -> None:
    out_parquet = tmp_path / "out.parquet"
    result = _run(
        [
            "split",
            "--input",
            str(sample_parquet),
            "--output",
            str(out_parquet),
            "--no-shuffle",
        ]
    )
    assert result.returncode == 0, result.stderr
    df = pd.read_parquet(out_parquet)
    assert set(df["fold"].unique()) == {0, 1, 2, 3, 4}
