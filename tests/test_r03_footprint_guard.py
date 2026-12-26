"""Tests for R03: Zero Data Footprint on VPS .6 and daemon process guards."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.footprint_guard import (
    MAX_FOOTPRINT_MB,
    check_daemon_processes,
    check_disk_footprint,
    get_footprint_bytes,
)


def test_r03_footprint_threshold_enforcement():
    root = Path(__file__).resolve().parent.parent

    # Enforce current repository disk footprint is < 50 MB (excluding virtualenv and git)
    passed, footprint_mb, violations = check_disk_footprint(root, max_mb=MAX_FOOTPRINT_MB)
    assert passed, f"Current repository violates footprint guard: {violations}"
    assert footprint_mb < MAX_FOOTPRINT_MB, (
        f"Footprint {footprint_mb:.2f} MB exceeds {MAX_FOOTPRINT_MB} MB limit"
    )

    # Verify virtualenv exclusion
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        # Create a tiny allowed file
        small_file = tmp_path / "valid.txt"
        small_file.write_text("ok")

        # Create simulated virtualenv with 10 MB file
        fake_venv = tmp_path / ".venv"
        fake_venv.mkdir()
        fake_venv_file = fake_venv / "heavy_binary.bin"
        fake_venv_file.write_bytes(b"0" * (10 * 1024 * 1024))

        # Check that .venv is excluded
        bytes_count, _ = get_footprint_bytes(tmp_path)
        assert bytes_count == len("ok")

        # Test violation when non-excluded file exceeds threshold
        heavy_project_file = tmp_path / "data_dump.raw"
        heavy_project_file.write_bytes(b"0" * (2 * 1024 * 1024))
        passed_small, mb_small, violations_small = check_disk_footprint(tmp_path, max_mb=1.0)
        assert not passed_small
        assert any("exceeds maximum limit" in v for v in violations_small)

        # Test violation on forbidden file extension
        evtx_file = tmp_path / "attack.evtx"
        evtx_file.write_text("raw evtx")
        passed_ext, _, violations_ext = check_disk_footprint(tmp_path, max_mb=50.0)
        assert not passed_ext
        assert any("Forbidden raw archive" in v for v in violations_ext)


def test_r03_no_forbidden_daemons():
    # Verify current live system has zero airflow / mlflow processes
    clean, running = check_daemon_processes()
    assert clean, f"Forbidden daemon process detected on control plane: {running}"
    assert len(running) == 0

    # Test detection when a forbidden process is present using mock
    mock_proc1 = MagicMock()
    mock_proc1.info = {"pid": 101, "name": "airflow-scheduler", "cmdline": ["airflow", "scheduler"]}

    mock_proc2 = MagicMock()
    mock_proc2.info = {
        "pid": 102,
        "name": "mlflow",
        "cmdline": ["mlflow", "server", "--port", "5000"],
    }

    mock_proc_clean = MagicMock()
    mock_proc_clean.info = {"pid": 103, "name": "pytest", "cmdline": ["pytest", "tests"]}

    with patch("psutil.process_iter", return_value=[mock_proc1, mock_proc2, mock_proc_clean]):
        mock_clean, mock_found = check_daemon_processes()
        assert not mock_clean
        assert len(mock_found) == 2
        assert any("airflow" in p for p in mock_found)
        assert any("mlflow" in p for p in mock_found)
