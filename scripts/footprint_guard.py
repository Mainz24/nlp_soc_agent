#!/usr/bin/env python3
"""scripts/footprint_guard.py - Zero Data Footprint & Daemon Process Guard for VPS .6."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Sequence

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

logging.basicConfig(level=logging.INFO, format="[FOOTPRINT-GUARD] %(levelname)s: %(message)s")
logger = logging.getLogger("footprint_guard")

MAX_FOOTPRINT_MB = 50.0
FORBIDDEN_DATA_EXTENSIONS = (".evtx", ".tar.gz", ".zip", ".bin")
LARGE_WEIGHT_EXTENSIONS = (".safetensors", ".pt", ".pth", ".bin")
FORBIDDEN_DAEMON_NAMES = ("airflow", "mlflow")
DEFAULT_EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
}


def get_footprint_bytes(
    root_dir: str | Path,
    exclude_dirs: set[str] | None = None,
) -> tuple[int, list[tuple[str, int]]]:
    """Calculates total disk footprint in bytes of root_dir, excluding virtualenv/git.

    Returns (total_bytes, file_list).
    """
    root_path = Path(root_dir).resolve()
    excludes = exclude_dirs if exclude_dirs is not None else DEFAULT_EXCLUDE_DIRS
    total_bytes = 0
    scanned_files: list[tuple[str, int]] = []

    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = [d for d in dirnames if d not in excludes]
        for f in filenames:
            file_path = Path(dirpath) / f
            try:
                if file_path.is_file() and not file_path.is_symlink():
                    size = file_path.stat().st_size
                    total_bytes += size
                    scanned_files.append((str(file_path), size))
            except (OSError, FileNotFoundError):
                continue

    return total_bytes, scanned_files


def check_disk_footprint(
    root_dir: str | Path = ".",
    max_mb: float = MAX_FOOTPRINT_MB,
    exclude_dirs: set[str] | None = None,
) -> tuple[bool, float, list[str]]:
    """Verifies that disk footprint does not exceed max_mb and contains no heavy data files.

    Returns (is_passed, footprint_mb, violations).
    """
    total_bytes, file_list = get_footprint_bytes(root_dir, exclude_dirs)
    footprint_mb = total_bytes / (1024 * 1024)
    violations: list[str] = []

    if footprint_mb >= max_mb:
        violations.append(
            f"Disk footprint {footprint_mb:.2f} MB exceeds maximum limit of {max_mb:.2f} MB"
        )

    for file_str, size in file_list:
        p = Path(file_str)
        lower_name = p.name.lower()
        if any(lower_name.endswith(ext) for ext in FORBIDDEN_DATA_EXTENSIONS):
            violations.append(f"Forbidden raw archive found: {p} ({size / (1024 * 1024):.2f} MB)")
        if any(lower_name.endswith(ext) for ext in LARGE_WEIGHT_EXTENSIONS):
            size_mb = size / (1024 * 1024)
            if size_mb > 5.0:
                violations.append(f"Heavy model weight file detected: {p} ({size_mb:.2f} MB)")

    return len(violations) == 0, footprint_mb, violations


def check_daemon_processes(
    forbidden_names: Sequence[str] = FORBIDDEN_DAEMON_NAMES,
) -> tuple[bool, list[str]]:
    """Checks if any forbidden background daemons (airflow, mlflow) are running.

    Returns (is_passed, running_forbidden_processes).
    """
    found: list[str] = []
    if psutil is None:
        logger.warning("psutil not available; skipping process daemon check")
        return True, []

    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmdline_list = [str(arg).lower() for arg in (proc.info.get("cmdline") or [])]
            if not cmdline_list and not name:
                continue

            for forbidden in forbidden_names:
                # 1. Process name matches or starts with forbidden (e.g. "airflow", "airflow-scheduler", "mlflow")
                if (
                    name == forbidden
                    or name.startswith(f"{forbidden}-")
                    or name.startswith(f"{forbidden}_")
                ):
                    found.append(f"PID {proc.info['pid']}: {name} ({' '.join(cmdline_list[:3])})")
                    break

                # 2. Executable in cmdline[0] is forbidden binary
                if cmdline_list:
                    exe_name = Path(cmdline_list[0]).name
                    if exe_name == forbidden or exe_name.startswith(f"{forbidden}-"):
                        found.append(
                            f"PID {proc.info['pid']}: {name} ({' '.join(cmdline_list[:3])})"
                        )
                        break

                    # 3. Running as python module or script: e.g. python -m airflow or python /path/to/airflow
                    if "python" in exe_name and len(cmdline_list) > 1:
                        if (
                            len(cmdline_list) > 2
                            and cmdline_list[1] == "-m"
                            and cmdline_list[2] == forbidden
                        ):
                            found.append(
                                f"PID {proc.info['pid']}: {name} ({' '.join(cmdline_list[:4])})"
                            )
                            break
                        script_name = Path(cmdline_list[1]).name
                        if script_name == forbidden or script_name.startswith(f"{forbidden}."):
                            found.append(
                                f"PID {proc.info['pid']}: {name} ({' '.join(cmdline_list[:3])})"
                            )
                            break
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    return len(found) == 0, found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero data footprint and process daemon guard.")
    parser.add_argument("--root", default=".", help="Root directory to check")
    parser.add_argument("--max-mb", type=float, default=MAX_FOOTPRINT_MB, help="Max allowed MB")
    args = parser.parse_args(argv)

    passed_footprint, mb, violations = check_disk_footprint(args.root, args.max_mb)
    logger.info("Checked disk footprint: %.2f MB / %.2f MB limit", mb, args.max_mb)
    if not passed_footprint:
        for v in violations:
            logger.error("VIOLATION: %s", v)

    passed_daemons, daemons = check_daemon_processes()
    if not passed_daemons:
        for d in daemons:
            logger.error("FORBIDDEN DAEMON: %s", d)
    else:
        logger.info("Process check clean: 0 forbidden daemons running.")

    if passed_footprint and passed_daemons:
        logger.info("All footprint and process guards passed.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
