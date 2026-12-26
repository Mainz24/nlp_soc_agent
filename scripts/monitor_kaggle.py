#!/usr/bin/env python3
"""Monitor Kaggle kernel until terminal status."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env", override=False)
    load_dotenv(override=False)
except ImportError:
    pass

if "KAGGLE_CONFIG_DIR" not in os.environ:
    os.environ["KAGGLE_CONFIG_DIR"] = str(Path(tempfile.gettempdir()) / "kaggle")
Path(os.environ["KAGGLE_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)


def _resolve_kaggle_cmd() -> str:
    exe_bin_dir = str(Path(sys.executable).resolve().parent)
    found = shutil.which("kaggle", path=exe_bin_dir) or shutil.which("kaggle")
    return found or "kaggle"


def monitor_kernel(
    kernel_id: str,
    poll_interval: int = 15,
    timeout_seconds: int = 1800,
) -> int:
    env = os.environ.copy()
    start_time = time.time()
    kaggle_cmd = _resolve_kaggle_cmd()

    print(
        f"[MONITOR] Starting monitoring for {kernel_id} "
        f"(interval={poll_interval}s, timeout={timeout_seconds}s)",
        flush=True,
    )

    while True:
        elapsed = int(time.time() - start_time)
        if elapsed > timeout_seconds:
            print(
                f"[MONITOR] ERROR: Timeout after {elapsed}s waiting for {kernel_id}",
                file=sys.stderr,
                flush=True,
            )
            return 1

        cmd = [kaggle_cmd, "kernels", "status", kernel_id]
        res = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        status_line = (res.stdout or res.stderr).strip()
        print(f"[{elapsed}s] {status_line}", flush=True)

        if "KernelWorkerStatus.COMPLETE" in status_line or '"complete"' in status_line.lower():
            print(
                f"[MONITOR] Kernel {kernel_id} completed successfully in {elapsed}s!",
                flush=True,
            )
            return 0
        if (
            "KernelWorkerStatus.ERROR" in status_line
            or '"error"' in status_line.lower()
            or "failed" in status_line.lower()
            or "cancel" in status_line.lower()
        ):
            print(
                f"[MONITOR] Kernel {kernel_id} failed with status: {status_line}",
                file=sys.stderr,
                flush=True,
            )
            return 1

        time.sleep(poll_interval)


def main() -> int:
    parser = argparse.ArgumentParser(description="Monitor Kaggle kernel status")
    parser.add_argument(
        "kernel_id",
        help="Kaggle kernel slug (e.g. mainz24/soc-agent-minilm-fold1)",
    )
    parser.add_argument(
        "pos_interval",
        nargs="?",
        type=int,
        default=None,
        help="Poll interval in seconds (positional)",
    )
    parser.add_argument(
        "pos_timeout",
        nargs="?",
        type=int,
        default=None,
        help="Max wait timeout in seconds (positional)",
    )
    parser.add_argument("--interval", type=int, default=15, help="Poll interval in seconds")
    parser.add_argument("--timeout", type=int, default=1800, help="Max wait timeout in seconds")
    args = parser.parse_args()

    interval = args.pos_interval if args.pos_interval is not None else args.interval
    timeout = args.pos_timeout if args.pos_timeout is not None else args.timeout
    return monitor_kernel(args.kernel_id, poll_interval=interval, timeout_seconds=timeout)


if __name__ == "__main__":
    sys.exit(main())
