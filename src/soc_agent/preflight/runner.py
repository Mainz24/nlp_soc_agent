"""Orchestrator for the 4-stage preflight dry-run pipeline (R17).

Executes stages sequentially, enforces the <10 minute runtime invariant,
and generates `.preflight_passed` when all stages pass.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from soc_agent.preflight.stages import (
    StageResult,
    run_stage1_static,
    run_stage2_unit,
    run_stage3_data_smoke,
    run_stage4_training_dryrun,
)
from soc_agent.preflight.stamp import (
    DEFAULT_STAMP_PATH,
    generate_preflight_stamp,
    get_head_commit_sha,
)

logger = logging.getLogger("soc_agent.preflight.runner")

MAX_PREFLIGHT_RUNTIME_SECONDS = 600.0

STAGE_ALIASES: dict[str, str] = {
    "1": "stage1_static",
    "static": "stage1_static",
    "stage1": "stage1_static",
    "stage1_static": "stage1_static",
    "2": "stage2_unit",
    "unit": "stage2_unit",
    "stage2": "stage2_unit",
    "stage2_unit": "stage2_unit",
    "3": "stage3_data_smoke",
    "data": "stage3_data_smoke",
    "data_smoke": "stage3_data_smoke",
    "stage3": "stage3_data_smoke",
    "stage3_data_smoke": "stage3_data_smoke",
    "4": "stage4_training_dryrun",
    "train": "stage4_training_dryrun",
    "training": "stage4_training_dryrun",
    "training_dryrun": "stage4_training_dryrun",
    "stage4": "stage4_training_dryrun",
    "stage4_training_dryrun": "stage4_training_dryrun",
}

ALL_STAGE_NAMES: tuple[str, ...] = (
    "stage1_static",
    "stage2_unit",
    "stage3_data_smoke",
    "stage4_training_dryrun",
)


@dataclass
class PreflightReport:
    """Summary report returned by `run_preflight`."""

    status: str  # "PASSED" | "FAILED"
    stages: dict[str, StageResult] = field(default_factory=dict)
    runtime_seconds: float = 0.0
    commit_sha: str = ""
    timestamp_utc: str = ""
    stamp_path: Optional[Path] = None

    @property
    def passed(self) -> bool:
        """Return True if overall preflight status is PASSED."""
        return self.status == "PASSED"

    @property
    def stage_statuses(self) -> dict[str, str]:
        """Return mapping of stage_name -> 'PASS'|'FAIL'."""
        return {name: res.status for name, res in self.stages.items()}

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a dictionary."""
        return {
            "status": self.status,
            "commit_sha": self.commit_sha,
            "timestamp_utc": self.timestamp_utc,
            "runtime_seconds": round(float(self.runtime_seconds), 4),
            "stamp_path": str(self.stamp_path) if self.stamp_path else None,
            "stages": {name: res.to_dict() for name, res in self.stages.items()},
        }


def resolve_stage_names(stages: Optional[Sequence[str] | str]) -> list[str]:
    """Normalize user-specified stage identifiers into canonical stage names."""
    if stages is None:
        return list(ALL_STAGE_NAMES)

    if isinstance(stages, str):
        raw_items = [part.strip() for part in stages.split(",") if part.strip()]
    else:
        raw_items = []
        for item in stages:
            raw_items.extend(part.strip() for part in str(item).split(",") if part.strip())

    if not raw_items or any(item.lower() == "all" for item in raw_items):
        return list(ALL_STAGE_NAMES)

    resolved: list[str] = []
    for item in raw_items:
        key = item.lower()
        if key not in STAGE_ALIASES:
            raise ValueError(
                f"Unknown preflight stage '{item}'. "
                f"Valid stages: {list(ALL_STAGE_NAMES)} or aliases {sorted(STAGE_ALIASES.keys())}"
            )
        canonical = STAGE_ALIASES[key]
        if canonical not in resolved:
            resolved.append(canonical)
    return resolved


def run_preflight(
    stages: Optional[list[str] | str] = None,
    stamp_path: str | Path = DEFAULT_STAMP_PATH,
    repo_root: Optional[Path | str] = None,
    max_runtime_seconds: float = MAX_PREFLIGHT_RUNTIME_SECONDS,
) -> PreflightReport:
    """Execute the preflight dry-run pipeline and write `.preflight_passed` on success.

    Args:
        stages: Optional list of stage names/aliases to run (defaults to all 4 stages).
        stamp_path: Destination file path for the gatekeeper stamp.
        repo_root: Optional repository root path for Stage 1 and git HEAD lookup.
        max_runtime_seconds: Maximum allowed runtime in seconds (default: 600s = 10 min).

    Returns:
        `PreflightReport` with per-stage results and overall status.
    """
    selected_stages = resolve_stage_names(stages)
    start_time = time.perf_counter()
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    commit_sha = get_head_commit_sha(repo_root)

    dispatch_table: dict[str, Callable[[], StageResult]] = {
        "stage1_static": lambda: run_stage1_static(repo_root=repo_root),
        "stage2_unit": lambda: run_stage2_unit(),
        "stage3_data_smoke": lambda: run_stage3_data_smoke(),
        "stage4_training_dryrun": lambda: run_stage4_training_dryrun(),
    }

    stage_results: dict[str, StageResult] = {}
    for stage_name in selected_stages:
        logger.info("Running preflight stage: %s", stage_name)
        runner_fn = dispatch_table[stage_name]
        result = runner_fn()
        stage_results[stage_name] = result
        logger.info(
            "Completed preflight stage %s: %s (%.2fs)",
            stage_name,
            result.status,
            result.duration,
        )

    runtime_seconds = time.perf_counter() - start_time
    all_stages_passed = bool(stage_results) and all(
        res.status == "PASS" for res in stage_results.values()
    )
    within_budget = runtime_seconds <= max_runtime_seconds
    overall_passed = all_stages_passed and within_budget
    overall_status = "PASSED" if overall_passed else "FAILED"

    written_stamp: Optional[Path] = None
    if stamp_path:
        target_stamp = Path(stamp_path)
        if overall_passed:
            written_stamp = generate_preflight_stamp(
                output_path=target_stamp,
                stage_results=stage_results,
                runtime_seconds=runtime_seconds,
                commit_sha=commit_sha,
                timestamp_utc=timestamp_utc,
                repo_root=repo_root,
            )
        else:
            # Ensure no stale passing stamp remains on disk when preflight fails
            target_stamp.unlink(missing_ok=True)

    return PreflightReport(
        status=overall_status,
        stages=stage_results,
        runtime_seconds=runtime_seconds,
        commit_sha=commit_sha,
        timestamp_utc=timestamp_utc,
        stamp_path=written_stamp,
    )
