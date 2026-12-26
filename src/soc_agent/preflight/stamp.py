"""Preflight stamp generation and verification gatekeeper (R17.5).

Manages the `.preflight_passed` JSON artifact required before Phase D GPU dispatch.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("soc_agent.preflight.stamp")

DEFAULT_STAMP_PATH = ".preflight_passed"
DEFAULT_TTL_SECONDS = 86400
REQUIRED_STAGES = (
    "stage1_static",
    "stage2_unit",
    "stage3_data_smoke",
    "stage4_training_dryrun",
)


def get_head_commit_sha(repo_root: Optional[str | Path] = None) -> str:
    """Return the current Git HEAD commit SHA."""
    cwd = str(repo_root) if repo_root is not None else None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception as exc:
        logger.warning("Could not resolve git HEAD SHA: %s", exc)
        return "unknown"


@dataclass
class PreflightStamp:
    """Structured representation of the `.preflight_passed` gatekeeper stamp."""

    status: str
    commit_sha: str
    timestamp_utc: str
    ttl_seconds: int = DEFAULT_TTL_SECONDS
    stages: dict[str, str] = field(default_factory=dict)
    runtime_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize stamp fields to a JSON-compatible dictionary."""
        return {
            "status": self.status,
            "commit_sha": self.commit_sha,
            "timestamp_utc": self.timestamp_utc,
            "ttl_seconds": int(self.ttl_seconds),
            "stages": dict(self.stages),
            "runtime_seconds": round(float(self.runtime_seconds), 4),
        }

    def save(self, output_path: str | Path = DEFAULT_STAMP_PATH) -> Path:
        """Write the stamp JSON to disk."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_file(cls, stamp_path: str | Path = DEFAULT_STAMP_PATH) -> PreflightStamp:
        """Load a PreflightStamp from a JSON file."""
        path = Path(stamp_path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            status=str(raw.get("status", "")),
            commit_sha=str(raw.get("commit_sha", "")),
            timestamp_utc=str(raw.get("timestamp_utc", "")),
            ttl_seconds=int(raw.get("ttl_seconds", DEFAULT_TTL_SECONDS)),
            stages=dict(raw.get("stages", {})),
            runtime_seconds=float(raw.get("runtime_seconds", 0.0)),
        )


def _normalize_stage_results(stage_results: Optional[dict[str, Any]]) -> dict[str, str]:
    """Normalize arbitrary stage result mappings into `{stage_name: 'PASS'|'FAIL'}`."""
    if stage_results is None:
        return {stage: "PASS" for stage in REQUIRED_STAGES}

    normalized: dict[str, str] = {}
    for key, val in stage_results.items():
        if hasattr(val, "status"):
            normalized[key] = str(val.status)
        elif isinstance(val, dict) and "status" in val:
            normalized[key] = str(val["status"])
        else:
            normalized[key] = str(val)
    return normalized


def generate_preflight_stamp(
    output_path: str | Path = DEFAULT_STAMP_PATH,
    stage_results: Optional[dict[str, Any]] = None,
    runtime_seconds: float = 0.0,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    commit_sha: Optional[str] = None,
    timestamp_utc: Optional[str] = None,
    repo_root: Optional[str | Path] = None,
) -> Path:
    """Generate and persist the `.preflight_passed` stamp file.

    Args:
        output_path: Destination file path for the JSON stamp.
        stage_results: Mapping of stage names to status strings or StageResult objects.
        runtime_seconds: Total runtime of the preflight pipeline in seconds.
        ttl_seconds: Stamp time-to-live in seconds (default: 86400 = 24h).
        commit_sha: Optional explicit commit SHA override; resolved from git HEAD if None.
        timestamp_utc: Optional explicit ISO-8601 UTC timestamp override.
        repo_root: Optional repository root directory for git SHA lookup.

    Returns:
        Path to the written stamp file.
    """
    normalized_stages = _normalize_stage_results(stage_results)
    all_passed = bool(normalized_stages) and all(
        status == "PASS" for status in normalized_stages.values()
    )
    overall_status = "PASSED" if all_passed else "FAILED"
    resolved_sha = commit_sha if commit_sha is not None else get_head_commit_sha(repo_root)
    resolved_ts = (
        timestamp_utc
        if timestamp_utc is not None
        else datetime.now(timezone.utc).isoformat()
    )

    stamp = PreflightStamp(
        status=overall_status,
        commit_sha=resolved_sha,
        timestamp_utc=resolved_ts,
        ttl_seconds=ttl_seconds,
        stages=normalized_stages,
        runtime_seconds=runtime_seconds,
    )
    saved_path = stamp.save(output_path)
    logger.info(
        "Generated preflight stamp at %s (status=%s, sha=%s)",
        saved_path,
        overall_status,
        resolved_sha,
    )
    return saved_path


def _parse_iso_utc(ts_str: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    cleaned = ts_str.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def verify_preflight_stamp(
    stamp_path: str | Path = DEFAULT_STAMP_PATH,
    max_age_hours: float = 24.0,
    expected_sha: Optional[str] = None,
    repo_root: Optional[str | Path] = None,
) -> tuple[bool, str]:
    """Verify that the preflight stamp exists, matches HEAD, is fresh, and passed all stages.

    Args:
        stamp_path: Path to `.preflight_passed`.
        max_age_hours: Maximum allowed stamp age in hours (default: 24.0).
        expected_sha: Optional expected commit SHA override; defaults to current git HEAD.
        repo_root: Optional repository root for git HEAD lookup.

    Returns:
        Tuple of `(is_valid, reason)` where `reason` is `"OK"` when valid.
    """
    path = Path(stamp_path)
    if not path.is_file():
        return False, f"Preflight stamp not found: {path}"

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Invalid preflight stamp JSON: {exc}"

    if not isinstance(data, dict):
        return False, "Preflight stamp root must be a JSON object"

    status = data.get("status")
    if status != "PASSED":
        return False, f"Preflight stamp status is '{status}', expected 'PASSED'"

    stages = data.get("stages")
    if not isinstance(stages, dict) or not stages:
        return False, "Preflight stamp is missing stage results"

    failed_stages = [name for name, st in stages.items() if st != "PASS"]
    if failed_stages:
        return False, f"Preflight stamp has non-PASS stages: {failed_stages}"

    stamp_sha = data.get("commit_sha")
    if not stamp_sha or not isinstance(stamp_sha, str):
        return False, "Preflight stamp is missing commit_sha"

    head_sha = expected_sha if expected_sha is not None else get_head_commit_sha(repo_root)
    if stamp_sha != head_sha:
        return (
            False,
            f"Commit SHA mismatch: stamp has '{stamp_sha}', current HEAD is '{head_sha}'",
        )

    ts_raw = data.get("timestamp_utc")
    if not ts_raw or not isinstance(ts_raw, str):
        return False, "Preflight stamp is missing timestamp_utc"

    try:
        stamp_time = _parse_iso_utc(ts_raw)
    except Exception as exc:
        return False, f"Invalid timestamp_utc '{ts_raw}': {exc}"

    now_utc = datetime.now(timezone.utc)
    age_seconds = (now_utc - stamp_time).total_seconds()
    max_age_seconds = max_age_hours * 3600.0
    ttl_seconds = float(data.get("ttl_seconds", DEFAULT_TTL_SECONDS))
    effective_limit = min(max_age_seconds, ttl_seconds) if max_age_hours == 24.0 else max_age_seconds

    if age_seconds > effective_limit:
        age_hours = age_seconds / 3600.0
        limit_hours = effective_limit / 3600.0
        return (
            False,
            f"Preflight stamp expired: age {age_hours:.2f}h exceeds limit of {limit_hours:.2f}h",
        )

    return True, "OK"
