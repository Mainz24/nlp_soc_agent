"""Public API for the 4-stage preflight dry-run pipeline and staging gatekeeper (R17)."""

from __future__ import annotations

try:
    from soc_agent.preflight.runner import (
        ALL_STAGE_NAMES,
        STAGE_ALIASES,
        PreflightReport,
        resolve_stage_names,
        run_preflight,
    )
    from soc_agent.preflight.stages import (
        StageResult,
        _assert_no_secrets,
        _detect_base64_secrets,
        assert_no_secrets,
        run_stage1_static,
        run_stage2_unit,
        run_stage3_data_smoke,
        run_stage4_training_dryrun,
    )
except Exception:
    pass
from soc_agent.preflight.stamp import (
    DEFAULT_STAMP_PATH,
    DEFAULT_TTL_SECONDS,
    PreflightStamp,
    generate_preflight_stamp,
    get_head_commit_sha,
    verify_preflight_stamp,
)

__all__ = [
    "ALL_STAGE_NAMES",
    "DEFAULT_STAMP_PATH",
    "DEFAULT_TTL_SECONDS",
    "PreflightReport",
    "PreflightStamp",
    "STAGE_ALIASES",
    "StageResult",
    "_assert_no_secrets",
    "_detect_base64_secrets",
    "assert_no_secrets",
    "generate_preflight_stamp",
    "get_head_commit_sha",
    "resolve_stage_names",
    "run_preflight",
    "run_stage1_static",
    "run_stage2_unit",
    "run_stage3_data_smoke",
    "run_stage4_training_dryrun",
    "verify_preflight_stamp",
]
