#!/usr/bin/env python3
"""scripts/gcs_lifecycle_guard.py - Ephemeral GCS Staging Buffer & Lifecycle Guard."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="[GCS-LIFECYCLE-GUARD] %(levelname)s: %(message)s")
logger = logging.getLogger("gcs_lifecycle_guard")

MAX_GCS_BUFFER_MB = 100.0
REQUIRED_PURGE_AGE_DAYS = 7

STANDARD_GCS_LIFECYCLE_POLICY: dict[str, Any] = {
    "rule": [
        {
            "action": {"type": "Delete"},
            "condition": {"age": REQUIRED_PURGE_AGE_DAYS},
        }
    ]
}


def verify_lifecycle_rule(
    policy_data: dict[str, Any] | list[dict[str, Any]],
    required_age_days: int = REQUIRED_PURGE_AGE_DAYS,
) -> tuple[bool, str]:
    """Validates that GCS lifecycle rule includes auto-purge Delete at age <= required_age_days.

    Returns (is_compliant, explanation).
    """
    if isinstance(policy_data, dict):
        rules = policy_data.get("rule", policy_data.get("rules", []))
    elif isinstance(policy_data, list):
        rules = policy_data
    else:
        return False, f"Invalid policy format: expected dict or list, got {type(policy_data)}"

    if not rules:
        return False, "Lifecycle policy has no rules defined"

    for rule in rules:
        action = rule.get("action", {})
        condition = rule.get("condition", {})
        action_type = (action.get("type") or "").strip().lower()
        age = condition.get("age")

        if action_type == "delete" and age is not None:
            if age <= required_age_days:
                return (
                    True,
                    f"Compliant auto-purge rule found: Delete action at age {age} days (threshold <= {required_age_days})",
                )
            else:
                return (
                    False,
                    f"Non-compliant retention age {age} days exceeds max limit of {required_age_days} days",
                )

    return False, "No Delete action rule with age condition found in lifecycle policy"


def verify_staging_buffer_size(
    total_bytes: int,
    max_mb: float = MAX_GCS_BUFFER_MB,
) -> tuple[bool, str]:
    """Verifies that total size of staged objects in GCS is strictly below max_mb.

    Returns (is_compliant, explanation).
    """
    size_mb = total_bytes / (1024 * 1024)
    if size_mb >= max_mb:
        return (
            False,
            f"Staging buffer size {size_mb:.2f} MB exceeds maximum allowed limit of {max_mb:.2f} MB",
        )
    return True, f"Staging buffer size {size_mb:.2f} MB is within limit (< {max_mb:.2f} MB)"


def verify_gcs_staging_config(
    policy_data: dict[str, Any] | list[dict[str, Any]],
    buffer_bytes: int = 0,
    max_mb: float = MAX_GCS_BUFFER_MB,
    required_age_days: int = REQUIRED_PURGE_AGE_DAYS,
) -> tuple[bool, list[str]]:
    """Full compliance check for GCS staging configuration.

    Returns (is_compliant, list_of_messages).
    """
    messages: list[str] = []
    rule_ok, rule_msg = verify_lifecycle_rule(policy_data, required_age_days)
    messages.append(rule_msg)

    buf_ok, buf_msg = verify_staging_buffer_size(buffer_bytes, max_mb)
    messages.append(buf_msg)

    return (rule_ok and buf_ok), messages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GCS staging buffer and lifecycle guard.")
    parser.add_argument("--policy-file", help="Path to lifecycle policy JSON file")
    parser.add_argument("--buffer-mb", type=float, default=0.0, help="Current buffer size in MB")
    args = parser.parse_args(argv)

    if args.policy_file:
        policy_path = Path(args.policy_file)
        if not policy_path.exists():
            logger.error("Policy file not found: %s", policy_path)
            return 1
        with open(policy_path, "r", encoding="utf-8") as f:
            policy_data = json.load(f)
    else:
        logger.info("Using standard GCS staging lifecycle policy template.")
        policy_data = STANDARD_GCS_LIFECYCLE_POLICY

    buffer_bytes = int(args.buffer_mb * 1024 * 1024)
    is_compliant, msgs = verify_gcs_staging_config(policy_data, buffer_bytes)

    for msg in msgs:
        if is_compliant:
            logger.info("CHECK: %s", msg)
        else:
            logger.error("CHECK: %s", msg)

    if is_compliant:
        logger.info("GCS staging lifecycle and buffer guards passed.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
