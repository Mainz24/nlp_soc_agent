"""GPU Budget Ledger for Phase D Cloud Training (R18.1, R04.1).

Enforces the strict 22.0-hour GPU budget cap across Kaggle / Colab runs and persists
usage records to `gpu_budget.json`. Supports per-fold (`0..4`) and `--all-folds` (`"all"`).
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("soc_agent.dispatch.budget")

MAX_GPU_BUDGET_HOURS: float = 22.0
DEFAULT_LEDGER_PATH: str = "outputs/gpu_budget.json"
VALID_FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)

PLANNED_QUOTAS: dict[str, float] = {
    "T15_smoke": 0.5,
    "T17_minilm": 3.0,
    "T18_secbert": 6.0,
    "T19_hierarchical_secbert": 9.0,
    "reserve": 3.5,
}

PER_FOLD_QUOTAS: dict[str, float] = {
    "minilm": 0.6,
    "T17_minilm": 0.6,
    "secbert": 1.2,
    "T18_secbert": 1.2,
    "hierarchical_secbert": 1.8,
    "T19_hierarchical_secbert": 1.8,
    "cascade_secbert": 0.67,
    "T23_cascade_secbert": 0.67,
}

_EXTRA_TASK_QUOTAS: dict[str, float] = {
    "T23_cascade_secbert": 2.0,
}

MODEL_TO_TASK_MAP: dict[str, str] = {
    "smoke": "T15_smoke",
    "T15_smoke": "T15_smoke",
    "minilm": "T17_minilm",
    "T17_minilm": "T17_minilm",
    "secbert": "T18_secbert",
    "T18_secbert": "T18_secbert",
    "hierarchical_secbert": "T19_hierarchical_secbert",
    "T19_hierarchical_secbert": "T19_hierarchical_secbert",
    "cascade_secbert": "T23_cascade_secbert",
    "T23_cascade_secbert": "T23_cascade_secbert",
    "reserve": "reserve",
}

_FOLD_TASK_RE = re.compile(
    r"^(?:t\d+[-_])?([a-z0-9_]+?)[-_]fold[-_]?([0-4])$",
    re.IGNORECASE,
)
_ALL_FOLDS_TASK_RE = re.compile(
    r"^(?:t\d+[-_])?([a-z0-9_-]+?)[-_]all[-_]?folds$",
    re.IGNORECASE,
)


def validate_fold(fold: Optional[int | str]) -> Optional[int | str]:
    """Validate that ``fold`` is None, an integer in ``[0..4]``, or ``'all'``."""
    if fold is None:
        return None
    if isinstance(fold, str):
        cleaned = fold.strip().lower()
        if cleaned == "all":
            return "all"
        raise ValueError(
            f"Invalid fold '{fold}'; expected integer in [0, 1, 2, 3, 4] or 'all'"
        )
    if isinstance(fold, bool) or not isinstance(fold, int) or fold not in VALID_FOLDS:
        raise ValueError(
            f"Invalid fold '{fold}'; expected integer in [0, 1, 2, 3, 4] or 'all'"
        )
    return fold


def _normalize_base_model_key(raw: str) -> str:
    base = raw.strip().lower()
    if base.startswith("soc-agent-"):
        base = base[len("soc-agent-") :]
    for prefix in (
        "t15_",
        "t17_",
        "t18_",
        "t19_",
        "t23_",
        "t15-",
        "t17-",
        "t18-",
        "t19-",
        "t23-",
    ):
        if base.startswith(prefix):
            base = base[len(prefix) :]
    return base.replace("-", "_")


def resolve_task_and_quota(
    task_or_model: str,
    requested_hours: Optional[float] = None,
    fold: Optional[int | str] = None,
) -> tuple[str, float]:
    """Resolve a model alias or task name into its canonical task name and GPU hour quota."""
    resolved_fold = validate_fold(fold)
    cleaned = task_or_model.strip()

    if resolved_fold == "all":
        all_match = _ALL_FOLDS_TASK_RE.match(cleaned)
        base_raw = all_match.group(1) if all_match else cleaned
        base_key = _normalize_base_model_key(base_raw)
        canonical_task = MODEL_TO_TASK_MAP.get(
            base_key,
            MODEL_TO_TASK_MAP.get(cleaned, f"{base_key.replace('_', '-')}-all-folds"),
        )
        hours = (
            float(requested_hours)
            if requested_hours is not None
            else float(
                PLANNED_QUOTAS.get(canonical_task, _EXTRA_TASK_QUOTAS.get(canonical_task, 0.5))
            )
        )
        return canonical_task, hours

    if isinstance(resolved_fold, int):
        match = _FOLD_TASK_RE.match(cleaned)
        base_raw = match.group(1) if match else cleaned
        base_model = _normalize_base_model_key(base_raw)
        canonical_task = f"{base_model.replace('_', '-')}-fold{resolved_fold}"
        default_quota = PER_FOLD_QUOTAS.get(
            base_model,
            round(PLANNED_QUOTAS.get(MODEL_TO_TASK_MAP.get(base_model, base_model), 2.5) / 5.0, 4),
        )
        hours = float(requested_hours) if requested_hours is not None else float(default_quota)
        return canonical_task, hours

    all_match = _ALL_FOLDS_TASK_RE.match(cleaned)
    if all_match:
        base_key = _normalize_base_model_key(all_match.group(1))
        canonical_task = MODEL_TO_TASK_MAP.get(
            base_key,
            f"{base_key.replace('_', '-')}-all-folds",
        )
        hours = (
            float(requested_hours)
            if requested_hours is not None
            else float(
                PLANNED_QUOTAS.get(canonical_task, _EXTRA_TASK_QUOTAS.get(canonical_task, 0.5))
            )
        )
        return canonical_task, hours

    fold_match = _FOLD_TASK_RE.match(cleaned)
    if fold_match:
        base_model = fold_match.group(1).lower().replace("-", "_")
        fold_idx = int(fold_match.group(2))
        canonical_task = f"{base_model.replace('_', '-')}-fold{fold_idx}"
        default_quota = PER_FOLD_QUOTAS.get(base_model, 0.6)
        hours = float(requested_hours) if requested_hours is not None else float(default_quota)
        return canonical_task, hours

    canonical_task = MODEL_TO_TASK_MAP.get(cleaned, cleaned)
    if requested_hours is not None:
        return canonical_task, float(requested_hours)
    quota = PLANNED_QUOTAS.get(canonical_task, _EXTRA_TASK_QUOTAS.get(canonical_task, 0.5))
    return canonical_task, float(quota)


class GPUBudgetLedger:
    """Persistent GPU budget ledger enforcing the 22.0-hour hard cap (R18.1)."""

    def __init__(
        self,
        ledger_path: str | Path = DEFAULT_LEDGER_PATH,
        total_budget_hours: float = MAX_GPU_BUDGET_HOURS,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.total_budget_hours = float(total_budget_hours)
        self.planned_quotas: dict[str, float] = dict(PLANNED_QUOTAS)
        self.entries: list[dict[str, Any]] = []

        if self.ledger_path.is_file() and self.ledger_path.stat().st_size > 0:
            self._load()
        elif (
            self.ledger_path == Path(DEFAULT_LEDGER_PATH)
            and Path("gpu_budget.json").is_file()
            and Path("gpu_budget.json").stat().st_size > 0
        ):
            raw = json.loads(Path("gpu_budget.json").read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if "total_budget_hours" in raw:
                    self.total_budget_hours = float(raw["total_budget_hours"])
                if isinstance(raw.get("planned_quotas"), dict):
                    self.planned_quotas = {
                        str(k): float(v) for k, v in raw["planned_quotas"].items()
                    }
                raw_entries = raw.get("entries", [])
                if isinstance(raw_entries, list):
                    self.entries = [dict(item) for item in raw_entries if isinstance(item, dict)]
            self.save()
        else:
            self.save()

    def _load(self) -> None:
        """Load existing ledger state from JSON file."""
        raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid GPU budget ledger format in {self.ledger_path}")

        if "total_budget_hours" in raw:
            self.total_budget_hours = float(raw["total_budget_hours"])
        if isinstance(raw.get("planned_quotas"), dict):
            self.planned_quotas = {
                str(k): float(v) for k, v in raw["planned_quotas"].items()
            }
        raw_entries = raw.get("entries", [])
        if isinstance(raw_entries, list):
            self.entries = [dict(item) for item in raw_entries if isinstance(item, dict)]

    @property
    def used_hours(self) -> float:
        """Total GPU hours spent across all recorded runs."""
        total = sum(
            float(entry.get("hours_spent", entry.get("actual_hours", 0.0)))
            for entry in self.entries
        )
        return round(total, 4)

    @property
    def remaining_hours(self) -> float:
        """Remaining GPU hours within the hard budget cap."""
        return max(0.0, round(self.total_budget_hours - self.used_hours, 4))

    def get_planned_quota(
        self,
        task_or_model: str,
        fold: Optional[int | str] = None,
    ) -> float:
        """Return the planned GPU hour quota for a given task or model alias."""
        if (
            fold is not None
            or _FOLD_TASK_RE.match(task_or_model.strip())
            or _ALL_FOLDS_TASK_RE.match(task_or_model.strip())
        ):
            return resolve_task_and_quota(task_or_model, fold=fold)[1]
        canonical_task = MODEL_TO_TASK_MAP.get(task_or_model, task_or_model)
        return float(self.planned_quotas.get(canonical_task, 0.5))

    def can_dispatch(
        self,
        task_name: str,
        requested_hours: Optional[float] = None,
        fold: Optional[int | str] = None,
    ) -> tuple[bool, str]:
        """Check if a run with `requested_hours` fits within the 22.0-hour GPU cap."""
        if self.ledger_path.is_file() and self.ledger_path.stat().st_size > 0:
            self._load()
        canonical_task, hours = resolve_task_and_quota(task_name, requested_hours, fold=fold)
        if hours < 0.0:
            return False, f"Requested GPU hours must be non-negative (got {hours})"

        projected = self.used_hours + hours
        if projected > self.total_budget_hours + 1e-9:
            return (
                False,
                f"GPU budget exceeded: requested {hours:.2f}h for '{canonical_task}' "
                f"but only {self.remaining_hours:.2f}h remaining of {self.total_budget_hours:.0f}h cap",
            )
        return True, "OK"

    def record_usage(
        self,
        task_name: str,
        kernel_id: str,
        actual_hours: float,
        status: str = "success",
        fold: Optional[int | str] = None,
    ) -> dict[str, Any]:
        """Record a completed or dispatched GPU run and persist the updated ledger."""
        if actual_hours < 0.0:
            raise ValueError(f"actual_hours must be non-negative, got {actual_hours}")
        resolved_fold = validate_fold(fold)
        if self.ledger_path.is_file() and self.ledger_path.stat().st_size > 0:
            self._load()

        if (
            resolved_fold is not None
            or _FOLD_TASK_RE.match(task_name.strip())
            or _ALL_FOLDS_TASK_RE.match(task_name.strip())
        ):
            canonical_task, _ = resolve_task_and_quota(task_name, fold=resolved_fold)
        else:
            canonical_task = MODEL_TO_TASK_MAP.get(task_name, task_name)
        hours_val = round(float(actual_hours), 4)
        entry: dict[str, Any] = {
            "task_name": canonical_task,
            "kernel_id": str(kernel_id),
            "actual_hours": hours_val,
            "hours_spent": hours_val,
            "status": str(status),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        if resolved_fold is not None:
            entry["fold"] = "all" if resolved_fold == "all" else int(resolved_fold)
        self.entries.append(entry)
        self.save()
        logger.info(
            "Recorded GPU usage: task=%s kernel=%s hours=%.2f remaining=%.2f",
            canonical_task,
            kernel_id,
            hours_val,
            self.remaining_hours,
        )
        return entry

    def record_run(
        self,
        task_name: str,
        kernel_id: str,
        hours_spent: float,
        status: str = "success",
        fold: Optional[int | str] = None,
    ) -> dict[str, Any]:
        """Alias for `record_usage` accepting `hours_spent` (R18.1)."""
        return self.record_usage(
            task_name=task_name,
            kernel_id=kernel_id,
            actual_hours=hours_spent,
            status=status,
            fold=fold,
        )

    def get_summary(self) -> dict[str, Any]:
        """Return a summary dictionary of GPU budget status and run history."""
        return {
            "total_budget_hours": round(self.total_budget_hours, 4),
            "used_hours": self.used_hours,
            "remaining_hours": self.remaining_hours,
            "planned_quotas": dict(self.planned_quotas),
            "runs_count": len(self.entries),
            "entries": list(self.entries),
        }

    def save(self) -> Path:
        """Persist the ledger state to `gpu_budget.json`."""
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(self.get_summary(), indent=2) + "\n"
        self.ledger_path.write_text(content, encoding="utf-8")
        root_ledger = Path("gpu_budget.json")
        if (
            self.ledger_path == Path(DEFAULT_LEDGER_PATH)
            and root_ledger.exists()
            and root_ledger.resolve() != self.ledger_path.resolve()
        ):
            try:
                root_ledger.write_text(content, encoding="utf-8")
            except OSError:
                pass
        return self.ledger_path
