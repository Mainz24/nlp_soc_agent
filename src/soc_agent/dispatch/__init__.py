"""Public API for Kaggle GPU Dispatch & Budget Ledger package (R18, R08)."""

from __future__ import annotations

from soc_agent.dispatch.budget import (
    DEFAULT_LEDGER_PATH,
    MAX_GPU_BUDGET_HOURS,
    MODEL_TO_TASK_MAP,
    PER_FOLD_QUOTAS,
    PLANNED_QUOTAS,
    VALID_FOLDS,
    GPUBudgetLedger,
    resolve_task_and_quota,
    validate_fold,
)
from soc_agent.dispatch.dispatcher import (
    BudgetExceededError,
    DatasetStagingError,
    DispatchError,
    DispatchResult,
    KaggleDispatcher,
    PreflightGateError,
    dispatch_job,
)
from soc_agent.dispatch.kernel_builder import (
    DEFAULT_DATASET_SOURCES,
    DEFAULT_KAGGLE_USERNAME,
    MODEL_PRETRAINED_MAP,
    KernelBuilder,
    _build_embedded_soc_agent_payload,
    normalize_kernel_slug,
)

__all__ = [
    "KaggleDispatcher",
    "GPUBudgetLedger",
    "KernelBuilder",
    "dispatch_job",
    "DispatchResult",
    "DispatchError",
    "PreflightGateError",
    "BudgetExceededError",
    "DatasetStagingError",
    "MAX_GPU_BUDGET_HOURS",
    "DEFAULT_LEDGER_PATH",
    "PLANNED_QUOTAS",
    "PER_FOLD_QUOTAS",
    "VALID_FOLDS",
    "MODEL_TO_TASK_MAP",
    "resolve_task_and_quota",
    "validate_fold",
    "DEFAULT_DATASET_SOURCES",
    "DEFAULT_KAGGLE_USERNAME",
    "MODEL_PRETRAINED_MAP",
    "normalize_kernel_slug",
    "_build_embedded_soc_agent_payload",
]
