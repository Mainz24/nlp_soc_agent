"""Kaggle GPU Dispatch Facade & Pre-Flight Gatekeeper Enforcement (R18.2, R18.4, R08, R04.1).

Orchestrates the 5-step dispatch pipeline:
1. Pre-flight Gate (`.preflight_passed` verification via R17 stamp module)
2. GPU Budget Gate (`GPUBudgetLedger` 22.0-hour cap verification)
3. Dataset Staging Bridge verification (`KaggleDatasetSource` & dataset slugs)
4. Kernel artifact generation (`KernelBuilder` -> `kernel-metadata.json` + `main.py`)
5. Remote kernel push (`kaggle kernels push -p <dir>`) or local `--dry-run`
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from soc_agent.data.kaggle_source import KaggleDatasetSource
from soc_agent.dispatch.budget import (
    DEFAULT_LEDGER_PATH,
    GPUBudgetLedger,
    resolve_task_and_quota,
    validate_fold,
)
from soc_agent.dispatch.kernel_builder import (
    DEFAULT_DATASET_SOURCES,
    DEFAULT_KAGGLE_USERNAME,
    KernelBuilder,
    _extract_base_model_and_fold,
    normalize_kernel_slug,
)
from soc_agent.preflight.stamp import DEFAULT_STAMP_PATH, verify_preflight_stamp

logger = logging.getLogger("soc_agent.dispatch.dispatcher")

_real_subprocess_run = subprocess.run


def _resolve_git_head_sha(repo_root: Optional[str | Path] = None) -> Optional[str]:
    """Resolve current git HEAD SHA using unmocked subprocess runner."""
    cwd = str(repo_root) if repo_root is not None else None
    try:
        res = _real_subprocess_run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return None


class DispatchError(RuntimeError):
    """Base exception for cloud GPU dispatch failures."""


class PreflightGateError(DispatchError):
    """Raised when the `.preflight_passed` gatekeeper stamp is missing, stale, or invalid."""


class BudgetExceededError(DispatchError):
    """Raised when a dispatch request would exceed the 22.0-hour GPU budget cap."""


class DatasetStagingError(DispatchError):
    """Raised when Kaggle dataset sources or staging bridge checks fail."""


@dataclass
class DispatchResult:
    """Structured result of a `KaggleDispatcher.dispatch` invocation."""

    status: str
    model: str
    task_name: str
    compute: str
    kernel_id: str
    requested_hours: float
    used_hours: float
    remaining_hours: float
    kernel_dir: Path
    metadata_path: Path
    script_path: Path
    dry_run: bool
    dataset_sources: list[str] = field(default_factory=list)
    push_stdout: str = ""
    fold: Optional[int | str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert dispatch result into a JSON-serializable dictionary."""
        return {
            "status": self.status,
            "model": self.model,
            "task_name": self.task_name,
            "compute": self.compute,
            "kernel_id": self.kernel_id,
            "requested_hours": self.requested_hours,
            "used_hours": self.used_hours,
            "remaining_hours": self.remaining_hours,
            "kernel_dir": str(self.kernel_dir),
            "metadata_path": str(self.metadata_path),
            "script_path": str(self.script_path),
            "dry_run": self.dry_run,
            "dataset_sources": list(self.dataset_sources),
            "push_stdout": self.push_stdout,
            "fold": self.fold,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def keys(self) -> Any:
        return self.to_dict().keys()


class KaggleDispatcher:
    """Facade enforcing Pre-flight Gate, GPU Budget Gate, and Kaggle Kernel Dispatch."""

    def __init__(
        self,
        stamp_path: str | Path = DEFAULT_STAMP_PATH,
        ledger_path: str | Path = DEFAULT_LEDGER_PATH,
        output_dir: str | Path = "outputs/kaggle",
        username: str = DEFAULT_KAGGLE_USERNAME,
        dataset_sources: Optional[list[str]] = None,
        budget_ledger: Optional[GPUBudgetLedger] = None,
        kernel_builder: Optional[KernelBuilder] = None,
        repo_root: Optional[str | Path] = None,
        expected_sha: Optional[str] = None,
    ) -> None:
        self.stamp_path = Path(stamp_path)
        self.output_dir = Path(output_dir)
        self.repo_root = Path(repo_root) if repo_root is not None else None
        self.expected_sha = expected_sha

        self.budget_ledger = budget_ledger or GPUBudgetLedger(ledger_path=ledger_path)
        self.kernel_builder = kernel_builder or KernelBuilder(
            username=username,
            output_dir=self.output_dir,
            dataset_sources=dataset_sources,
            repo_root=self.repo_root,
        )

    def check_preflight_gate(self) -> None:
        """Step 1: Verify `.preflight_passed` exists, is <24h old, and matches HEAD SHA."""
        resolved_sha = (
            self.expected_sha
            if self.expected_sha is not None
            else _resolve_git_head_sha(self.repo_root)
        )
        ok, reason = verify_preflight_stamp(
            stamp_path=self.stamp_path,
            max_age_hours=24.0,
            expected_sha=resolved_sha,
            repo_root=self.repo_root,
        )
        if not ok:
            raise PreflightGateError(
                "Pre-flight verification required. Run `make preflight` before cloud dispatch "
                f"(reason: {reason})"
            )

    def check_budget_gate(
        self,
        task_or_model: str,
        requested_hours: Optional[float] = None,
        fold: Optional[int | str] = None,
    ) -> tuple[str, float]:
        """Step 2: Verify the requested run fits within the 22.0-hour GPU budget cap."""
        canonical_task, hours = resolve_task_and_quota(
            task_or_model,
            requested_hours,
            fold=fold,
        )
        can_run, reason = self.budget_ledger.can_dispatch(
            canonical_task,
            hours,
            fold=fold,
        )
        if not can_run:
            raise BudgetExceededError(reason)
        return canonical_task, hours

    def verify_dataset_staging(
        self,
        dataset_sources: Optional[list[str]] = None,
        staging_dir: str | Path = "data/staging",
    ) -> dict[str, Any]:
        """Step 3: Validate Kaggle dataset source slugs and local staging bridge readiness."""
        sources = (
            list(dataset_sources)
            if dataset_sources is not None
            else list(self.kernel_builder.dataset_sources)
        )
        if not sources:
            raise DatasetStagingError("No Kaggle dataset_sources configured for dispatch")

        checked_sources: list[dict[str, Any]] = []
        for slug in sources:
            if not isinstance(slug, str) or "/" not in slug:
                raise DatasetStagingError(
                    f"Invalid Kaggle dataset slug '{slug}'; expected '<owner>/<dataset>'"
                )
            owner, ds_name = slug.split("/", 1)
            if not owner.strip() or not ds_name.strip():
                raise DatasetStagingError(
                    f"Malformed Kaggle dataset slug '{slug}'; owner and dataset must be non-empty"
                )
            ds_source = KaggleDatasetSource(
                dataset_name=ds_name,
                staging_dir=staging_dir,
            )
            checked_sources.append(
                {
                    "slug": slug,
                    "dataset_name": ds_name,
                    "kaggle_mounted": ds_source.is_kaggle_mounted(),
                    "fallback_path": str(ds_source.resolve_path("tactics_v1.parquet", must_exist=False)),
                }
            )

        return {
            "verified": True,
            "sources": checked_sources,
        }

    def dispatch(
        self,
        model: str = "smoke",
        compute: str = "kaggle",
        budget_hours: Optional[float] = None,
        dry_run: bool = False,
        output_dir: Optional[str | Path] = None,
        fold: Optional[int | str] = None,
        all_folds: bool = False,
        min_rows: Optional[int] = None,
    ) -> DispatchResult:
        """Execute the 5-step dispatch workflow."""
        if compute not in ("kaggle", "colab"):
            raise ValueError(f"Unsupported compute provider '{compute}'; expected 'kaggle' or 'colab'")

        if all_folds:
            if fold is not None and str(fold).strip().lower() != "all":
                raise ValueError("Cannot combine all_folds=True with an explicit numeric fold.")
            fold = "all"

        validated_fold = validate_fold(fold)
        base_model, resolved_fold = _extract_base_model_and_fold(model, fold=validated_fold)

        # Step 1: Pre-flight Gate (R18.2)
        self.check_preflight_gate()

        # Step 2: GPU Budget Gate (R18.1, R20.5)
        canonical_task, hours = self.check_budget_gate(
            base_model,
            budget_hours,
            fold=resolved_fold,
        )

        # Step 3: Dataset Staging Bridge check (R08)
        staging_info = self.verify_dataset_staging()

        # Step 4: Build Kernel Metadata & Entrypoint Script (R18.3, R04.1)
        base_target_dir = Path(output_dir) if output_dir is not None else self.output_dir
        if resolved_fold is not None:
            fold_slug = normalize_kernel_slug(base_model, fold=resolved_fold)
            target_dir = (
                base_target_dir
                if base_target_dir.name == fold_slug
                else base_target_dir / fold_slug
            )
        else:
            target_dir = base_target_dir

        build_info = self.kernel_builder.build(
            model_or_task=base_model,
            output_dir=target_dir,
            compute=compute,
            fold=resolved_fold,
            min_rows=min_rows,
        )

        # Step 5: Push to Kaggle or stop on dry-run (R18.4)
        push_stdout = ""
        if dry_run:
            status = "dry_run"
            logger.info(
                "[DRY-RUN] Verified preflight stamp, budget (%.2fh requested, %.2fh remaining), "
                "and generated kernel assets at %s",
                hours,
                self.budget_ledger.remaining_hours,
                build_info["kernel_dir"],
            )
        else:
            cmd = ["kaggle", "kernels", "push", "-p", str(build_info["kernel_dir"])]
            logger.info("Executing Kaggle push: %s", " ".join(cmd))
            if "KAGGLE_CONFIG_DIR" not in os.environ:
                kaggle_cfg_dir = Path(tempfile.gettempdir()) / "kaggle"
                os.environ["KAGGLE_CONFIG_DIR"] = str(kaggle_cfg_dir)
                kaggle_cfg_dir.mkdir(parents=True, exist_ok=True)
            try:
                from dotenv import load_dotenv

                load_dotenv(override=False)
            except Exception:
                pass
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                err_msg = (proc.stderr or proc.stdout or "unknown error").strip()
                raise DispatchError(
                    f"kaggle kernels push failed (exit={proc.returncode}): {err_msg}"
                )
            push_stdout = (proc.stdout or "").strip()
            self.budget_ledger.record_usage(
                task_name=canonical_task,
                kernel_id=build_info["kernel_id"],
                actual_hours=hours,
                status="dispatched",
                fold=resolved_fold,
            )
            status = "dispatched"

        return DispatchResult(
            status=status,
            model=model,
            task_name=canonical_task,
            compute=compute,
            kernel_id=build_info["kernel_id"],
            requested_hours=hours,
            used_hours=self.budget_ledger.used_hours,
            remaining_hours=self.budget_ledger.remaining_hours,
            kernel_dir=build_info["kernel_dir"],
            metadata_path=build_info["metadata_path"],
            script_path=build_info["script_path"],
            dry_run=dry_run,
            dataset_sources=[s["slug"] for s in staging_info["sources"]],
            push_stdout=push_stdout,
            fold=resolved_fold,
        )


def dispatch_job(
    model: str = "smoke",
    compute: str = "kaggle",
    budget_hours: Optional[float] = None,
    dry_run: bool = False,
    stamp_path: str | Path = DEFAULT_STAMP_PATH,
    ledger_path: str | Path = DEFAULT_LEDGER_PATH,
    output_dir: str | Path = "outputs/kaggle",
    username: str = DEFAULT_KAGGLE_USERNAME,
    dataset_sources: Optional[list[str]] = None,
    repo_root: Optional[str | Path] = None,
    fold: Optional[int | str] = None,
    all_folds: bool = False,
    min_rows: Optional[int] = None,
) -> DispatchResult:
    """Convenience entry point to dispatch a training job to Kaggle/Colab GPU."""
    dispatcher = KaggleDispatcher(
        stamp_path=stamp_path,
        ledger_path=ledger_path,
        output_dir=output_dir,
        username=username,
        dataset_sources=dataset_sources or list(DEFAULT_DATASET_SOURCES),
        repo_root=repo_root,
    )
    return dispatcher.dispatch(
        model=model,
        compute=compute,
        budget_hours=budget_hours,
        dry_run=dry_run,
        output_dir=output_dir,
        fold=fold,
        all_folds=all_folds,
        min_rows=min_rows,
    )
