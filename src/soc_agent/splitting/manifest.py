"""Fold manifest model, generation, import and export.

Implements R12.3 & R03.1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict

from soc_agent.splitting.leakage import _infer_leakage_group_by, verify_no_group_leakage
from soc_agent.splitting.splitter import _resolve_group_series


class FoldSummary(BaseModel):
    """Per-fold metadata summary."""

    model_config = ConfigDict(frozen=True)

    fold_id: int
    n_train_samples: int
    n_val_samples: int
    n_train_groups: int
    n_val_groups: int
    val_class_distribution: dict[str, int]


class FoldManifest(BaseModel):
    """Manifest describing a stratified group K-Fold split."""

    model_config = ConfigDict(frozen=True)

    n_splits: int
    group_by: str
    target_col: str
    seed: int
    total_samples: int
    total_groups: int
    folds: list[FoldSummary]
    group_to_fold: dict[str, int]


def build_fold_manifest(
    df: pd.DataFrame,
    fold_col: str = "fold",
    group_by: Optional[str] = None,
    target_col: str = "label_tactic",
    seed: int = 42,
) -> FoldManifest:
    """Build a :class:`FoldManifest` from a DataFrame with a ``fold`` column.

    Runs zero-leakage verification as part of manifest generation.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")
    if fold_col not in df.columns:
        raise KeyError(f"DataFrame is missing fold column '{fold_col}'")
    if target_col not in df.columns:
        raise KeyError(f"DataFrame is missing target column '{target_col}'")

    resolved_group_by = _infer_leakage_group_by(df, group_by)
    verify_no_group_leakage(df, fold_col=fold_col, group_by=resolved_group_by)

    groups = _resolve_group_series(df, resolved_group_by)
    fold_series = df[fold_col]
    n_splits = int(fold_series.max()) + 1
    total_samples = len(df)
    total_groups = int(groups.nunique())

    folds: list[FoldSummary] = []
    for fold_id in range(n_splits):
        train_df = df[fold_series != fold_id]
        val_df = df[fold_series == fold_id]

        val_class_distribution = (
            val_df[target_col].value_counts().sort_index().to_dict()
            if not val_df.empty
            else {}
        )
        val_class_distribution = {
            str(k): int(v) for k, v in val_class_distribution.items()
        }

        folds.append(
            FoldSummary(
                fold_id=fold_id,
                n_train_samples=int(len(train_df)),
                n_val_samples=int(len(val_df)),
                n_train_groups=int(train_df.groupby(groups).ngroups),
                n_val_groups=int(val_df.groupby(groups).ngroups),
                val_class_distribution=val_class_distribution,
            )
        )

    group_to_fold = (
        df.groupby(groups, sort=False)[fold_col].first().astype(int).to_dict()
    )
    group_to_fold = {str(k): int(v) for k, v in group_to_fold.items()}

    return FoldManifest(
        n_splits=n_splits,
        group_by=resolved_group_by,
        target_col=target_col,
        seed=seed,
        total_samples=total_samples,
        total_groups=total_groups,
        folds=folds,
        group_to_fold=group_to_fold,
    )


def export_manifest(manifest: FoldManifest, output_path: str | Path) -> None:
    """Serialize a manifest to pretty UTF-8 JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        manifest.model_dump(),
        indent=2,
        ensure_ascii=False,
    )
    path.write_text(payload + "\n", encoding="utf-8")


def load_manifest(path: str | Path) -> FoldManifest:
    """Load a :class:`FoldManifest` from a JSON file."""
    text = Path(path).read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(text)
    return FoldManifest.model_validate(data)
