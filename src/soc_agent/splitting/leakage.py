"""Zero group-leakage verification for fold assignments.

Implements R12.2 and R03.1.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from soc_agent.splitting.splitter import (
    MIN_RECOMMENDED_HOSTS,
    _fill_unknown,
    _resolve_group_series,
)


class GroupLeakageError(ValueError):
    """Raised when at least one group appears in both train and validation folds."""

    def __init__(self, fold_id: int, leaked_groups: list[str]) -> None:
        self.fold_id = fold_id
        self.leaked_groups = leaked_groups
        super().__init__(
            f"Group leakage detected in fold {fold_id}: "
            f"{len(leaked_groups)} group(s) appear in both train and validation: "
            f"{leaked_groups[:10]}{'...' if len(leaked_groups) > 10 else ''}"
        )


def _infer_leakage_group_by(df: pd.DataFrame, group_by: Optional[str]) -> str:
    """Resolve active grouping key when ``group_by`` is None or ``'auto'``."""
    if group_by is not None and group_by != "auto":
        return "recording_id" if group_by == "recording" else group_by

    attr_group = df.attrs.get("effective_group_by")
    if isinstance(attr_group, str) and attr_group:
        return attr_group

    if "recording_id" in df.columns:
        n_rec = int(_fill_unknown(df["recording_id"]).nunique())
        n_hosts = int(_fill_unknown(df["host"]).nunique()) if "host" in df.columns else 0
        if n_hosts < MIN_RECOMMENDED_HOSTS and n_rec >= 2:
            return "recording_id"
    return "host"


def verify_no_group_leakage(
    df: pd.DataFrame,
    fold_col: str = "fold",
    group_by: Optional[str] = None,
) -> bool:
    """Verify that no group leaks between train and validation for any fold.

    When ``group_by`` is ``None`` or ``'auto'``, uses the ``effective_group_by``
    recorded by :func:`assign_folds` (or ``recording_id`` when unique hosts < 15,
    otherwise ``host``).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")
    if fold_col not in df.columns:
        raise KeyError(f"DataFrame is missing fold column '{fold_col}'")

    resolved_group_by = _infer_leakage_group_by(df, group_by)
    groups = _resolve_group_series(df, resolved_group_by)
    fold_series = df[fold_col]
    n_splits = int(fold_series.max()) + 1

    for fold_id in range(n_splits):
        train_mask = fold_series != fold_id
        val_mask = fold_series == fold_id

        train_groups = set(groups[train_mask].unique())
        val_groups = set(groups[val_mask].unique())

        leaked = sorted(train_groups & val_groups)
        if leaked:
            raise GroupLeakageError(fold_id=fold_id, leaked_groups=leaked)

    return True
