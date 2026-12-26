"""Stratified group K-Fold splitting logic for events_v1_labeled.

Implements R12.1, R12.4, and R03.1:
- ``StratifiedGroupKFold(n_splits=3)`` grouped by ``host``.
- Automatic fallback to ``recording_id`` (never ``ProcessGuid``) when unique hosts
  are insufficient (e.g. ``< 15`` or missing target classes in train folds) and
  ``recording_id`` is available.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

logger = logging.getLogger("soc_agent.splitting.splitter")

MIN_RECOMMENDED_HOSTS = 15

_SUPPORTED_GROUP_BY = frozenset(
    {
        "auto",
        "host",
        "recording",
        "recording_id",
        "session",
        "session_id",
        "composite",
        "host_session",
    }
)


def _fill_unknown(series: pd.Series[Any]) -> pd.Series[str]:
    """Return a string series with NaN/None values replaced by ``__unknown__``."""
    return series.fillna("__unknown__").astype(str)


def _resolve_group_series(df: pd.DataFrame, group_by: str) -> pd.Series[str]:
    """Resolve the requested grouping strategy to a string group id series."""
    if group_by == "host":
        if "host" not in df.columns:
            raise KeyError("DataFrame is missing required column 'host'")
        return _fill_unknown(df["host"])
    if group_by in ("recording", "recording_id"):
        if "recording_id" not in df.columns:
            raise KeyError("DataFrame is missing required column 'recording_id'")
        return _fill_unknown(df["recording_id"])
    if group_by in ("session", "session_id"):
        if "session_id" not in df.columns:
            raise KeyError("DataFrame is missing required column 'session_id'")
        return _fill_unknown(df["session_id"])
    if group_by in ("composite", "host_session"):
        if "host" not in df.columns:
            raise KeyError("DataFrame is missing required column 'host'")
        if "session_id" not in df.columns:
            raise KeyError("DataFrame is missing required column 'session_id'")
        host = _fill_unknown(df["host"])
        session = _fill_unknown(df["session_id"])
        return host + "::" + session
    raise ValueError(
        f"Unsupported group_by strategy: {group_by!r}. "
        f"Supported values: {sorted(_SUPPORTED_GROUP_BY)}"
    )


def _validate_target(df: pd.DataFrame, target_col: str) -> pd.Series[str]:
    """Validate the target column and return it as a string series."""
    if target_col not in df.columns:
        raise KeyError(f"DataFrame is missing target column '{target_col}'")
    target = df[target_col]
    if target.isna().any():
        n_missing = int(target.isna().sum())
        raise ValueError(
            f"Target column '{target_col}' contains {n_missing} NaN/None value(s). "
            "Please impute or drop missing targets before splitting."
        )
    return target.astype(str)


def _warn_rare_classes(
    groups: pd.Series[str],
    target: pd.Series[str],
    n_splits: int,
) -> None:
    """Log a warning for classes represented in fewer than ``n_splits`` groups."""
    frame = pd.DataFrame({"group": groups, "target": target})
    class_group_counts = frame.groupby("target")["group"].nunique()
    rare = class_group_counts[class_group_counts < n_splits]
    if not rare.empty:
        for cls_name, n_groups in rare.items():
            logger.warning(
                "Rare class '%s' is present in only %d group(s) (< n_splits=%d). "
                "StratifiedGroupKFold may not place this class in every fold.",
                cls_name,
                n_groups,
                n_splits,
            )


def _count_missing_train_classes(
    df: pd.DataFrame,
    target: pd.Series[str],
    groups: pd.Series[str],
    n_splits: int,
    seed: int,
    shuffle: bool,
) -> int:
    """Count total (fold, class) misses across train splits for a candidate grouping."""
    if int(groups.nunique()) < n_splits:
        return 10**6
    all_classes = set(target.unique())
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=seed if shuffle else None,
    )
    misses = 0
    for train_idx, val_idx in splitter.split(df, y=target, groups=groups):
        if len(val_idx) == 0:
            misses += len(all_classes)
        train_classes = set(target.iloc[train_idx].unique())
        misses += len(all_classes - train_classes)
    return misses


def resolve_effective_group_by(
    df: pd.DataFrame,
    n_splits: int = 3,
    group_by: str = "host",
    target_col: str = "label_tactic",
    min_hosts: int = MIN_RECOMMENDED_HOSTS,
    seed: int = 42,
    shuffle: bool = True,
) -> str:
    """Determine effective grouping key (``host`` vs fallback ``recording_id``) per R03.1.

    Falls back from ``host``/``auto`` to ``recording_id`` (never ``ProcessGuid``) when:
      1. ``recording_id`` is present in ``df`` with at least ``n_splits`` unique recordings, AND
      2. Either unique ``host`` count is ``< max(min_hosts, n_splits)`` or grouping by ``host``
         leaves target classes missing from train splits that ``recording_id`` covers better.
    """
    if group_by not in _SUPPORTED_GROUP_BY:
        raise ValueError(
            f"Unsupported group_by strategy: {group_by!r}. "
            f"Supported values: {sorted(_SUPPORTED_GROUP_BY)}"
        )

    if group_by not in ("host", "auto"):
        return "recording_id" if group_by == "recording" else group_by

    has_host = "host" in df.columns
    has_recording = "recording_id" in df.columns

    if not has_recording:
        return "host"

    rec_series = _fill_unknown(df["recording_id"])
    n_recordings = int(rec_series.nunique())
    if n_recordings < n_splits:
        return "host" if has_host else "recording_id"

    if not has_host:
        return "recording_id"

    host_series = _fill_unknown(df["host"])
    n_hosts = int(host_series.nunique())
    threshold = max(min_hosts, n_splits)

    if n_hosts < threshold:
        if n_recordings > n_hosts or n_hosts < n_splits:
            logger.info(
                "Unique hosts (%d) < %d; falling back to 'recording_id' grouping (%d recordings).",
                n_hosts,
                threshold,
                n_recordings,
            )
            return "recording_id"

    if target_col in df.columns and not df[target_col].isna().any() and len(df) > 0:
        target = df[target_col].astype(str)
        host_misses = _count_missing_train_classes(
            df, target, host_series, n_splits=n_splits, seed=seed, shuffle=shuffle
        )
        if host_misses > 0:
            rec_misses = _count_missing_train_classes(
                df, target, rec_series, n_splits=n_splits, seed=seed, shuffle=shuffle
            )
            if rec_misses < host_misses:
                logger.info(
                    "Host grouping had %d missing train class(es) across folds (vs %d by recording_id); "
                    "falling back to 'recording_id' grouping.",
                    host_misses,
                    rec_misses,
                )
                return "recording_id"

    return "host"


class GroupKFoldSplitter:
    """Deterministic stratified group K-Fold splitter.

    Wraps ``sklearn.model_selection.StratifiedGroupKFold`` with support for
    ``host``, ``recording_id``, ``auto``, ``session``, and ``composite`` keys.
    """

    def __init__(
        self,
        n_splits: int = 3,
        group_by: str = "host",
        target_col: str = "label_tactic",
        seed: int = 42,
        shuffle: bool = True,
        min_hosts: int = MIN_RECOMMENDED_HOSTS,
    ) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}")
        if group_by not in _SUPPORTED_GROUP_BY:
            raise ValueError(
                f"Unsupported group_by strategy: {group_by!r}. "
                f"Supported values: {sorted(_SUPPORTED_GROUP_BY)}"
            )
        self.n_splits = n_splits
        self.group_by = group_by
        self.target_col = target_col
        self.seed = seed
        self.shuffle = shuffle
        self.min_hosts = min_hosts
        self.effective_group_by: str = group_by

    def split(self, df: pd.DataFrame) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_indices, val_indices)`` for each fold."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")
        if len(df) == 0:
            raise ValueError("Cannot split an empty DataFrame")

        target = _validate_target(df, self.target_col)
        effective = resolve_effective_group_by(
            df,
            n_splits=self.n_splits,
            group_by=self.group_by,
            target_col=self.target_col,
            min_hosts=self.min_hosts,
            seed=self.seed,
            shuffle=self.shuffle,
        )
        self.effective_group_by = effective
        groups = _resolve_group_series(df, effective)

        n_groups = int(groups.nunique())
        if n_groups < self.n_splits:
            raise ValueError(
                f"Number of groups ({n_groups}) must be >= n_splits ({self.n_splits})"
            )

        _warn_rare_classes(groups, target, self.n_splits)

        splitter = StratifiedGroupKFold(
            n_splits=self.n_splits,
            shuffle=self.shuffle,
            random_state=self.seed if self.shuffle else None,
        )
        return cast(
            Iterator[tuple[np.ndarray, np.ndarray]],
            splitter.split(df, y=target, groups=groups),
        )


def assign_folds(
    df: pd.DataFrame,
    n_splits: int = 3,
    group_by: str = "host",
    target_col: str = "label_tactic",
    seed: int = 42,
    shuffle: bool = True,
    min_hosts: int = MIN_RECOMMENDED_HOSTS,
) -> pd.DataFrame:
    """Return a copy of ``df`` with an integer ``fold`` column (0 .. n_splits - 1).

    Records the resolved grouping strategy in ``result.attrs['effective_group_by']``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")

    splitter = GroupKFoldSplitter(
        n_splits=n_splits,
        group_by=group_by,
        target_col=target_col,
        seed=seed,
        shuffle=shuffle,
        min_hosts=min_hosts,
    )

    fold_values = np.full(len(df), -1, dtype=int)
    for fold_idx, (_train_idx, val_idx) in enumerate(splitter.split(df)):
        fold_values[val_idx] = fold_idx

    if np.any(fold_values < 0):
        unassigned = int(np.sum(fold_values < 0))
        raise RuntimeError(
            f"{unassigned} row(s) were not assigned to any validation fold. "
            "This should never happen with GroupKFoldSplitter."
        )

    result = df.copy()
    _fill_group_columns(result, splitter.effective_group_by)
    result["fold"] = fold_values
    result.attrs["effective_group_by"] = splitter.effective_group_by
    return result


def _fill_group_columns(df: pd.DataFrame, group_by: str) -> None:
    """Replace NaN/None values in the grouping columns used by ``group_by``."""
    if group_by == "host" and "host" in df.columns:
        df["host"] = _fill_unknown(df["host"])
    elif group_by in ("recording", "recording_id") and "recording_id" in df.columns:
        df["recording_id"] = _fill_unknown(df["recording_id"])
    elif group_by in ("session", "session_id") and "session_id" in df.columns:
        df["session_id"] = _fill_unknown(df["session_id"])
    elif group_by in ("composite", "host_session"):
        if "host" in df.columns:
            df["host"] = _fill_unknown(df["host"])
        if "session_id" in df.columns:
            df["session_id"] = _fill_unknown(df["session_id"])
