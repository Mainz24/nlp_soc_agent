"""Tests for R12.2: zero group-leakage verification."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from soc_agent.splitting import assign_folds, verify_no_group_leakage
from soc_agent.splitting.leakage import GroupLeakageError


def _make_df(
    n_groups: int = 25,
    rows_per_group: int = 4,
    n_classes: int = 5,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for g in range(n_groups):
        host = f"host{g}"
        session_id = f"sess{g}"
        label_tactic = f"T{(g % n_classes) + 1:02d}"
        for r in range(rows_per_group):
            rows.append(
                {
                    "event_id": f"e{g}_{r}",
                    "host": host,
                    "session_id": session_id,
                    "label_tactic": label_tactic,
                }
            )
    return pd.DataFrame(rows)


def test_verify_no_leakage_after_assign_folds() -> None:
    df = _make_df()
    folded = assign_folds(df, n_splits=5, group_by="host", seed=42)
    assert verify_no_group_leakage(folded, fold_col="fold", group_by="host") is True


@pytest.mark.parametrize("group_by", ["host", "session", "composite"])
def test_verify_no_leakage_across_strategies(group_by: str) -> None:
    df = _make_df()
    folded = assign_folds(df, n_splits=5, group_by=group_by, seed=42)
    assert verify_no_group_leakage(folded, group_by=group_by) is True


def test_detects_artificial_leakage() -> None:
    df = _make_df()
    folded = assign_folds(df, n_splits=5, group_by="host", seed=42)

    # Create leakage by moving one row from fold 0 to fold 1.
    # Fold 0 is checked first, so the error is reported for fold 0.
    fold0_idx = folded.index[folded["fold"] == 0].tolist()[0]
    original_host = folded.at[fold0_idx, "host"]
    folded.at[fold0_idx, "fold"] = 1

    with pytest.raises(GroupLeakageError) as exc_info:
        verify_no_group_leakage(folded, group_by="host")
    assert exc_info.value.fold_id == 0
    assert original_host in exc_info.value.leaked_groups


def test_missing_fold_column_raises() -> None:
    df = _make_df()
    with pytest.raises(KeyError, match="fold"):
        verify_no_group_leakage(df, fold_col="fold")


def test_leakage_with_composite_group() -> None:
    df = _make_df(n_groups=20)
    folded = assign_folds(df, n_splits=5, group_by="composite", seed=42)
    # Inject leakage: swap fold for one row that is currently in fold 0.
    group_series = folded["host"] + "::" + folded["session_id"]
    fold0_idx = folded.index[folded["fold"] == 0].tolist()[0]
    first_group = group_series.at[fold0_idx]
    first_group_mask = group_series == first_group
    first_fold0_idx = folded.index[first_group_mask & (folded["fold"] == 0)].tolist()[0]
    folded.at[first_fold0_idx, "fold"] = 2

    with pytest.raises(GroupLeakageError) as exc_info:
        verify_no_group_leakage(folded, group_by="composite")
    assert first_group in exc_info.value.leaked_groups
    assert exc_info.value.fold_id == 0


def test_nan_group_replaced_before_verification() -> None:
    df = _make_df()
    df.loc[df["host"] == "host0", "host"] = np.nan
    folded = assign_folds(df, n_splits=5, group_by="host", seed=42)
    assert verify_no_group_leakage(folded, group_by="host") is True
    # The unknown group must itself not leak.
    unknown_fold = folded.loc[folded["host"] == "__unknown__", "fold"].iloc[0]
    assert isinstance(unknown_fold, (int, np.integer))
