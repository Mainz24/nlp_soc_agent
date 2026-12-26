"""Tests for R12.1: stratified group K-Fold splitting core."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from soc_agent.splitting import GroupKFoldSplitter, assign_folds
from soc_agent.splitting.leakage import GroupLeakageError, verify_no_group_leakage


def _make_df(
    n_groups: int = 25,
    rows_per_group: int = 4,
    n_classes: int = 5,
    seed: int = 1,
) -> pd.DataFrame:
    """Return a deterministic events_v1-like DataFrame with multiple groups/classes."""
    rng = np.random.default_rng(seed)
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
                    "other": rng.integers(0, 100),
                }
            )
    return pd.DataFrame(rows)


def test_splitter_basic_five_folds() -> None:
    df = _make_df()
    splitter = GroupKFoldSplitter(n_splits=5, group_by="host", seed=42)
    splits = list(splitter.split(df))

    assert len(splits) == 5
    all_val_indices: list[int] = []
    for train_idx, val_idx in splits:
        assert len(train_idx) + len(val_idx) == len(df)
        assert len(set(train_idx) & set(val_idx)) == 0
        all_val_indices.extend(val_idx.tolist())

    # Each row appears exactly once as validation.
    assert len(all_val_indices) == len(df)
    assert len(set(all_val_indices)) == len(df)


def test_assign_folds_adds_integer_fold_column() -> None:
    df = _make_df()
    original_cols = list(df.columns)
    folded = assign_folds(df, n_splits=5, group_by="host", seed=42)

    assert "fold" in folded.columns
    assert list(df.columns) == original_cols
    assert folded["fold"].dtype in (np.int64, int)
    assert set(folded["fold"].unique()) == {0, 1, 2, 3, 4}


def test_assign_folds_is_deterministic() -> None:
    df = _make_df()
    a = assign_folds(df, n_splits=5, group_by="host", seed=123)
    b = assign_folds(df, n_splits=5, group_by="host", seed=123)
    pd.testing.assert_series_equal(a["fold"], b["fold"])


def test_assign_folds_different_seed_changes_split() -> None:
    df = _make_df()
    a = assign_folds(df, n_splits=5, group_by="host", seed=1)
    b = assign_folds(df, n_splits=5, group_by="host", seed=2)
    # It is overwhelmingly likely that at least one fold differs.
    assert not a["fold"].equals(b["fold"])


@pytest.mark.parametrize("group_by", ["host", "session", "session_id", "composite", "host_session"])
def test_assign_folds_no_leakage_for_strategies(group_by: str) -> None:
    df = _make_df()
    folded = assign_folds(df, n_splits=5, group_by=group_by, seed=42)
    assert verify_no_group_leakage(folded, group_by=group_by) is True


def test_assign_folds_zero_leakage_invariant() -> None:
    df = _make_df(n_groups=25, rows_per_group=4, n_classes=5)
    folded = assign_folds(df, n_splits=5, group_by="host", seed=42)
    # Cross-check manually: a group must map to exactly one fold.
    group_fold = folded.groupby("host")["fold"].nunique()
    assert (group_fold == 1).all()


def test_too_few_groups_raises() -> None:
    df = _make_df(n_groups=3)
    with pytest.raises(ValueError, match="Number of groups"):
        assign_folds(df, n_splits=5, group_by="host")


def test_nan_target_raises() -> None:
    df = _make_df()
    df.loc[0, "label_tactic"] = np.nan
    with pytest.raises(ValueError, match="Target column"):
        assign_folds(df, n_splits=5, group_by="host")


def test_nan_group_replaced_and_split_works() -> None:
    df = _make_df()
    df.loc[df["host"] == "host0", "host"] = np.nan
    folded = assign_folds(df, n_splits=5, group_by="host", seed=42)
    assert "__unknown__" in folded["host"].values
    assert verify_no_group_leakage(folded, group_by="host") is True


def test_unsupported_group_by_raises() -> None:
    df = _make_df()
    with pytest.raises(ValueError, match="Unsupported group_by"):
        assign_folds(df, n_splits=5, group_by="machine")


def test_shuffle_false_is_deterministic() -> None:
    df = _make_df()
    folded = assign_folds(df, n_splits=5, group_by="host", shuffle=False, seed=42)
    assert set(folded["fold"].unique()) == {0, 1, 2, 3, 4}
    assert verify_no_group_leakage(folded, group_by="host") is True


def test_injected_leakage_detected() -> None:
    df = _make_df()
    folded = assign_folds(df, n_splits=5, group_by="host", seed=42)
    # Pick a row that currently belongs to fold 0 and reassign it to fold 1.
    # Verification checks folds in order, so leakage is first detected for fold 0
    # because the moved group still has other rows in fold 0's validation set.
    fold_0_idx = folded.index[folded["fold"] == 0].tolist()
    victim_idx = fold_0_idx[0]
    original_host = folded.at[victim_idx, "host"]
    folded.at[victim_idx, "fold"] = 1

    with pytest.raises(GroupLeakageError) as exc_info:
        verify_no_group_leakage(folded, group_by="host")
    assert original_host in exc_info.value.leaked_groups
    assert exc_info.value.fold_id == 0
