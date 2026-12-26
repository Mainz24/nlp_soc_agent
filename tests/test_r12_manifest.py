"""Tests for R12.3: fold manifest generation, export and import."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from soc_agent.splitting import (
    FoldManifest,
    assign_folds,
    build_fold_manifest,
    export_manifest,
    load_manifest,
)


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


def test_manifest_structure() -> None:
    df = _make_df()
    folded = assign_folds(df, n_splits=5, group_by="host", seed=42)
    manifest = build_fold_manifest(
        folded, fold_col="fold", group_by="host", target_col="label_tactic", seed=42
    )

    assert isinstance(manifest, FoldManifest)
    assert manifest.n_splits == 5
    assert manifest.group_by == "host"
    assert manifest.target_col == "label_tactic"
    assert manifest.seed == 42
    assert manifest.total_samples == len(df)
    assert manifest.total_groups == df["host"].nunique()
    assert len(manifest.folds) == 5


def test_manifest_fold_summaries_sum_to_total() -> None:
    df = _make_df()
    folded = assign_folds(df, n_splits=5, group_by="host", seed=42)
    manifest = build_fold_manifest(folded, group_by="host")

    total_val_samples = sum(f.n_val_samples for f in manifest.folds)
    total_train_samples = sum(f.n_train_samples for f in manifest.folds)
    total_val_groups = sum(f.n_val_groups for f in manifest.folds)

    assert total_val_samples == len(df)
    assert total_train_samples == 4 * len(df)  # each fold trains on the other 4 folds
    assert total_val_groups == manifest.total_groups


def test_manifest_val_class_distribution() -> None:
    df = _make_df()
    folded = assign_folds(df, n_splits=5, group_by="host", seed=42)
    manifest = build_fold_manifest(folded, group_by="host")

    for fold in manifest.folds:
        class_total = sum(fold.val_class_distribution.values())
        assert class_total == fold.n_val_samples
        assert all(isinstance(v, int) for v in fold.val_class_distribution.values())


def test_manifest_group_to_fold_map() -> None:
    df = _make_df()
    folded = assign_folds(df, n_splits=5, group_by="host", seed=42)
    manifest = build_fold_manifest(folded, group_by="host")

    assert len(manifest.group_to_fold) == manifest.total_groups
    assert all(isinstance(v, int) for v in manifest.group_to_fold.values())

    # Cross-check against the DataFrame.
    for host, fold_id in manifest.group_to_fold.items():
        actual_folds = set(folded.loc[folded["host"] == host, "fold"].unique())
        assert actual_folds == {fold_id}


def test_manifest_export_import_roundtrip(tmp_path: Path) -> None:
    df = _make_df()
    folded = assign_folds(df, n_splits=5, group_by="host", seed=42)
    manifest = build_fold_manifest(folded, group_by="host", seed=42)

    out_path = tmp_path / "fold_manifest.json"
    export_manifest(manifest, out_path)
    assert out_path.is_file()

    loaded = load_manifest(out_path)
    assert loaded == manifest


def test_load_manifest_invalid_path() -> None:
    with pytest.raises(FileNotFoundError):
        load_manifest("does_not_exist.json")


def test_build_manifest_missing_fold_column() -> None:
    df = _make_df()
    with pytest.raises(KeyError, match="fold"):
        build_fold_manifest(df, group_by="host")


def test_manifest_for_composite_grouping() -> None:
    df = _make_df()
    folded = assign_folds(df, n_splits=5, group_by="composite", seed=42)
    manifest = build_fold_manifest(folded, group_by="composite", seed=42)
    assert manifest.total_groups == (df["host"] + "::" + df["session_id"]).nunique()
    assert len(manifest.group_to_fold) == manifest.total_groups
