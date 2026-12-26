#!/usr/bin/env python3
"""Deterministic 3-fold host-grouped reassignment for tactics_v1.parquet (R01).

Reads ``data/staging/soc-dsl-parquet/tactics_v1.parquet``, recomputes ``fold`` via
``assign_folds(df, n_splits=3, group_by="host", target_col="label_tactic", seed=42)``,
verifies zero host leakage, full class coverage in every fold, and expected fold row
counts ``[194606, 188464, 149642]``, and writes the updated Parquet in place (without
uploading to Kaggle).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from soc_agent.splitting.leakage import verify_no_group_leakage
from soc_agent.splitting.splitter import assign_folds

DEFAULT_PARQUET_PATH = Path("data/staging/soc-dsl-parquet/tactics_v1.parquet")
EXPECTED_FOLD_SIZES_DESC: tuple[int, int, int] = (194606, 188464, 149642)


def verify_fold_assignment(
    df: pd.DataFrame,
    *,
    n_splits: int = 3,
    group_by: str = "host",
    target_col: str = "label_tactic",
    expected_fold_sizes: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Verify host isolation, full per-fold class presence, and optional exact fold sizes."""
    if "fold" not in df.columns:
        raise AssertionError("DataFrame is missing 'fold' column.")
    if group_by not in df.columns:
        raise AssertionError(f"DataFrame is missing group column '{group_by}'.")
    if target_col not in df.columns:
        raise AssertionError(f"DataFrame is missing target column '{target_col}'.")

    expected_folds = list(range(n_splits))
    observed_folds = sorted(int(f) for f in df["fold"].unique())
    if observed_folds != expected_folds:
        raise AssertionError(
            f"Observed fold indices {observed_folds} do not match expected {expected_folds}."
        )

    # (a) Zero host shared across folds
    verify_no_group_leakage(df, group_by=group_by, fold_col="fold")
    folds_per_group = df.groupby(group_by, observed=True)["fold"].nunique()
    shared_groups = folds_per_group[folds_per_group > 1]
    if not shared_groups.empty:
        raise AssertionError(
            f"Found {len(shared_groups)} {group_by} value(s) shared across folds: "
            f"{sorted(str(k) for k in shared_groups.index.tolist())[:10]}"
        )

    # (b) Every class present in every fold
    all_classes = set(df[target_col].astype(str).unique())
    missing_by_fold: dict[int, list[str]] = {}
    classes_per_fold: dict[int, int] = {}
    for fold_idx in expected_folds:
        fold_classes = set(df.loc[df["fold"] == fold_idx, target_col].astype(str).unique())
        classes_per_fold[fold_idx] = len(fold_classes)
        missing = sorted(all_classes - fold_classes)
        if missing:
            missing_by_fold[fold_idx] = missing
    if missing_by_fold:
        raise AssertionError(
            f"Missing target class(es) in fold(s): {missing_by_fold}"
        )

    # (c) Fold row sizes check
    fold_sizes: dict[int, int] = {
        fold_idx: int((df["fold"] == fold_idx).sum()) for fold_idx in expected_folds
    }
    hosts_per_fold: dict[int, int] = {
        fold_idx: int(df.loc[df["fold"] == fold_idx, group_by].nunique())
        for fold_idx in expected_folds
    }
    sorted_desc = sorted(fold_sizes.values(), reverse=True)
    sorted_asc = sorted(fold_sizes.values())

    exact_size_match: bool | None = None
    if expected_fold_sizes is not None:
        expected_desc = sorted((int(x) for x in expected_fold_sizes), reverse=True)
        exact_size_match = sorted_desc == expected_desc
        if not exact_size_match:
            raise AssertionError(
                f"Fold row sizes {sorted_desc} (by fold: {fold_sizes}) do not match "
                f"expected sorted sizes {expected_desc}."
            )

    min_size = min(fold_sizes.values())
    max_size = max(fold_sizes.values())
    max_min_ratio = float(max_size) / float(min_size) if min_size > 0 else float("inf")

    return {
        "n_splits": int(n_splits),
        "group_by": group_by,
        "target_col": target_col,
        "total_rows": int(len(df)),
        "total_groups": int(df[group_by].nunique()),
        "num_classes": len(all_classes),
        "fold_sizes": fold_sizes,
        "sorted_fold_sizes_desc": sorted_desc,
        "sorted_fold_sizes_asc": sorted_asc,
        "hosts_per_fold": hosts_per_fold,
        "classes_per_fold": classes_per_fold,
        "max_min_ratio": round(max_min_ratio, 4),
        "zero_host_leakage": True,
        "all_classes_present_in_every_fold": True,
        "exact_size_match": exact_size_match,
    }


def reassign_folds_in_parquet(
    input_path: str | Path = DEFAULT_PARQUET_PATH,
    *,
    output_path: str | Path | None = None,
    n_splits: int = 3,
    group_by: str = "host",
    target_col: str = "label_tactic",
    seed: int = 42,
    expected_fold_sizes: Sequence[int] | None = EXPECTED_FOLD_SIZES_DESC,
    write_output: bool = True,
) -> dict[str, Any]:
    """Recompute host-grouped folds on a Parquet dataset, verify invariants, and save."""
    src_path = Path(input_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Parquet file not found: {src_path}")

    dest_path = Path(output_path) if output_path is not None else src_path
    df = pd.read_parquet(src_path)
    orig_fold_dtype = df["fold"].dtype if "fold" in df.columns else np.dtype("int64")

    folded = assign_folds(
        df,
        n_splits=n_splits,
        group_by=group_by,
        target_col=target_col,
        seed=seed,
        min_hosts=n_splits,
    )
    if folded.attrs.get("effective_group_by") != group_by:
        raise AssertionError(
            f"Expected strict '{group_by}' grouping, but resolved to "
            f"{folded.attrs.get('effective_group_by')!r}."
        )

    # Preserve all non-fold columns and their exact dtypes untouched
    updated_df = df.copy()
    updated_df["fold"] = folded["fold"].astype(orig_fold_dtype)

    summary = verify_fold_assignment(
        updated_df,
        n_splits=n_splits,
        group_by=group_by,
        target_col=target_col,
        expected_fold_sizes=expected_fold_sizes,
    )

    if write_output:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest_path.with_suffix(f"{dest_path.suffix}.tmp")
        updated_df.to_parquet(tmp_dest, index=False, compression="zstd")
        os.replace(tmp_dest, dest_path)

    summary["input_path"] = str(src_path)
    summary["output_path"] = str(dest_path) if write_output else None
    return summary


reassign_parquet_folds = reassign_folds_in_parquet


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reassign deterministic 3-fold host-grouped CV splits in tactics_v1.parquet."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_PARQUET_PATH,
        help=f"Input Parquet path (default: {DEFAULT_PARQUET_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output Parquet path (default: overwrite --input in place)",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=3,
        help="Number of StratifiedGroupKFold splits (default: 3)",
    )
    parser.add_argument(
        "--group-by",
        default="host",
        help="Group column name (default: host)",
    )
    parser.add_argument(
        "--target-col",
        default="label_tactic",
        help="Stratification target column (default: label_tactic)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for StratifiedGroupKFold (default: 42)",
    )
    parser.add_argument(
        "--no-check-expected-sizes",
        action="store_true",
        default=False,
        help="Skip exact [194606, 188464, 149642] row-count check (for custom datasets)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Verify fold reassignment without writing the Parquet file",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    expected: Sequence[int] | None = (
        None
        if (args.no_check_expected_sizes or args.n_splits != 3)
        else EXPECTED_FOLD_SIZES_DESC
    )
    summary = reassign_folds_in_parquet(
        input_path=args.input,
        output_path=args.output,
        n_splits=args.n_splits,
        group_by=args.group_by,
        target_col=args.target_col,
        seed=args.seed,
        expected_fold_sizes=expected,
        write_output=not args.dry_run,
    )

    print(
        f"Reassigned folds (n_splits={summary['n_splits']}, group_by={summary['group_by']}, "
        f"total_rows={summary['total_rows']}, total_groups={summary['total_groups']}, "
        f"classes={summary['num_classes']}):"
    )
    for fold_idx, count in sorted(summary["fold_sizes"].items()):
        n_hosts = summary["hosts_per_fold"][fold_idx]
        n_cls = summary["classes_per_fold"][fold_idx]
        share = (100.0 * count / summary["total_rows"]) if summary["total_rows"] else 0.0
        print(
            f"  Fold {fold_idx}: {count:>7d} rows ({share:5.2f}%), "
            f"{n_hosts:>2d} hosts, {n_cls}/{summary['num_classes']} classes"
        )
    print(
        f"Sorted fold sizes (desc): {summary['sorted_fold_sizes_desc']} "
        f"(max/min={summary['max_min_ratio']:.2f}x, exact_match={summary['exact_size_match']})"
    )
    if summary["output_path"] is not None:
        print(f"Wrote updated Parquet to: {summary['output_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
