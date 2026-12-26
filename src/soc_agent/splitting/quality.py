"""Dataset quality diagnostics and weak-label audit sample generation (R03.2).

Generates:
- ``metadata/data_quality.json``: total events, recordings, hosts, per-fold class
  distribution, duplicate ``text`` ratio, per-fold train/test ``text`` overlap,
  and label conflict count.
- ``metadata/weak_label_audit_sample.csv``: up to 100 random labeled events for
  manual human audit.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from soc_agent.splitting.leakage import _infer_leakage_group_by

logger = logging.getLogger("soc_agent.splitting.quality")


def generate_data_quality_report(
    df: pd.DataFrame,
    fold_col: str = "fold",
    text_col: str = "text",
    target_col: str = "label_tactic",
    group_by: Optional[str] = None,
    output_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Compute corpus quality metrics after serialization and group K-Fold splitting."""
    total_events = int(len(df))
    total_recordings = (
        int(df["recording_id"].dropna().astype(str).nunique())
        if "recording_id" in df.columns
        else 0
    )
    total_hosts = (
        int(df["host"].dropna().astype(str).nunique())
        if "host" in df.columns
        else 0
    )
    resolved_group_by = _infer_leakage_group_by(df, group_by)

    class_distribution: Dict[str, int] = {}
    if target_col in df.columns and total_events > 0:
        vc = df[target_col].dropna().astype(str).value_counts().sort_index()
        class_distribution = {str(k): int(v) for k, v in vc.to_dict().items()}

    fold_class_distribution: Dict[str, Dict[str, int]] = {}
    fold_train_test_text_overlap: Dict[str, Dict[str, Any]] = {}

    has_folds = fold_col in df.columns and total_events > 0
    has_text = text_col in df.columns and total_events > 0

    if has_folds:
        fold_ids = sorted(int(f) for f in df[fold_col].dropna().unique())
        for f_id in fold_ids:
            val_sub = df[df[fold_col] == f_id]
            train_sub = df[df[fold_col] != f_id]

            if target_col in df.columns and not val_sub.empty:
                f_vc = val_sub[target_col].dropna().astype(str).value_counts().sort_index()
                fold_class_distribution[str(f_id)] = {
                    str(k): int(v) for k, v in f_vc.to_dict().items()
                }
            else:
                fold_class_distribution[str(f_id)] = {}

            if has_text:
                train_texts = set(train_sub[text_col].dropna().astype(str).unique())
                val_series = val_sub[text_col].dropna().astype(str)
                val_texts = set(val_series.unique())
                overlap_unique = train_texts & val_texts
                leaked_val_rows = int(val_series.isin(train_texts).sum())
                val_len = int(len(val_series))
                fold_train_test_text_overlap[str(f_id)] = {
                    "unique_text_overlap_count": int(len(overlap_unique)),
                    "val_rows_matching_train_text": leaked_val_rows,
                    "val_rows_overlap_ratio": (
                        round(leaked_val_rows / val_len, 6) if val_len > 0 else 0.0
                    ),
                }

    duplicate_text_count = 0
    duplicate_text_ratio = 0.0
    label_conflict_count = 0
    conflicting_rows_count = 0

    if has_text:
        text_series = df[text_col].fillna("").astype(str)
        duplicate_text_count = int(text_series.duplicated().sum())
        duplicate_text_ratio = (
            round(duplicate_text_count / total_events, 6) if total_events > 0 else 0.0
        )

        if target_col in df.columns:
            valid_pairs = pd.DataFrame(
                {
                    "text": text_series,
                    "label": df[target_col].fillna("__null__").astype(str),
                }
            )
            distinct_labels_per_text = valid_pairs.groupby("text")["label"].nunique()
            conflicting_texts = set(
                distinct_labels_per_text[distinct_labels_per_text > 1].index
            )
            label_conflict_count = int(len(conflicting_texts))
            if conflicting_texts:
                conflicting_rows_count = int(text_series.isin(conflicting_texts).sum())

    report: Dict[str, Any] = {
        "total_events": total_events,
        "total_recordings": total_recordings,
        "total_hosts": total_hosts,
        "effective_group_by": resolved_group_by,
        "num_classes": len(class_distribution),
        "class_distribution": class_distribution,
        "fold_class_distribution": fold_class_distribution,
        "duplicate_text_count": duplicate_text_count,
        "duplicate_text_ratio": duplicate_text_ratio,
        "fold_train_test_text_overlap": fold_train_test_text_overlap,
        "label_conflict_count": label_conflict_count,
        "conflicting_rows_count": conflicting_rows_count,
    }
    if output_path is not None:
        out_file = Path(output_path)
        if out_file.exists() and out_file.is_dir():
            out_file = out_file / "data_quality.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return report


def generate_weak_label_audit_sample(
    df: pd.DataFrame,
    max_samples: int = 100,
    seed: int = 42,
    target_col: str = "label_tactic",
) -> pd.DataFrame:
    """Sample up to ``max_samples`` labeled events deterministically for manual audit."""
    labeled = df[df[target_col].notna()].copy() if target_col in df.columns else df.copy()
    if labeled.empty:
        return pd.DataFrame(
            columns=[
                "event_id",
                "recording_id",
                "host",
                "ts",
                "image",
                "cmdline",
                "parent_image",
                "label_technique",
                "label_tactic",
                "fold",
                "text",
            ]
        )

    n_take = min(int(max_samples), len(labeled))
    sampled = labeled.sample(n=n_take, random_state=seed).reset_index(drop=True)

    preferred_cols: List[str] = [
        "event_id",
        "recording_id",
        "host",
        "ts",
        "image",
        "cmdline",
        "parent_image",
        "label_technique",
        "label_tactic",
        "fold",
        "text",
    ]
    selected_cols = [c for c in preferred_cols if c in sampled.columns]
    if not selected_cols:
        selected_cols = list(sampled.columns)
    return sampled[selected_cols]


def save_data_quality_artifacts(
    df: pd.DataFrame,
    metadata_dir: Path | str,
    max_audit_samples: int = 100,
    seed: int = 42,
    fold_col: str = "fold",
    text_col: str = "text",
    target_col: str = "label_tactic",
    group_by: Optional[str] = None,
) -> Tuple[Dict[str, Any], Path, Path]:
    """Write ``data_quality.json`` and ``weak_label_audit_sample.csv`` under ``metadata_dir``."""
    meta_path = Path(metadata_dir)
    meta_path.mkdir(parents=True, exist_ok=True)

    quality_path = meta_path / "data_quality.json"
    report = generate_data_quality_report(
        df,
        fold_col=fold_col,
        text_col=text_col,
        target_col=target_col,
        group_by=group_by,
        output_path=quality_path,
    )

    audit_df = generate_weak_label_audit_sample(
        df,
        max_samples=max_audit_samples,
        seed=seed,
        target_col=target_col,
    )
    audit_csv_path = meta_path / "weak_label_audit_sample.csv"
    audit_df.to_csv(audit_csv_path, index=False, encoding="utf-8")

    logger.info(
        "Saved data quality report (%s) and audit sample (%d rows -> %s)",
        quality_path,
        len(audit_df),
        audit_csv_path,
    )
    return report, quality_path, audit_csv_path
