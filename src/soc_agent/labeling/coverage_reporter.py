"""Label coverage reporting for ATT&CK tactic labeling.

Implements R10.5: generate ``label_coverage_report.json`` with per-tactic counts,
lists of unmapped events and unknown techniques, and overall coverage percentage.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from soc_agent.labeling.stix_loader import TACTIC_MAP

logger = logging.getLogger("nlp_soc.labeling.coverage_reporter")


def generate_coverage_report(
    df: pd.DataFrame,
    technique_to_tactics: Optional[Dict[str, List[str]]] = None,
    tactic_column: str = "label_tactic",
    technique_column: str = "label_technique",
    event_id_column: str = "event_id",
    min_samples_per_tactic: int = 100,
) -> Dict[str, Any]:
    """Generate the label coverage report.

    Args:
        df: Labeled events DataFrame.
        technique_to_tactics: Optional STIX technique -> tactics map. If provided,
            unknown techniques are computed from the difference with the set of
            techniques present in ``df``.
        tactic_column: Column containing the primary tactic.
        technique_column: Column containing the primary technique.
        event_id_column: Column containing unique event identifiers.
        min_samples_per_tactic: Minimum required samples per tactic.

    Returns:
        Coverage report dict ready for JSON serialization.
    """
    total_events = int(len(df))
    labeled_mask = df[tactic_column].notna()
    labeled_events = int(labeled_mask.sum())
    unlabeled_events = total_events - labeled_events

    tactic_counts = df[tactic_column].value_counts().to_dict()
    for tactic in TACTIC_MAP.keys():
        tactic_counts.setdefault(tactic, 0)

    missing_tactics = sorted(
        [tactic for tactic in TACTIC_MAP.keys() if tactic_counts.get(tactic, 0) < min_samples_per_tactic]
    )

    unknown_techniques: List[str] = []
    if technique_to_tactics is not None:
        known = set(technique_to_tactics.keys())
        present = set(df[technique_column].dropna().astype(str))
        unknown_techniques = sorted(present - known)

    unmapped_event_ids: List[str] = []
    if event_id_column in df.columns:
        unmapped_event_ids = df.loc[~labeled_mask, event_id_column].astype(str).tolist()

    coverage_percentage = round(100.0 * labeled_events / total_events, 2) if total_events else 0.0

    report = {
        "schema_version": "events_v1_labeled",
        "total_events": total_events,
        "labeled_events": labeled_events,
        "unlabeled_events": unlabeled_events,
        "tactic_coverage": {k: int(v) for k, v in sorted(tactic_counts.items())},
        "missing_tactics": missing_tactics,
        "unknown_techniques": unknown_techniques,
        "unmapped_event_ids": unmapped_event_ids,
        "coverage_percentage": coverage_percentage,
        "min_samples_per_tactic": int(min_samples_per_tactic),
        "all_tactics_covered": len(missing_tactics) == 0,
    }

    logger.info(
        "Coverage report: %d/%d labeled (%.2f%%), %d missing tactics, %d unknown techniques",
        labeled_events,
        total_events,
        coverage_percentage,
        len(missing_tactics),
        len(unknown_techniques),
    )
    return report


def save_coverage_report(
    report: Dict[str, Any],
    metadata_dir: Path | str,
) -> Path:
    """Write the coverage report to ``metadata_dir/label_coverage_report.json``."""
    metadata_dir = Path(metadata_dir)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    out_file = metadata_dir / "label_coverage_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved label coverage report to %s", out_file)
    return out_file
