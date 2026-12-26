"""Class balancing strategy for 14 ATT&CK tactic classes.

Implements R10.4: oversample rare tactics, undersample over-represented tactics,
and compute inverse-frequency class weights for the loss function.
"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from soc_agent.labeling.stix_loader import TACTIC_MAP

logger = logging.getLogger("nlp_soc.labeling.class_balancer")

DEFAULT_MIN_SAMPLES = 100
DEFAULT_MAX_MULTIPLIER = 10
RANDOM_STATE = 42


def _jitter_event_id(event_id: Any, suffix: str) -> str:
    """Append a deterministic suffix to an event_id for oversampled copies."""
    base = str(event_id) if not pd.isna(event_id) else "event"
    jitter = uuid.uuid5(uuid.NAMESPACE_OID, f"{base}:{suffix}").hex[:8]
    return f"{base}_oversampled_{jitter}"


def oversample_tactic(
    events: pd.DataFrame,
    n_min: int,
    event_id_column: str = "event_id",
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Oversample events for a tactic up to ``n_min`` samples.

    Strategy: replicate the minority-class DataFrame enough times to reach the
    target, then sample exactly ``n_min`` rows. Replicated rows receive a
    deterministic jitter suffix on ``event_id`` to preserve uniqueness.
    """
    n = len(events)
    if n == 0:
        return events
    if n >= n_min:
        return events

    multiplier = (n_min // n) + 1
    replicated = pd.concat([events] * multiplier, ignore_index=True)

    # Deterministic jitter based on original index position.
    replicated[event_id_column] = [
        _jitter_event_id(row[event_id_column], f"{idx:08d}")
        for idx, row in replicated.iterrows()
    ]

    # Random subsample to exactly n_min with fixed seed for reproducibility.
    if len(replicated) > n_min:
        replicated = replicated.sample(n=n_min, random_state=random_state)

    return replicated.reset_index(drop=True)


def undersample_tactic(
    events: pd.DataFrame,
    n_max: int,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Randomly sample events down to ``n_max`` if the tactic is over-represented."""
    if len(events) <= n_max:
        return events
    return events.sample(n=n_max, random_state=random_state).reset_index(drop=True)


def compute_class_weights(
    counts: Dict[str, int],
    smoothing: float = 0.0,
) -> Dict[str, float]:
    """Compute inverse-frequency class weights.

    weight[tactic] = total / (n_tactics * count[tactic] + smoothing)
    Weights are normalized so the maximum weight is 1.0.
    """
    tactics = list(counts.keys())
    total = sum(counts.values())
    n_tactics = len(tactics)

    raw_weights = {
        tactic: total / (n_tactics * max(count, 1) + smoothing)
        for tactic, count in counts.items()
    }
    max_weight = max(raw_weights.values()) if raw_weights else 1.0
    return {tactic: round(weight / max_weight, 6) for tactic, weight in raw_weights.items()}


def balance_classes(
    df: pd.DataFrame,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    max_multiplier: int = DEFAULT_MAX_MULTIPLIER,
    tactic_column: str = "label_tactic",
    event_id_column: str = "event_id",
    random_state: int = RANDOM_STATE,
    inplace: bool = False,
) -> pd.DataFrame:
    """Balance tactic class counts.

    - Tactics with fewer than ``min_samples`` events are oversampled.
    - Tactics with more than ``max_multiplier * min_samples`` events are
      undersampled.
    - Tactics in between are left untouched.

    Returns the rebalanced DataFrame.
    """
    if not inplace:
        df = df.copy()

    max_samples = max_multiplier * min_samples
    balanced_parts: List[pd.DataFrame] = []

    for tactic, group in df.groupby(tactic_column, sort=False):
        group = group.reset_index(drop=True)
        if len(group) < min_samples:
            original = len(group)
            group = oversample_tactic(
                group,
                n_min=min_samples,
                event_id_column=event_id_column,
                random_state=random_state,
            )
            logger.info("Oversampled tactic '%s': %d -> %d", tactic, original, len(group))
        elif len(group) > max_samples:
            original = len(group)
            group = undersample_tactic(group, n_max=max_samples, random_state=random_state)
            logger.info("Undersampled tactic '%s': %d -> %d", tactic, original, len(group))

        balanced_parts.append(group)

    balanced_df = pd.concat(balanced_parts, ignore_index=True)
    logger.info(
        "Balanced dataset: %d events before -> %d events after",
        len(df),
        len(balanced_df),
    )
    return balanced_df


def generate_balance_report(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    max_multiplier: int = DEFAULT_MAX_MULTIPLIER,
    tactic_column: str = "label_tactic",
) -> Dict[str, Any]:
    """Generate the label_balance_report.json content."""
    before_counts = df_before[tactic_column].value_counts().to_dict()
    after_counts = df_after[tactic_column].value_counts().to_dict()

    # Ensure all 14 tactics appear in reports even if zero.
    for tactic in TACTIC_MAP.keys():
        before_counts.setdefault(tactic, 0)
        after_counts.setdefault(tactic, 0)

    class_weights = compute_class_weights(after_counts)

    return {
        "schema_version": "events_v1_labeled",
        "total_events_before": int(len(df_before)),
        "total_events_after": int(len(df_after)),
        "tactic_distribution_before": {k: int(v) for k, v in sorted(before_counts.items())},
        "tactic_distribution_after": {k: int(v) for k, v in sorted(after_counts.items())},
        "class_weights": {k: float(v) for k, v in sorted(class_weights.items())},
        "oversampling_strategy": "duplicate_with_jitter",
        "undersampling_strategy": "random_sample",
        "min_samples_per_tactic": int(min_samples),
        "max_samples_per_tactic": int(max_multiplier * min_samples),
    }


def save_balance_report(
    report: Dict[str, Any],
    metadata_dir: Path | str,
) -> Path:
    """Write the balance report to ``metadata_dir/label_balance_report.json``."""
    metadata_dir = Path(metadata_dir)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    out_file = metadata_dir / "label_balance_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved label balance report to %s", out_file)
    return out_file
