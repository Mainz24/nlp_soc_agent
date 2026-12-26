"""Top-K technique label extraction for multi-label secondary target.

Implements R10.3: derive a deterministic ``label_technique_top_k`` list per
event. The list always contains the event's own primary technique and is padded
with the most frequent co-occurring techniques within the same primary tactic up
to ``k`` entries.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger("nlp_soc.labeling.top_k_techniques")


def _top_k_for_event(
    primary_technique: Any,
    primary_tactic: Any,
    tactic_to_top_techniques: Dict[str, List[str]],
    k: int,
) -> List[str]:
    """Build the Top-K technique list for a single event."""
    if pd.isna(primary_technique) or pd.isna(primary_tactic):
        return []

    technique = str(primary_technique).strip()
    tactic = str(primary_tactic).strip()
    if not technique or not tactic:
        return []
    if technique.lower() == "benign" or tactic.lower() == "benign":
        return []

    candidates = tactic_to_top_techniques.get(tactic, [])
    result: List[str] = []
    seen: set[str] = set()

    # Primary technique always first.
    if technique:
        result.append(technique)
        seen.add(technique)

    for cand in candidates:
        if cand == technique:
            continue
        if cand not in seen:
            result.append(cand)
            seen.add(cand)
        if len(result) >= k:
            break

    return result[:k]


def build_tactic_top_techniques(
    df: pd.DataFrame,
    technique_column: str = "label_technique",
    tactic_column: str = "label_tactic",
) -> Dict[str, List[str]]:
    """Compute the most frequent techniques per primary tactic.

    Returns a mapping ``tactic -> [technique_1, technique_2, ...]`` ordered by
    descending frequency in ``df``.
    """
    subset = df[[tactic_column, technique_column]].dropna()
    counts = (
        subset.groupby([tactic_column, technique_column])
        .size()
        .reset_index(name="count")
        .sort_values([tactic_column, "count", technique_column], ascending=[True, False, True])
    )

    result: Dict[str, List[str]] = {}
    for tactic, group in counts.groupby(tactic_column):
        result[str(tactic)] = group[technique_column].astype(str).tolist()

    return result


def extract_top_k_techniques(
    df: pd.DataFrame,
    k: int = 5,
    technique_column: str = "label_technique",
    tactic_column: str = "label_tactic",
    output_column: str = "label_technique_top_k",
    tactic_to_top_techniques: Optional[Dict[str, List[str]]] = None,
    inplace: bool = False,
) -> pd.DataFrame:
    """Add ``label_technique_top_k`` column to the events DataFrame.

    Args:
        df: Labeled events DataFrame.
        k: Maximum number of technique labels per event (default 5).
        technique_column: Column with primary technique id.
        tactic_column: Column with primary tactic.
        output_column: Name of the new list column.
        tactic_to_top_techniques: Optional pre-computed tactic -> techniques map.
            If not provided, it is derived from ``df``.
        inplace: Whether to mutate ``df`` in place.

    Returns:
        DataFrame with ``output_column`` containing ``list[str]`` of length <= k.
    """
    if not inplace:
        df = df.copy()

    if tactic_to_top_techniques is None:
        tactic_to_top_techniques = build_tactic_top_techniques(
            df,
            technique_column=technique_column,
            tactic_column=tactic_column,
        )

    cache: Dict[tuple[str, str], tuple[str, ...]] = {}
    top_k_values: List[List[str]] = []
    for primary_technique, primary_tactic in zip(
        df[technique_column].tolist(),
        df[tactic_column].tolist(),
        strict=True,
    ):
        if isinstance(primary_technique, str) and isinstance(primary_tactic, str):
            key = (primary_technique, primary_tactic)
            cached = cache.get(key)
            if cached is None:
                cached = tuple(
                    _top_k_for_event(
                        primary_technique,
                        primary_tactic,
                        tactic_to_top_techniques,
                        k,
                    )
                )
                cache[key] = cached
            top_k_values.append(list(cached))
        else:
            top_k_values.append(
                _top_k_for_event(
                    primary_technique,
                    primary_tactic,
                    tactic_to_top_techniques,
                    k,
                )
            )

    df[output_column] = top_k_values

    logger.info("Extracted Top-%d technique labels for %d events", k, len(df))
    return df
