"""Unit tests for R10.3: Top-K technique label extraction."""

import pandas as pd
import pytest

from soc_agent.labeling.stix_loader import load_attack_maps
from soc_agent.labeling.tactic_mapper import label_tactics
from soc_agent.labeling.top_k_techniques import (
    build_tactic_top_techniques,
    extract_top_k_techniques,
)


@pytest.fixture(scope="module")
def technique_to_tactics():
    return load_attack_maps("data/attack/enterprise-attack.json")["technique_to_tactics"]


def _labeled_df(technique_to_tactics) -> pd.DataFrame:
    """Return a small labeled fixture with two tactics."""
    df = pd.DataFrame(
        {
            "event_id": ["e1", "e2", "e3", "e4"],
            "label_technique": ["T1059.001", "T1059.003", "T1053.005", "T1078"],
        }
    )
    return label_tactics(df, technique_to_tactics)


def test_r10_top_k_column_added(technique_to_tactics):
    """Top-K extraction adds a list[str] column."""
    df = _labeled_df(technique_to_tactics)
    result = extract_top_k_techniques(df, k=5)
    assert "label_technique_top_k" in result.columns
    assert all(isinstance(x, list) for x in result["label_technique_top_k"])
    assert all(len(x) <= 5 for x in result["label_technique_top_k"])


def test_r10_top_k_primary_first(technique_to_tactics):
    """Each Top-K list starts with the event's primary technique."""
    df = _labeled_df(technique_to_tactics)
    result = extract_top_k_techniques(df, k=5)
    for _, row in result.iterrows():
        assert row["label_technique_top_k"][0] == row["label_technique"]


def test_r10_top_k_empty_for_missing(technique_to_tactics):
    """Events without technique receive an empty Top-K list."""
    df = pd.DataFrame(
        {"event_id": ["e1", "e2"], "label_technique": [None, "T1059.001"]}
    )
    labeled = label_tactics(df, technique_to_tactics)
    result = extract_top_k_techniques(labeled, k=5)
    assert result.loc[0, "label_technique_top_k"] == []
    assert result.loc[0, "label_tactic"] is None or pd.isna(result.loc[0, "label_tactic"])
    assert result.loc[1, "label_technique_top_k"][0] == "T1059.001"


def test_r10_build_tactic_top_techniques(technique_to_tactics):
    """Tactic -> top techniques map is ordered by frequency."""
    df = pd.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(6)],
            "label_technique": [
                "T1059.001",
                "T1059.001",
                "T1059.003",
                "T1059.003",
                "T1059.003",
                "T1053.005",
            ],
        }
    )
    labeled = label_tactics(df, technique_to_tactics)
    top_map = build_tactic_top_techniques(labeled)
    assert "execution" in top_map
    assert top_map["execution"][0] == "T1059.003"  # Most frequent
    assert top_map["execution"][1] == "T1059.001"
