"""Unit tests for R10.2: deterministic ATT&CK tactic labeling."""

import pandas as pd
import pytest

from soc_agent.labeling.stix_loader import load_attack_maps
from soc_agent.labeling.tactic_mapper import (
    assert_all_tactics_covered,
    get_primary_tactic,
    get_unknown_techniques,
    label_tactics,
)


@pytest.fixture(scope="module")
def technique_to_tactics():
    return load_attack_maps("data/attack/enterprise-attack.json")["technique_to_tactics"]


def _sample_df() -> pd.DataFrame:
    """Return a minimal events_v1-like DataFrame."""
    return pd.DataFrame(
        {
            "event_id": ["e1", "e2", "e3", "e4"],
            "label_technique": ["T1059.001", "T1053.005", "T1078", "T9999.999"],
        }
    )


def test_r10_get_primary_tactic(technique_to_tactics):
    """Primary tactic is the first mapped tactic for a technique."""
    assert get_primary_tactic("T1059.001", technique_to_tactics) == "execution"
    assert get_primary_tactic("T1078", technique_to_tactics) == "initial-access"
    assert get_primary_tactic("T1195.001", technique_to_tactics) == "initial-access"
    assert get_primary_tactic("unknown-tech", technique_to_tactics) is None
    assert get_primary_tactic(None, technique_to_tactics) is None


def test_r10_label_tactics_adds_column(technique_to_tactics):
    """label_tactics adds a deterministic label_tactic column."""
    df = _sample_df()
    labeled = label_tactics(df, technique_to_tactics)
    assert "label_tactic" in labeled.columns
    assert labeled.loc[0, "label_tactic"] == "execution"
    assert labeled.loc[1, "label_tactic"] == "execution"
    assert labeled.loc[2, "label_tactic"] == "initial-access"
    assert pd.isna(labeled.loc[3, "label_tactic"])


def test_r10_label_tactics_detects_unknown(technique_to_tactics):
    """Unknown techniques are reported and receive null tactic labels."""
    df = _sample_df()
    label_tactics(df, technique_to_tactics)
    unknown = get_unknown_techniques(df, technique_to_tactics)
    assert "T9999.999" in unknown


def test_r10_all_tactics_covered(technique_to_tactics):
    """A DataFrame with all 14 tactics passes the coverage assertion."""
    techniques = [
        "T1592",  # reconnaissance
        "T1583",  # resource-development
        "T1195.001",  # initial-access
        "T1059.001",  # execution
        "T1156",  # persistence
        "T1055.011",  # privilege-escalation
        "T1070.001",  # defense-evasion
        "T1557",  # credential-access
        "T1033",  # discovery
        "T1021.005",  # lateral-movement
        "T1560.001",  # collection
        "T1132.001",  # command-and-control
        "T1567",  # exfiltration
        "T1561.002",  # impact
    ]
    df = pd.DataFrame({"event_id": [f"e{i}" for i in range(14)], "label_technique": techniques})
    labeled = label_tactics(df, technique_to_tactics)
    assert_all_tactics_covered(labeled)
    assert labeled["label_tactic"].nunique() == 14


def test_r10_missing_tactics_raise(technique_to_tactics):
    """Missing tactic coverage raises ValueError."""
    df = pd.DataFrame(
        {"event_id": ["e1"], "label_technique": ["T1059.001"]}
    )
    labeled = label_tactics(df, technique_to_tactics)
    with pytest.raises(ValueError):
        assert_all_tactics_covered(labeled)
