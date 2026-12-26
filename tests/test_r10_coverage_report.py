"""Unit tests for R10.5: label coverage report generation."""

import pandas as pd
import pytest

from soc_agent.labeling.coverage_reporter import generate_coverage_report
from soc_agent.labeling.stix_loader import TACTIC_MAP, load_attack_maps


@pytest.fixture(scope="module")
def technique_to_tactics():
    return load_attack_maps("data/attack/enterprise-attack.json")["technique_to_tactics"]


def test_r10_coverage_report_all_events_labeled(technique_to_tactics):
    """Report counts all events as labeled when no null tactics exist."""
    df = pd.DataFrame(
        {
            "event_id": ["e1", "e2", "e3"],
            "label_tactic": ["execution", "persistence", "discovery"],
            "label_technique": ["T1059.001", "T1156", "T1033"],
        }
    )
    report = generate_coverage_report(
        df,
        technique_to_tactics=technique_to_tactics,
        min_samples_per_tactic=1,
    )
    assert report["total_events"] == 3
    assert report["labeled_events"] == 3
    assert report["coverage_percentage"] == 100.0
    # Only tactics actually present in the data are not missing.
    assert "execution" not in report["missing_tactics"]
    assert "persistence" not in report["missing_tactics"]
    assert "discovery" not in report["missing_tactics"]


def test_r10_coverage_report_missing_tactics(technique_to_tactics):
    """Report lists tactics that fall below the minimum sample threshold."""
    df = pd.DataFrame(
        {
            "event_id": ["e1"],
            "label_tactic": ["execution"],
            "label_technique": ["T1059.001"],
        }
    )
    report = generate_coverage_report(
        df,
        technique_to_tactics=technique_to_tactics,
        min_samples_per_tactic=100,
    )
    assert "execution" in report["missing_tactics"]
    assert not report["all_tactics_covered"]


def test_r10_coverage_report_unknown_techniques(technique_to_tactics):
    """Unknown techniques present in the data are reported."""
    df = pd.DataFrame(
        {
            "event_id": ["e1", "e2"],
            "label_tactic": ["execution", "execution"],
            "label_technique": ["T1059.001", "T9999.999"],
        }
    )
    report = generate_coverage_report(
        df,
        technique_to_tactics=technique_to_tactics,
    )
    assert "T9999.999" in report["unknown_techniques"]


def test_r10_coverage_report_unmapped_events(technique_to_tactics):
    """Unmapped events are counted and their ids listed."""
    df = pd.DataFrame(
        {
            "event_id": ["e1", "e2"],
            "label_tactic": ["execution", None],
            "label_technique": ["T1059.001", None],
        }
    )
    report = generate_coverage_report(
        df,
        technique_to_tactics=technique_to_tactics,
    )
    assert report["unlabeled_events"] == 1
    assert "e2" in report["unmapped_event_ids"]
    assert report["coverage_percentage"] == 50.0


def test_r10_coverage_report_all_canonical_tactics():
    """Coverage dict contains all 14 canonical tactics, even if zero."""
    df = pd.DataFrame(
        {
            "event_id": ["e1"],
            "label_tactic": ["execution"],
            "label_technique": ["T1059.001"],
        }
    )
    report = generate_coverage_report(df)
    assert set(report["tactic_coverage"].keys()) == set(TACTIC_MAP.keys())
