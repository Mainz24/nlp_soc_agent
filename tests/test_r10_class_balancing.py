"""Unit tests for R10.4: class balancing strategy."""

import pandas as pd

from soc_agent.labeling.class_balancer import (
    balance_classes,
    compute_class_weights,
    generate_balance_report,
    oversample_tactic,
    undersample_tactic,
)


def _labeled_df() -> pd.DataFrame:
    """Return a DataFrame with imbalanced tactic counts."""
    rows = []
    for i in range(50):
        rows.append({"event_id": f"e_exec_{i}", "label_tactic": "execution"})
    for i in range(3):
        rows.append({"event_id": f"e_persist_{i}", "label_tactic": "persistence"})
    rows.append({"event_id": "e_disc_0", "label_tactic": "discovery"})
    return pd.DataFrame(rows)


def test_r10_oversample_tactic():
    """Oversampling reaches the minimum sample count with unique event_ids."""
    df = pd.DataFrame(
        {"event_id": ["e1", "e2"], "label_tactic": ["persistence", "persistence"]}
    )
    oversampled = oversample_tactic(df, n_min=5)
    assert len(oversampled) == 5
    assert oversampled["event_id"].nunique() == 5
    assert all(str(x).startswith("e") for x in oversampled["event_id"])


def test_r10_undersample_tactic():
    """Undersampling reduces an over-represented tactic to n_max."""
    df = pd.DataFrame(
        {"event_id": [f"e{i}" for i in range(100)], "label_tactic": ["execution"] * 100}
    )
    undersampled = undersample_tactic(df, n_max=10)
    assert len(undersampled) == 10


def test_r10_balance_classes_min_samples():
    """After balancing, every tactic has at least min_samples events."""
    df = _labeled_df()
    balanced = balance_classes(df, min_samples=10, max_multiplier=2)
    counts = balanced["label_tactic"].value_counts()
    assert (counts >= 10).all()


def test_r10_balance_classes_undersamples_majority():
    """Majority classes above the max threshold are undersampled."""
    df = _labeled_df()
    balanced = balance_classes(df, min_samples=10, max_multiplier=2)
    counts = balanced["label_tactic"].value_counts()
    assert counts["execution"] <= 20


def test_r10_class_weights_inverse_frequency():
    """Class weights are inversely related to class frequency."""
    counts = {"execution": 100, "persistence": 10}
    weights = compute_class_weights(counts)
    assert weights["persistence"] > weights["execution"]
    assert max(weights.values()) == 1.0


def test_r10_balance_report_structure():
    """Balance report contains required keys and class weights."""
    df = _labeled_df()
    balanced = balance_classes(df, min_samples=10, max_multiplier=2)
    report = generate_balance_report(df, balanced, min_samples=10, max_multiplier=2)
    assert report["schema_version"] == "events_v1_labeled"
    assert report["total_events_before"] == len(df)
    assert report["total_events_after"] == len(balanced)
    assert "class_weights" in report
    assert "tactic_distribution_before" in report
    assert "tactic_distribution_after" in report
    assert report["min_samples_per_tactic"] == 10
