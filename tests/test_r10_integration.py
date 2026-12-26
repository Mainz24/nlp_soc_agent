"""Integration test for R10: end-to-end labeling pipeline."""

from pathlib import Path

import pandas as pd

from soc_agent.labeling.class_balancer import balance_classes, generate_balance_report
from soc_agent.labeling.coverage_reporter import generate_coverage_report
from soc_agent.labeling.schema_labeled import EventsV1LabeledSchema
from soc_agent.labeling.stix_loader import load_attack_maps
from soc_agent.labeling.tactic_mapper import label_tactics
from soc_agent.labeling.top_k_techniques import extract_top_k_techniques

BUNDLE_PATH = Path("data/attack/enterprise-attack.json")
FIXTURE_PATH = Path("tests/fixtures/events_v1_sample.parquet")


def _synthetic_events_v1(n_per_tactic: int, technique_to_tactics: dict) -> pd.DataFrame:
    """Generate a synthetic events_v1 DataFrame covering all 14 tactics."""
    # Pick one representative technique per canonical tactic.
    representatives = {
        "reconnaissance": "T1592",
        "resource-development": "T1583",
        "initial-access": "T1195.001",
        "execution": "T1059.001",
        "persistence": "T1156",
        "privilege-escalation": "T1055.011",
        "defense-evasion": "T1070.001",
        "credential-access": "T1557",
        "discovery": "T1033",
        "lateral-movement": "T1021.005",
        "collection": "T1560.001",
        "command-and-control": "T1132.001",
        "exfiltration": "T1567",
        "impact": "T1561.002",
    }
    rows = []
    for tactic, technique in representatives.items():
        for i in range(n_per_tactic):
            suffix = f"{tactic}_{i:04d}"
            rows.append(
                {
                    "event_id": f"evt_{suffix}",
                    "ts": pd.Timestamp("2024-01-01"),
                    "host": "host-a",
                    "image": "c:/windows/system32/cmd.exe",
                    "cmdline": f"cmd.exe /c echo {suffix}",
                    "parent_image": "c:/windows/explorer.exe",
                    "hashes": None,
                    "src_ip": None,
                    "dst_ip": None,
                    "session_id": "session-a",
                    "label_technique": technique,
                }
            )
    return pd.DataFrame(rows)


def test_r10_full_pipeline():
    """End-to-end: events_v1 -> labeling -> balancing -> validation -> reports."""
    attack_maps = load_attack_maps(BUNDLE_PATH)
    technique_to_tactics = attack_maps["technique_to_tactics"]

    df = _synthetic_events_v1(n_per_tactic=10, technique_to_tactics=technique_to_tactics)
    labeled = label_tactics(df, technique_to_tactics)
    assert "label_tactic" in labeled.columns

    labeled = extract_top_k_techniques(labeled, k=5)
    assert "label_technique_top_k" in labeled.columns

    balanced = balance_classes(labeled, min_samples=5, max_multiplier=2)

    EventsV1LabeledSchema.validate(balanced)

    coverage_report = generate_coverage_report(
        balanced,
        technique_to_tactics=technique_to_tactics,
        min_samples_per_tactic=5,
    )
    balance_report = generate_balance_report(labeled, balanced, min_samples=5, max_multiplier=2)

    assert coverage_report["coverage_percentage"] >= 95.0
    assert coverage_report["all_tactics_covered"]
    assert (balanced["label_tactic"].value_counts() >= 5).all()
    assert balance_report["total_events_after"] >= len(labeled)
    assert "class_weights" in balance_report
