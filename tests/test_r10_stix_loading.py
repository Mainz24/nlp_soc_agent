"""Unit tests for R10.1: STIX v15 ATT&CK bundle loading and parsing."""

from pathlib import Path

import pytest

from soc_agent.labeling.stix_loader import (
    TACTIC_MAP,
    load_attack_bundle,
    parse_attack_bundle,
)

BUNDLE_PATH = Path("data/attack/enterprise-attack.json")


@pytest.fixture(scope="module")
def attack_maps():
    """Load and parse the cached ATT&CK STIX bundle once per module."""
    bundle = load_attack_bundle(BUNDLE_PATH)
    return parse_attack_bundle(bundle)


def test_r10_stix_bundle_exists():
    """Local cache of the STIX bundle must exist."""
    assert BUNDLE_PATH.is_file(), f"STIX bundle not found at {BUNDLE_PATH}"


def test_r10_stix_loading(attack_maps):
    """Parsed bundle contains a large technique -> tactic mapping."""
    technique_to_tactics = attack_maps["technique_to_tactics"]
    assert len(technique_to_tactics) > 500
    assert "T1059.001" in technique_to_tactics
    assert "execution" in technique_to_tactics["T1059.001"]


def test_r10_stix_tactics_extracted(attack_maps):
    """All 14 canonical tactics are present in the parsed bundle."""
    tactic_shortname_to_id = attack_maps["tactic_shortname_to_id"]
    for shortname in TACTIC_MAP.keys():
        assert shortname in tactic_shortname_to_id
        assert tactic_shortname_to_id[shortname] == TACTIC_MAP[shortname]


def test_r10_stix_technique_to_tactic_ids(attack_maps):
    """Techniques map to TA identifiers as well as phase names."""
    technique_to_tactic_ids = attack_maps["technique_to_tactic_ids"]
    assert "T1059.001" in technique_to_tactic_ids
    assert "TA0002" in technique_to_tactic_ids["T1059.001"]


def test_r10_stix_deterministic_order(attack_maps):
    """First tactic in kill_chain_phases is deterministic for a technique."""
    technique_to_tactics = attack_maps["technique_to_tactics"]
    first = technique_to_tactics["T1059.001"][0]
    # Reload and re-parse to ensure determinism.
    bundle = load_attack_bundle(BUNDLE_PATH)
    maps2 = parse_attack_bundle(bundle)
    assert maps2["technique_to_tactics"]["T1059.001"][0] == first
