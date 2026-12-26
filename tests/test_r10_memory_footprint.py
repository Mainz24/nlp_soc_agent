"""Memory footprint test for R10: peak RSS < 500 MB on 1M synthetic events."""

import gc
import tracemalloc

import pandas as pd
import pytest

from soc_agent.labeling.class_balancer import balance_classes
from soc_agent.labeling.schema_labeled import EventsV1LabeledSchema
from soc_agent.labeling.stix_loader import load_attack_maps
from soc_agent.labeling.tactic_mapper import label_tactics
from soc_agent.labeling.top_k_techniques import extract_top_k_techniques


def _make_synthetic_events(n: int, technique_to_tactics: dict) -> pd.DataFrame:
    """Generate a minimal events_v1-like DataFrame with repeating techniques."""
    known_techniques = list(technique_to_tactics.keys())[:20]
    techniques = [known_techniques[i % len(known_techniques)] for i in range(n)]
    return pd.DataFrame(
        {
            "event_id": [f"evt_{i:08d}" for i in range(n)],
            "ts": pd.date_range("2024-01-01", periods=n, freq="ms"),
            "host": ["host-a"] * n,
            "image": ["cmd.exe"] * n,
            "cmdline": ["cmd.exe"] * n,
            "parent_image": ["explorer.exe"] * n,
            "hashes": [None] * n,
            "src_ip": [None] * n,
            "dst_ip": [None] * n,
            "session_id": ["session-a"] * n,
            "label_technique": techniques,
        }
    )


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_r10_memory_footprint_1m_events():
    """Run the labeling pipeline on events in chunks and assert peak RSS < 500 MB."""
    attack_maps = load_attack_maps("data/attack/enterprise-attack.json")
    technique_to_tactics = attack_maps["technique_to_tactics"]

    gc.collect()
    tracemalloc.start()

    chunk_size = 100_000
    total_events = 1_000_000
    for _i in range(0, total_events, chunk_size):
        df_chunk = _make_synthetic_events(chunk_size, technique_to_tactics)
        labeled = label_tactics(df_chunk, technique_to_tactics)
        labeled = extract_top_k_techniques(labeled, k=5)
        balanced = balance_classes(labeled, min_samples=100, max_multiplier=10)
        EventsV1LabeledSchema.validate(balanced)
        del df_chunk, labeled, balanced
        gc.collect()

    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_mem / (1024 * 1024)

    assert peak_mb < 500.0, f"Peak RSS {peak_mb:.2f} MB exceeded 500 MB limit"
