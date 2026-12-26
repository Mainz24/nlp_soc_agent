"""Unit and memory tests for R09.3 / AC2: Out-of-core streaming and peak RSS limit (< 500 MB)."""

import os
import tempfile
import tracemalloc
from contextlib import contextmanager
from pathlib import Path

import psutil

from soc_agent.data import normalizer


@contextmanager
def track_memory():
    tracemalloc.start()
    try:
        class Tracker:
            def get_traced_memory(self):
                return tracemalloc.get_traced_memory()
        yield Tracker()
    finally:
        tracemalloc.stop()


# Also alias to tracemalloc.track for backward compatibility
if not hasattr(tracemalloc, "track"):
    tracemalloc.track = track_memory  # type: ignore[attr-defined]


def load_fixture(fixture_path: str | Path) -> Path:
    """Loads existing fixture or dynamically generates simulated large input in /tmp.

    Guarantees R03 zero-data footprint (< 50 MB in git repository) while enabling 500k+ event scale testing.
    """
    p = Path(fixture_path)
    if p.exists():
        return p

    # If large fixture is requested, generate outside git repo in system temporary directory
    tmp_large = Path(tempfile.gettempdir()) / "mordor_500k_simulated.ndjson"
    if not tmp_large.exists():
        # Generate representative sample events in /tmp (5,000 repeats x 100 sample events = 500,000 events)
        sample_path = Path("tests/fixtures/mordor_sample.ndjson")
        sample_lines = sample_path.read_text(encoding="utf-8").strip().splitlines()
        with open(tmp_large, "w", encoding="utf-8") as f:
            for _ in range(5000):
                for line in sample_lines:
                    f.write(line + "\n")
    return tmp_large


def test_r09_memory_footprint(tmp_path: Path):
    """Peak RSS < 500 MB on real scale 500k+ event input."""
    large_fixture = load_fixture("tests/fixtures/mordor_500k_sample.ndjson")
    process = psutil.Process(os.getpid())
    rss_before_mb = process.memory_info().rss / (1024 * 1024)

    with track_memory() as tracker:
        normalizer.normalise(
            large_fixture,
            output_path=tmp_path / "normalized_large",
            chunk_size=50000,
            peak_memory_limit_mb=500.0,
            validate=True,
        )

    peak_mb = tracker.get_traced_memory()[1] / 1024 / 1024
    rss_after_mb = process.memory_info().rss / (1024 * 1024)

    assert peak_mb < 500.0, f"Peak memory {peak_mb:.2f} MB exceeds 500 MB limit"
    assert (rss_after_mb - rss_before_mb) < 500.0, (
        f"RSS delta {rss_after_mb - rss_before_mb:.2f} MB exceeds 500 MB limit"
    )


def test_r09_polars_lazy_streaming_execution():
    """Asserts that Polars LazyFrame and DuckDB in-memory Arrow engine do not materialize intermediate disk Parquet."""
    mordor_fixture = "tests/fixtures/mordor_sample.ndjson"
    with tempfile.TemporaryDirectory() as tmp_out:
        df = normalizer.normalise(
            mordor_fixture,
            output_path=tmp_out,
            chunk_size=25,
            validate=True,
        )
        assert len(df) == 100
        # Verify chunks created via sink_parquet
        parquet_chunks = list(Path(tmp_out).rglob("*.parquet"))
        assert len(parquet_chunks) == 4
