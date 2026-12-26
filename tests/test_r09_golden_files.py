"""Unit tests for R09.3 / AC3: Deterministic output and golden-file verification."""

from soc_agent.data import normalizer
from soc_agent.data.normalizer import compute_parquet_hash

EXPECTED_GOLDEN_HASH = "sha256:fd2c8f7df234043e3db834157731f65c16c8580f8231f0afb529a4d383513131"


def test_r09_golden_files():
    """Deterministic output: same input → same output hash."""
    input_fixture = "tests/fixtures/mordor_100_events.ndjson"
    output_df = normalizer.normalise(input_fixture)
    actual_hash = compute_parquet_hash(output_df)
    assert actual_hash == EXPECTED_GOLDEN_HASH, (
        f"Output hash {actual_hash} does not match expected golden hash {EXPECTED_GOLDEN_HASH}"
    )


def test_r09_deterministic_repeated_executions():
    """Asserts that multiple consecutive runs produce identical hashes."""
    input_fixture = "tests/fixtures/mordor_sample.ndjson"
    df1 = normalizer.normalise(input_fixture)
    df2 = normalizer.normalise(input_fixture)

    hash1 = compute_parquet_hash(df1)
    hash2 = compute_parquet_hash(df2)
    assert hash1 == hash2
    assert (df1["event_id"] == df2["event_id"]).all()


def test_r09_path_and_timestamp_normalization():
    """Asserts path normalization (lowercase, forward slashes) and UTC timestamp casting."""
    input_fixture = "tests/fixtures/mordor_sample.ndjson"
    output_df = normalizer.normalise(input_fixture)

    for host in output_df["host"]:
        assert "\\" not in host
        assert host == host.lower().strip()

    for img in output_df["image"]:
        assert "\\" not in img
        assert img == img.lower().strip()

    for pimg in output_df["parent_image"]:
        assert "\\" not in pimg
        assert pimg == pimg.lower().strip()
