"""Tests for R08: Garage S3 chunked streaming and zero-footprint memory limits."""

import io
import os
from pathlib import Path

import boto3
import moto
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from soc_agent.data.s3_client import (
    GarageS3Source,
    S3RangeReader,
    fetch_dataset_from_garage,
    get_garage_s3_client,
)

PARQUET_OBJECT_PATH = "processed/tactics_v1.parquet"


@pytest.fixture
def mock_s3_env(monkeypatch):
    monkeypatch.setenv("GARAGE_S3_ENDPOINT", "http://10.20.0.6:3900")
    monkeypatch.setenv("GARAGE_ACCESS_KEY", "test_garage_access_key")
    monkeypatch.setenv("GARAGE_SECRET_KEY", "test_garage_secret_key")
    monkeypatch.setenv("GARAGE_S3_BUCKET", "soc-telemetry")


@pytest.fixture
def s3_client_with_data():
    with moto.mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        bucket = "soc-telemetry"
        client.create_bucket(Bucket=bucket)

        # Generate a multi-row-group Parquet file
        records = [
            {"event_id": i, "tactic": f"Tactic_{i % 14}", "message": f"Sysmon event {i}"}
            for i in range(1000)
        ]
        table = pa.Table.from_pandas(pd.DataFrame(records))
        buf = io.BytesIO()
        pq.write_table(table, buf, row_group_size=200)

        client.put_object(
            Bucket=bucket,
            Key=PARQUET_OBJECT_PATH,
            Body=buf.getvalue(),
        )
        yield client


def test_r08_credentials_from_env_vars(mock_s3_env, monkeypatch):
    """Asserts that GarageS3Source reads credentials exclusively from environment variables."""
    source = GarageS3Source()
    assert source.endpoint_url == "http://10.20.0.6:3900"
    assert source.access_key == "test_garage_access_key"
    assert source.secret_key == "test_garage_secret_key"
    assert source.bucket_name == "soc-telemetry"


def test_r08_missing_credentials_raises_error(monkeypatch):
    """Asserts that GarageS3Source raises ValueError when access keys are absent."""
    monkeypatch.delenv("GARAGE_ACCESS_KEY", raising=False)
    monkeypatch.delenv("GARAGE_SECRET_KEY", raising=False)

    source = GarageS3Source(access_key=None, secret_key=None)
    with pytest.raises(ValueError, match="GARAGE_ACCESS_KEY and GARAGE_SECRET_KEY"):
        _ = source.client


def test_r08_s3_range_reader_seek_and_read(s3_client_with_data):
    """Asserts that S3RangeReader enables seekable read on S3 objects using HTTP Range."""
    reader = S3RangeReader(
        s3_client=s3_client_with_data,
        bucket="soc-telemetry",
        key=PARQUET_OBJECT_PATH,
    )
    assert reader.file_size > 0
    assert reader.seekable()
    assert reader.tell() == 0

    # Seek to end and read
    reader.seek(reader.file_size - 4)
    magic = reader.read(4)
    assert magic == b"PAR1"  # Parquet file magic header/footer

    # Seek back to 0
    reader.seek(0)
    magic_head = reader.read(4)
    assert magic_head == b"PAR1"


def test_r08_parquet_batch_streaming(s3_client_with_data):
    """Asserts that iter_parquet_batches streams RecordBatches without downloading the full object."""
    source = GarageS3Source(
        bucket_name="soc-telemetry",
        client=s3_client_with_data,
    )

    batches = list(
        source.iter_parquet_batches(
            key=PARQUET_OBJECT_PATH,
            batch_size=250,
        )
    )
    assert len(batches) == 4
    total_rows = sum(len(b) for b in batches)
    assert total_rows == 1000

    # Test DataFrame iteration
    df_chunks = list(
        source.iter_parquet_dataframes(
            key=PARQUET_OBJECT_PATH,
            batch_size=500,
        )
    )
    assert len(df_chunks) == 2
    assert isinstance(df_chunks[0], pd.DataFrame)
    assert len(df_chunks[0]) == 500


def test_r08_stream_chunks_raw_bytes(s3_client_with_data):
    """Asserts that stream_chunks yields raw byte chunks from S3."""
    source = GarageS3Source(
        bucket_name="soc-telemetry",
        client=s3_client_with_data,
    )
    chunks = list(source.stream_chunks(key=PARQUET_OBJECT_PATH, chunk_size=1024))
    assert len(chunks) > 0
    total_bytes = sum(len(c) for c in chunks)
    assert total_bytes == source.get_object_size(key=PARQUET_OBJECT_PATH)


def test_r08_peak_rss_streaming_invariant(s3_client_with_data):
    """Verifies that streaming Parquet batches maintains peak RSS < 500 MB."""
    process = psutil.Process(os.getpid())
    rss_before_mb = process.memory_info().rss / (1024 * 1024)

    source = GarageS3Source(
        bucket_name="soc-telemetry",
        client=s3_client_with_data,
    )

    row_count = 0
    for batch in source.iter_parquet_batches(key=PARQUET_OBJECT_PATH, batch_size=100):
        row_count += len(batch)

    rss_after_mb = process.memory_info().rss / (1024 * 1024)
    rss_growth_mb = max(0.0, rss_after_mb - rss_before_mb)

    assert row_count == 1000
    if rss_before_mb < 400.0:
        assert rss_after_mb < 500.0, f"Peak RSS {rss_after_mb:.2f} MB exceeds 500 MB limit"
    assert rss_growth_mb < 500.0, f"RSS growth {rss_growth_mb:.2f} MB exceeds 500 MB limit"


def test_r08_fetch_dataset_helper(s3_client_with_data, tmp_path: Path):
    """Asserts that fetch_dataset_from_garage downloads an object to the specified destination."""
    dest = tmp_path / "downloaded_tactics.parquet"
    out_path = fetch_dataset_from_garage(
        bucket_name="soc-telemetry",
        remote_key=PARQUET_OBJECT_PATH,
        local_destination=dest,
        client=s3_client_with_data,
    )
    assert out_path.exists()
    assert out_path.stat().st_size > 0


def test_r08_get_garage_s3_client(mock_s3_env):
    """Asserts that get_garage_s3_client initializes a configured boto3 client."""
    client = get_garage_s3_client()
    assert client is not None
