"""Garage S3 Object Storage Client and streaming Parquet loader.

Provides GarageS3Source with chunked Parquet streaming to enforce zero-footprint
invariants (< 500 MB peak RSS, zero raw logs dumped to disk on VPS .6).
"""

from __future__ import annotations

import io
import logging
import os
from pathlib import Path
from typing import Any, Iterator, List, Optional

import boto3
from botocore.config import Config

logger = logging.getLogger("nlp_soc.s3")

DEFAULT_GARAGE_ENDPOINT = "http://10.20.0.6:3900"
DEFAULT_GARAGE_BUCKET = "soc-telemetry"


class S3RangeReader(io.RawIOBase):
    """Seekable read-only stream backed by S3 HTTP Range requests.

    Enables streaming Parquet reader (e.g. PyArrow ParquetFile) to fetch only
    metadata footer and individual row groups on demand without downloading
    the full object.
    """

    def __init__(
        self,
        s3_client: Any,
        bucket: str,
        key: str,
        file_size: Optional[int] = None,
    ) -> None:
        self.s3_client = s3_client
        self.bucket = bucket
        self.key = key
        if file_size is None:
            head = self.s3_client.head_object(Bucket=bucket, Key=key)
            self.file_size = int(head["ContentLength"])
        else:
            self.file_size = file_size
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._position = offset
        elif whence == io.SEEK_CUR:
            self._position += offset
        elif whence == io.SEEK_END:
            self._position = self.file_size + offset
        else:
            raise ValueError(f"Invalid whence argument: {whence}")
        self._position = max(0, min(self._position, self.file_size))
        return self._position

    def readinto(self, b: Any) -> int:
        if self._position >= self.file_size:
            return 0
        length = len(b)
        end = min(self._position + length - 1, self.file_size - 1)
        resp = self.s3_client.get_object(
            Bucket=self.bucket,
            Key=self.key,
            Range=f"bytes={self._position}-{end}",
        )
        data = resp["Body"].read()
        n = len(data)
        b[:n] = data
        self._position += n
        return n

    def read(self, size: int = -1) -> bytes:
        if self._position >= self.file_size:
            return b""
        end = self.file_size - 1 if size < 0 else min(self._position + size - 1, self.file_size - 1)
        resp = self.s3_client.get_object(
            Bucket=self.bucket,
            Key=self.key,
            Range=f"bytes={self._position}-{end}",
        )
        data = resp["Body"].read()
        self._position += len(data)
        return bytes(data)


class GarageS3Source:
    """Streams datasets from self-hosted Garage S3 cluster.

    Supports chunked byte streaming and PyArrow batch streaming to ensure
    peak RSS < 500 MB without local disk persistence.
    """

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        bucket_name: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.endpoint_url = (
            endpoint_url or os.environ.get("GARAGE_S3_ENDPOINT") or DEFAULT_GARAGE_ENDPOINT
        )
        self.access_key = access_key or os.environ.get("GARAGE_ACCESS_KEY")
        self.secret_key = secret_key or os.environ.get("GARAGE_SECRET_KEY")
        self.bucket_name = (
            bucket_name or os.environ.get("GARAGE_S3_BUCKET") or DEFAULT_GARAGE_BUCKET
        )
        self._client = client

    @property
    def client(self) -> Any:
        """Returns or creates the underlying boto3 S3 client."""
        if self._client is not None:
            return self._client

        if not self.access_key or not self.secret_key:
            raise ValueError(
                "GARAGE_ACCESS_KEY and GARAGE_SECRET_KEY environment variables are required "
                "to connect to Garage S3."
            )

        self._client = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key,
            config=Config(
                signature_version="s3v4",
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )
        return self._client

    def get_object_size(self, bucket: Optional[str] = None, key: str = "") -> int:
        """Returns object size in bytes."""
        b = bucket or self.bucket_name
        head = self.client.head_object(Bucket=b, Key=key)
        return int(head["ContentLength"])

    def object_exists(self, bucket: Optional[str] = None, key: str = "") -> bool:
        """Checks if object exists in S3."""
        b = bucket or self.bucket_name
        try:
            self.client.head_object(Bucket=b, Key=key)
            return True
        except Exception:
            return False

    def list_objects(self, bucket: Optional[str] = None, prefix: str = "") -> List[str]:
        """Lists object keys with given prefix."""
        b = bucket or self.bucket_name
        paginator = self.client.get_paginator("list_objects_v2")
        keys = []
        for page in paginator.paginate(Bucket=b, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        return keys

    def stream_chunks(
        self,
        bucket: Optional[str] = None,
        key: str = "",
        chunk_size: int = 8 * 1024 * 1024,
    ) -> Iterator[bytes]:
        """Streams raw bytes in chunks from S3 response Body without downloading to disk."""
        b = bucket or self.bucket_name
        resp = self.client.get_object(Bucket=b, Key=key)
        body = resp["Body"]
        while True:
            chunk = body.read(chunk_size)
            if not chunk:
                break
            yield chunk

    def iter_parquet_batches(
        self,
        bucket: Optional[str] = None,
        key: str = "",
        batch_size: int = 10000,
        columns: Optional[List[str]] = None,
    ) -> Iterator[Any]:
        """Streams PyArrow RecordBatches from S3 object via HTTP Range requests.

        Does not materialize the entire object in memory or on disk.
        """
        import pyarrow.parquet as pq

        b = bucket or self.bucket_name
        reader = S3RangeReader(self.client, bucket=b, key=key)
        parquet_file = pq.ParquetFile(reader)

        for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
            yield batch

    def iter_parquet_dataframes(
        self,
        bucket: Optional[str] = None,
        key: str = "",
        batch_size: int = 10000,
        columns: Optional[List[str]] = None,
    ) -> Iterator[Any]:
        """Streams pandas DataFrames converted from chunked PyArrow batches."""
        for batch in self.iter_parquet_batches(
            bucket=bucket,
            key=key,
            batch_size=batch_size,
            columns=columns,
        ):
            yield batch.to_pandas()

    def upload_file(
        self,
        local_path: str | Path,
        bucket: Optional[str] = None,
        key: Optional[str] = None,
    ) -> None:
        """Uploads a local file to S3."""
        p = Path(local_path)
        b = bucket or self.bucket_name
        k = key or p.name
        self.client.upload_file(str(p), b, k)
        logger.info("Uploaded %s to s3://%s/%s", p, b, k)

    def upload_bytes(
        self,
        data: bytes,
        bucket: Optional[str] = None,
        key: str = "",
    ) -> None:
        """Uploads raw bytes to S3 object."""
        b = bucket or self.bucket_name
        self.client.put_object(Bucket=b, Key=key, Body=data)
        logger.info("Uploaded %d bytes to s3://%s/%s", len(data), b, key)

    def download_file(
        self,
        bucket: Optional[str] = None,
        key: str = "",
        local_destination: str | Path = "",
    ) -> Path:
        """Downloads S3 object to local destination with safety logging."""
        b = bucket or self.bucket_name
        dest = Path(local_destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading s3://%s/%s -> %s", b, key, dest)
        self.client.download_file(b, key, str(dest))
        return dest


def get_garage_s3_client(
    endpoint_url: Optional[str] = None,
    access_key: Optional[str] = None,
    secret_key: Optional[str] = None,
) -> Any:
    """Initializes a boto3 S3 client targeted at Garage S3 cluster."""
    source = GarageS3Source(
        endpoint_url=endpoint_url,
        access_key=access_key,
        secret_key=secret_key,
    )
    return source.client


def fetch_dataset_from_garage(
    bucket_name: str,
    remote_key: str,
    local_destination: str | Path,
    client: Optional[Any] = None,
) -> Path:
    """Downloads a dataset file from Garage S3 to an ephemeral local path."""
    source = GarageS3Source(bucket_name=bucket_name, client=client)
    return source.download_file(
        bucket=bucket_name, key=remote_key, local_destination=local_destination
    )
