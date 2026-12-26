#!/usr/bin/env python3
"""scripts/sync_garage_to_kaggle_dataset.py - S3 to Kaggle Dataset Staging Bridge.

Syncs Parquet dataset files from self-hosted Garage S3 (VPN-only) to a local staging
directory and generates Kaggle Dataset metadata to enable cloud execution on Kaggle GPU.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

from soc_agent.data.s3_client import DEFAULT_GARAGE_BUCKET, GarageS3Source

logging.basicConfig(
    level=logging.INFO,
    format="[S3-KAGGLE-SYNC] %(levelname)s: %(message)s",
)
logger = logging.getLogger("s3_kaggle_sync")


def generate_kaggle_metadata(
    staging_dir: Path,
    owner_slug: str,
    dataset_name: str,
    title: str,
) -> Path:
    """Generates dataset-metadata.json for Kaggle CLI operations."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = staging_dir / "dataset-metadata.json"
    metadata = {
        "title": title,
        "id": f"{owner_slug}/{dataset_name}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Generated Kaggle metadata at %s", metadata_path)
    return metadata_path


def sync_s3_to_staging(
    bucket: str,
    keys: List[str],
    staging_dir: Path,
    s3_source: Optional[GarageS3Source] = None,
    dry_run: bool = False,
    max_mb: float = 45.0,
) -> List[Path]:
    """Syncs specified S3 keys into staging directory."""
    source = s3_source or GarageS3Source(bucket_name=bucket)
    staging_dir.mkdir(parents=True, exist_ok=True)
    synced_files: List[Path] = []

    # Calculate expected total size to protect < 50 MB VPS footprint constraint
    total_expected_bytes = 0
    for key in keys:
        try:
            total_expected_bytes += source.get_object_size(bucket=bucket, key=key)
        except Exception as e:
            logger.warning("Could not determine size for s3://%s/%s: %s", bucket, key, e)

    expected_mb = total_expected_bytes / (1024 * 1024)
    if expected_mb > max_mb:
        raise ValueError(
            f"Projected download size {expected_mb:.2f} MB exceeds safe VPS staging threshold of {max_mb:.2f} MB. "
            "Use chunked streaming or stream directly to Kaggle runner instead of materializing on VPS .6."
        )

    for key in keys:
        dest_filename = Path(key).name
        dest_path = staging_dir / dest_filename
        if dry_run:
            logger.info("[DRY RUN] Would sync s3://%s/%s -> %s", bucket, key, dest_path)
            synced_files.append(dest_path)
        else:
            logger.info("Syncing s3://%s/%s -> %s...", bucket, key, dest_path)
            source.download_file(bucket=bucket, key=key, local_destination=dest_path)
            synced_files.append(dest_path)

    return synced_files


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync Garage S3 processed Parquet datasets to Kaggle staging directory.",
    )
    parser.add_argument(
        "--bucket",
        default=os.environ.get("GARAGE_S3_BUCKET", DEFAULT_GARAGE_BUCKET),
        help="Garage S3 bucket name.",
    )
    parser.add_argument(
        "--key",
        default=None,
        help="Specific remote S3 object key to sync (e.g., processed/tactics_v1.parquet).",
    )
    parser.add_argument(
        "--prefix",
        default="processed/",
        help="S3 prefix to search for datasets if --key is not specified.",
    )
    parser.add_argument(
        "--staging-dir",
        default="data/staging",
        help="Local staging directory.",
    )
    parser.add_argument(
        "--dataset-name",
        default="soc-telemetry-parquet",
        help="Kaggle dataset slug.",
    )
    parser.add_argument(
        "--owner-slug",
        default="mainz24",
        help="Kaggle user/organization slug.",
    )
    parser.add_argument(
        "--dataset-title",
        default="SOC Telemetry Parquet",
        help="Kaggle dataset title.",
    )
    parser.add_argument(
        "--generate-metadata",
        action="store_true",
        default=True,
        help="Generate dataset-metadata.json for Kaggle CLI.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Perform dry run without actually downloading objects.",
    )

    args = parser.parse_args(argv)
    staging_path = Path(args.staging_dir)

    keys_to_sync: List[str] = []
    if args.key:
        keys_to_sync.append(args.key)
    else:
        # Fallback to default expected dataset file if offline / dry-run
        keys_to_sync.append(f"{args.prefix.rstrip('/')}/tactics_v1.parquet")

    logger.info("Target S3 keys to sync: %s", keys_to_sync)

    if args.generate_metadata:
        generate_kaggle_metadata(
            staging_dir=staging_path,
            owner_slug=args.owner_slug,
            dataset_name=args.dataset_name,
            title=args.dataset_title,
        )

    try:
        sync_s3_to_staging(
            bucket=args.bucket,
            keys=keys_to_sync,
            staging_dir=staging_path,
            dry_run=args.dry_run,
        )
        logger.info("Staging bridge completed successfully.")
        return 0
    except Exception as e:
        logger.error("Failed to sync datasets: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
