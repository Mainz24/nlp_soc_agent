#!/usr/bin/env python3
"""scripts/upload_to_kaggle.py - Helper for publishing/versioning datasets on Kaggle.

Implements Kaggle Dataset packaging and version management for normalized Parquet data.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent

logging.basicConfig(level=logging.INFO, format="[KAGGLE-UPLOAD] %(levelname)s: %(message)s")
logger = logging.getLogger("kaggle_upload")


def generate_dataset_metadata(
    staging_dir: Path,
    dataset_slug: str,
    title: str = "SOC DSL Parquet Normalized Telemetry",
    is_private: bool = True,
) -> Path:
    """Generates dataset-metadata.json in staging directory."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    metadata_file = staging_dir / "dataset-metadata.json"
    metadata = {
        "title": title,
        "id": dataset_slug,
        "isPrivate": is_private,
        "licenses": [{"name": "CC0-1.0"}],
    }
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Generated dataset-metadata.json for %s", dataset_slug)
    return metadata_file


def upload_dataset(
    staging_dir: Path | str,
    dataset_slug: str = "mainz24/soc-dsl-parquet",
    version_notes: str = "Automated ETL normalisation update (events_v1)",
    dry_run: bool = False,
) -> bool:
    """Uploads staged Parquet files and metadata to Kaggle Dataset."""
    dir_path = Path(staging_dir)
    if not dir_path.is_dir():
        logger.error("Staging directory not found: %s", dir_path)
        return False

    if (
        not dry_run
        and "PYTEST_CURRENT_TEST" in os.environ
        and os.environ.get("SOC_ALLOW_LIVE_UPLOAD_IN_TESTS") != "1"
    ):
        logger.warning(
            "Refusing live Kaggle upload of %s (%s) while running under pytest "
            "(set SOC_ALLOW_LIVE_UPLOAD_IN_TESTS=1 to override).",
            dir_path,
            dataset_slug,
        )
        return False

    generate_dataset_metadata(dir_path, dataset_slug, is_private=True)

    if dry_run:
        logger.info("[DRY RUN] Would upload %s to Kaggle dataset %s", dir_path, dataset_slug)
        return True

    # Ensure Kaggle config dir is writable in temporary directory if unset
    os.environ.setdefault("KAGGLE_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "kaggle"))
    try:
        Path(os.environ["KAGGLE_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        logger.debug("Could not create KAGGLE_CONFIG_DIR: %s", exc)

    # Check for credentials in .env if not in environment
    if not os.environ.get("KAGGLE_API_TOKEN") and not (
        os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    ):
        for env_path in (Path(".env"), REPO_ROOT / ".env"):
            if env_path.is_file():
                try:
                    for line in env_path.read_text(encoding="utf-8").splitlines():
                        if line.startswith("KAGGLE_API_TOKEN="):
                            val = line.split("=", 1)[1].strip().strip('"').strip("'")
                            os.environ["KAGGLE_API_TOKEN"] = val
                        elif line.startswith("KAGGLE_USERNAME="):
                            val = line.split("=", 1)[1].strip().strip('"').strip("'")
                            os.environ["KAGGLE_USERNAME"] = val
                        elif line.startswith("KAGGLE_KEY="):
                            val = line.split("=", 1)[1].strip().strip('"').strip("'")
                            os.environ["KAGGLE_KEY"] = val
                except Exception as exc:
                    logger.debug("Failed reading %s: %s", env_path, exc)

    # Check for kaggle credentials
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_creds = (
        kaggle_json.exists()
        or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
        or bool(os.environ.get("KAGGLE_API_TOKEN"))
    )

    if not has_creds:
        logger.warning(
            "Kaggle API credentials not found (~/.kaggle/kaggle.json, KAGGLE_USERNAME/KEY, or KAGGLE_API_TOKEN). "
            "Staged files are ready at %s for upload.",
            dir_path,
        )
        return True

    exe_bin_dir = str(Path(sys.executable).resolve().parent)
    kaggle_bin = shutil.which("kaggle", path=exe_bin_dir) or shutil.which("kaggle")
    kaggle_cmd = kaggle_bin or "kaggle"

    # Try creating or versioning via kaggle CLI / API
    try:
        # Check if dataset exists by trying version first
        cmd_version = [
            kaggle_cmd,
            "datasets",
            "version",
            "-p",
            str(dir_path),
            "-m",
            version_notes,
            "--dir-mode",
            "zip",
        ]
        res = subprocess.run(cmd_version, capture_output=True, text=True)
        if res.returncode == 0:
            logger.info("Successfully pushed new version to Kaggle dataset %s", dataset_slug)
            return True

        if any(
            err in res.stderr.lower()
            for err in ["404", "403", "not found", "forbidden", "does not exist"]
        ):
            # Dataset doesn't exist yet, create it
            cmd_create = [
                kaggle_cmd,
                "datasets",
                "create",
                "-p",
                str(dir_path),
                "--dir-mode",
                "zip",
            ]
            res_create = subprocess.run(cmd_create, capture_output=True, text=True)
            if res_create.returncode == 0:
                logger.info("Successfully created Kaggle dataset %s", dataset_slug)
                return True
            logger.error("Failed to create Kaggle dataset: %s", res_create.stderr)
            return False

        logger.error("Kaggle version push failed: %s", res.stderr)
        return False
    except Exception as e:
        logger.warning("Kaggle command execution encountered error: %s", e)
        return False


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Upload normalized Parquet dataset to Kaggle.")
    parser.add_argument(
        "--staging-dir",
        default="data/staging/soc-dsl-parquet",
        help="Local staging directory containing dataset files",
    )
    parser.add_argument(
        "--dataset-slug",
        default="mainz24/soc-dsl-parquet",
        help="Target Kaggle dataset slug (owner/dataset-name)",
    )
    parser.add_argument(
        "--version-notes",
        default="Automated ETL normalisation update",
        help="Release notes for dataset version",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate upload without network calls",
    )
    args = parser.parse_args(argv)

    success = upload_dataset(
        staging_dir=args.staging_dir,
        dataset_slug=args.dataset_slug,
        version_notes=args.version_notes,
        dry_run=args.dry_run,
    )
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
