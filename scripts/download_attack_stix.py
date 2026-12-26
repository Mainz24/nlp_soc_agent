#!/usr/bin/env python3
"""scripts/download_attack_stix.py - Download/cache MITRE ATT&CK STIX v15 bundle.

Usage:
    uv run python scripts/download_attack_stix.py [--output data/attack/enterprise-attack.json]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

from soc_agent.labeling.stix_loader import (
    ATTACK_STIX_URL,
    load_attack_bundle,
    save_attack_bundle_cache,
)

logging.basicConfig(
    level=logging.INFO,
    format="[ATT&CK-DOWNLOAD] %(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("download_attack_stix")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and cache the MITRE ATT&CK STIX v15 bundle."
    )
    parser.add_argument(
        "--output",
        default="data/attack/enterprise-attack.json",
        help="Output path for the cached STIX bundle",
    )
    parser.add_argument(
        "--url",
        default=ATTACK_STIX_URL,
        help="URL to the enterprise-attack.json STIX bundle",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing cache file",
    )
    args = parser.parse_args(argv)

    output_path = Path(args.output)
    if output_path.exists() and not args.force:
        logger.info("STIX bundle already cached at %s; use --force to re-download", output_path)
        return 0

    try:
        bundle = load_attack_bundle(bundle_path=args.url, use_cache=False)
        save_attack_bundle_cache(bundle, output_path)
        logger.info("Successfully cached ATT&CK STIX bundle at %s", output_path)
        return 0
    except Exception as e:
        logger.error("Failed to download/cache STIX bundle: %s", e, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
