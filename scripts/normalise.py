#!/usr/bin/env python3
"""scripts/normalise.py - CLI entry point for telemetry Parquet normalisation pipeline.

Usage:
    soc-agent normalise --input-source <src> --output-dataset <slug> --schema-version events_v1
    python scripts/normalise.py --input-source <src> --output-path <path> --validate
"""

from __future__ import annotations

import sys
from typing import List, Optional

from soc_agent.cli import run_normalise


def main(argv: Optional[List[str]] = None) -> int:
    return int(run_normalise(argv))


if __name__ == "__main__":
    sys.exit(main())
