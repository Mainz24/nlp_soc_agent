#!/usr/bin/env python3
"""scripts/label_tactics.py - CLI entry point for ATT&CK tactic labeling pipeline.

Lightweight wrapper around soc_agent.labeling.runner.

Usage:
    soc-agent label-tactics \
        --input-parquet kaggle:mainz24/soc-dsl-parquet/events_v1/ \
        --output-dataset kaggle:mainz24/soc-dsl-parquet \
        --schema-version events_v1_labeled \
        --stix-bundle data/attack/enterprise-attack.json \
        --min-samples-per-tactic 100 \
        --balance-strategy oversample_undersample \
        --top-k 5
"""

from __future__ import annotations

import sys

from soc_agent.labeling.runner import (
    build_parser,
    main,
    read_input_parquet,
    resolve_input_parquet,
    run_label_tactics,
)

__all__ = [
    "build_parser",
    "main",
    "read_input_parquet",
    "resolve_input_parquet",
    "run_label_tactics",
]

if __name__ == "__main__":
    sys.exit(main())
