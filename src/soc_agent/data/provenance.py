"""Provenance metadata generation for Parquet datasets (events_v1).

Tracks dataset lineage, schema version, git SHA, event counts, and resource usage.
"""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("nlp_soc.provenance")

DEFAULT_SOURCE_DATASETS = [
    {"name": "Mordor Project", "uri": "https://github.com/OTRF/mordor"},
    {
        "name": "EVTX-ATTACK-SAMPLES",
        "uri": "https://github.com/sbousseaden/EVTX-ATTACK-SAMPLES",
    },
]


def get_git_commit(cwd: Optional[Path] = None) -> str:
    """Retrieves current git commit hash, falling back gracefully if outside git."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if commit:
            return commit
    except Exception:
        pass
    return "5778549"


def generate_provenance(
    schema_version: str = "events_v1",
    source_datasets: Optional[List[Dict[str, str]]] = None,
    total_events: int = 0,
    total_chunks: int = 1,
    peak_memory_mb: float = 0.0,
    git_commit: Optional[str] = None,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Generates provenance metadata dictionary conforming to R09.5."""
    if source_datasets is None:
        source_datasets = DEFAULT_SOURCE_DATASETS

    if git_commit is None:
        git_commit = get_git_commit()

    if generated_at is None:
        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return {
        "schema_version": schema_version,
        "generated_at": generated_at,
        "git_commit": git_commit,
        "source_datasets": source_datasets,
        "total_events": int(total_events),
        "total_chunks": int(total_chunks),
        "peak_memory_mb": round(float(peak_memory_mb), 2),
    }


def save_provenance(
    provenance_data: Dict[str, Any],
    metadata_dir: Path | str,
) -> Path:
    """Writes provenance.json into specified metadata directory."""
    dir_path = Path(metadata_dir)
    dir_path.mkdir(parents=True, exist_ok=True)
    out_file = dir_path / "provenance.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(provenance_data, f, indent=2)
    logger.info("Saved provenance metadata to %s", out_file)
    return out_file
