"""ATT&CK tactic labeling from technique identifiers and recording metadata.

Implements R10.2 & R02.2: deterministic single-label tactic assignment giving
priority to valid recording/folder metadata (``record_tactic``), falling back to
the fixed MITRE ATT&CK kill-chain priority order.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from soc_agent.labeling.stix_loader import (
    TACTIC_ID_TO_SHORTNAME,
    TACTIC_MAP,
    load_attack_maps,
)

logger = logging.getLogger("nlp_soc.labeling.tactic_mapper")

KILL_CHAIN_PRIORITY: tuple[str, ...] = (
    "reconnaissance",
    "resource-development",
    "initial-access",
    "execution",
    "persistence",
    "privilege-escalation",
    "defense-evasion",
    "credential-access",
    "discovery",
    "lateral-movement",
    "collection",
    "command-and-control",
    "exfiltration",
    "impact",
)

_KILL_CHAIN_RANK: Dict[str, int] = {
    tactic: idx for idx, tactic in enumerate(KILL_CHAIN_PRIORITY)
}

_TACTIC_ALIASES: Dict[str, str] = {
    "c2": "command-and-control",
    "command-control": "command-and-control",
    "command-&-control": "command-and-control",
    "priv-esc": "privilege-escalation",
    "privesc": "privilege-escalation",
    "cred-access": "credential-access",
}

_DEFAULT_TECHNIQUE_TO_TACTICS: Optional[Dict[str, List[str]]] = None


def _get_default_technique_to_tactics() -> Dict[str, List[str]]:
    """Lazily load and cache the STIX technique -> tactics map."""
    global _DEFAULT_TECHNIQUE_TO_TACTICS
    if _DEFAULT_TECHNIQUE_TO_TACTICS is None:
        maps = load_attack_maps("data/attack/enterprise-attack.json", use_cache=True)
        _DEFAULT_TECHNIQUE_TO_TACTICS = dict(maps["technique_to_tactics"])
    return _DEFAULT_TECHNIQUE_TO_TACTICS


def normalize_tactic_name(
    raw_tactic: Optional[str],
    allow_benign: bool = False,
) -> Optional[str]:
    """Normalize a raw tactic string (shortname, TA ID, or folder title) to canonical form."""
    if raw_tactic is None or (isinstance(raw_tactic, float) and pd.isna(raw_tactic)):
        return None
    if not isinstance(raw_tactic, str):
        raw_tactic = str(raw_tactic)

    cleaned = raw_tactic.strip()
    if not cleaned:
        return None

    upper = cleaned.upper()
    if upper in TACTIC_ID_TO_SHORTNAME:
        return str(TACTIC_ID_TO_SHORTNAME[upper])

    slug = re.sub(r"[\s_]+", "-", cleaned.lower())
    slug = re.sub(r"-+", "-", slug).strip("-")
    if allow_benign and slug == "benign":
        return "benign"
    if slug in _TACTIC_ALIASES:
        slug = _TACTIC_ALIASES[slug]
    if slug in _KILL_CHAIN_RANK:
        return slug
    return None


def resolve_tactic(
    technique_id: Optional[str],
    record_tactic: Optional[str] = None,
    technique_to_tactics: Optional[Dict[str, List[str]]] = None,
) -> Optional[str]:
    """Resolve a single deterministic tactic from ``record_tactic`` or kill-chain priority.

    Priority (R02.2):
      1. If ``record_tactic`` normalizes to one of the 14 canonical ATT&CK tactics,
         return it immediately.
      2. Otherwise look up ``technique_id`` in ``technique_to_tactics`` (falling back
         to its parent technique ``Txxxx`` when a sub-technique is unmapped) and select
         the first tactic according to :data:`KILL_CHAIN_PRIORITY`.
    """
    norm_record = normalize_tactic_name(record_tactic, allow_benign=False)
    if norm_record is not None:
        return norm_record

    if technique_id is None or not isinstance(technique_id, str):
        return None

    tid = technique_id.strip()
    if not tid:
        return None
    if tid.lower() == "benign":
        return "benign"

    mapping = (
        technique_to_tactics
        if technique_to_tactics is not None
        else _get_default_technique_to_tactics()
    )
    tactics = mapping.get(tid.upper()) or mapping.get(tid)
    if not tactics and "." in tid:
        parent_tid = tid.split(".", 1)[0].upper()
        tactics = mapping.get(parent_tid)

    if not tactics:
        return None

    canonical_candidates = [
        norm
        for t in tactics
        if (norm := normalize_tactic_name(t, allow_benign=False)) is not None
    ]
    if not canonical_candidates:
        return tactics[0]

    return min(canonical_candidates, key=lambda t: _KILL_CHAIN_RANK[t])


def get_primary_tactic(
    technique_id: Optional[str],
    technique_to_tactics: Optional[Dict[str, List[str]]] = None,
    record_tactic: Optional[str] = None,
) -> Optional[str]:
    """Return the deterministic primary tactic for a technique via :func:`resolve_tactic`."""
    return resolve_tactic(
        technique_id=technique_id,
        record_tactic=record_tactic,
        technique_to_tactics=technique_to_tactics,
    )


def label_tactics(
    df: pd.DataFrame,
    technique_to_tactics: Optional[Dict[str, List[str]]] = None,
    technique_column: str = "label_technique",
    tactic_column: str = "label_tactic",
    record_tactic_column: Optional[str] = None,
    inplace: bool = False,
) -> pd.DataFrame:
    """Enrich a DataFrame with a deterministic single-label ``label_tactic``.

    Uses recording metadata (``record_tactic`` column or pre-populated canonical
    ``label_tactic`` from Mordor YAML / EVTX folder) when valid, otherwise resolves
    multi-tactic techniques via :data:`KILL_CHAIN_PRIORITY`.
    """
    if not inplace:
        df = df.copy()

    mapping = (
        technique_to_tactics
        if technique_to_tactics is not None
        else _get_default_technique_to_tactics()
    )
    known_techniques = set(mapping.keys())
    unknown_techniques: Set[str] = set()

    rec_col: Optional[str] = record_tactic_column
    if rec_col is None and "record_tactic" in df.columns:
        rec_col = "record_tactic"

    has_tech_col = technique_column in df.columns
    has_rec_col = bool(rec_col and rec_col in df.columns)
    has_existing_tactic = tactic_column in df.columns

    tech_values: List[Any] = df[technique_column].tolist() if has_tech_col else [None] * len(df)
    if has_rec_col and rec_col is not None:
        rec_values: List[Any] = df[rec_col].tolist()
    elif has_existing_tactic:
        rec_values = df[tactic_column].tolist()
    else:
        rec_values = [None] * len(df)

    resolved_tactics: List[Optional[str]] = []
    cache: Dict[tuple[Optional[str], Optional[str]], Optional[str]] = {}

    def _resolve_pair(raw_tech: Any, raw_rec_tactic: Any) -> Optional[str]:
        # Preserve explicit benign class
        if (
            isinstance(raw_tech, str) and raw_tech.strip().lower() == "benign"
        ) or (
            isinstance(raw_rec_tactic, str) and raw_rec_tactic.strip().lower() == "benign"
        ):
            return "benign"

        tid: Optional[str] = None
        if raw_tech is not None and not pd.isna(raw_tech):
            stripped = str(raw_tech).strip()
            if stripped:
                tid = stripped

        if tid is not None:
            parent_tid = tid.split(".", 1)[0].upper()
            if (
                tid not in known_techniques
                and tid.upper() not in known_techniques
                and parent_tid not in known_techniques
            ):
                unknown_techniques.add(tid)

        return resolve_tactic(
            technique_id=tid,
            record_tactic=None if pd.isna(raw_rec_tactic) else str(raw_rec_tactic),
            technique_to_tactics=mapping,
        )

    for raw_tech, raw_rec_tactic in zip(tech_values, rec_values, strict=True):
        if (raw_tech is None or isinstance(raw_tech, str)) and (
            raw_rec_tactic is None or isinstance(raw_rec_tactic, str)
        ):
            key = (raw_tech, raw_rec_tactic)
            if key in cache:
                resolved_tactics.append(cache[key])
            else:
                val = _resolve_pair(raw_tech, raw_rec_tactic)
                cache[key] = val
                resolved_tactics.append(val)
        else:
            resolved_tactics.append(_resolve_pair(raw_tech, raw_rec_tactic))

    df[tactic_column] = resolved_tactics

    if unknown_techniques:
        logger.warning(
            "Encountered %d unknown technique(s): %s",
            len(unknown_techniques),
            sorted(unknown_techniques)[:20],
        )

    return df


def get_unknown_techniques(
    df: pd.DataFrame,
    technique_to_tactics: Dict[str, List[str]],
    technique_column: str = "label_technique",
) -> List[str]:
    """Return sorted list of technique IDs present in ``df`` but absent from STIX."""
    known = set(technique_to_tactics.keys())
    present: Set[str] = set()
    for val in df[technique_column].dropna().astype(str):
        cleaned = val.strip()
        if not cleaned or cleaned.lower() == "benign":
            continue
        parent = cleaned.split(".", 1)[0].upper()
        if cleaned not in known and cleaned.upper() not in known and parent not in known:
            present.add(cleaned)
    return sorted(present)


def assert_all_tactics_covered(
    df: pd.DataFrame,
    tactic_column: str = "label_tactic",
) -> None:
    """Raise ``ValueError`` if any of the 14 canonical tactics is missing."""
    present = set(df[tactic_column].dropna().unique())
    missing = sorted(set(TACTIC_MAP.keys()) - present)
    if missing:
        raise ValueError(f"Missing ATT&CK tactic coverage: {missing}")


def build_tactic_index(technique_to_tactics: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Invert technique -> tactics mapping into tactic -> techniques."""
    index: Dict[str, List[str]] = {tactic: [] for tactic in TACTIC_MAP.keys()}
    for technique, tactics in technique_to_tactics.items():
        for tactic in tactics:
            if tactic in index:
                index[tactic].append(technique)
    return index
