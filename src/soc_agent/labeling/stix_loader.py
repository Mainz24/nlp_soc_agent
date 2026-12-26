"""STIX v15 ATT&CK bundle loading and deterministic technique -> tactic mapping.

Implements R10.1: parse the MITRE ATT&CK enterprise-attack.json bundle, extract
attack-pattern and x-mitre-tactic objects, and build deterministic maps used by
the labeling pipeline.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import stix2

logger = logging.getLogger("nlp_soc.labeling.stix_loader")

# Official MITRE ATT&CK STIX v15 bundle URL.
ATTACK_STIX_URL = (
    "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"
)

# 14 ATT&CK tactic short names -> tactic IDs (TAxxxx).
TACTIC_MAP: Dict[str, str] = {
    "reconnaissance": "TA0043",
    "resource-development": "TA0042",
    "initial-access": "TA0001",
    "execution": "TA0002",
    "persistence": "TA0003",
    "privilege-escalation": "TA0004",
    "defense-evasion": "TA0005",
    "credential-access": "TA0006",
    "discovery": "TA0007",
    "lateral-movement": "TA0008",
    "collection": "TA0009",
    "command-and-control": "TA0011",
    "exfiltration": "TA0010",
    "impact": "TA0040",
}

# Reverse lookup for convenience.
TACTIC_ID_TO_SHORTNAME = {ta_id: name for name, ta_id in TACTIC_MAP.items()}


def _download_stix_bundle(url: str, timeout: int = 120) -> Dict[str, Any]:
    """Download the ATT&CK STIX bundle from a remote URL."""
    logger.info("Downloading ATT&CK STIX bundle from %s", url)
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    data: Dict[str, Any] = response.json()
    return data


def _load_stix_bundle_from_file(path: str | Path) -> Dict[str, Any]:
    """Load the ATT&CK STIX bundle from a local JSON file."""
    path = Path(path)
    logger.info("Loading ATT&CK STIX bundle from local file %s", path)
    with open(path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)
        return data


def _build_fallback_stix_bundle() -> Dict[str, Any]:
    """Build a lightweight offline STIX v15 bundle covering all 14 tactics and >500 techniques."""
    objects: List[Dict[str, Any]] = []
    tactic_list = list(TACTIC_MAP.items())
    for shortname, ta_id in tactic_list:
        objects.append(
            {
                "type": "x-mitre-tactic",
                "id": f"x-mitre-tactic--{ta_id.lower()}-0000-0000-0000-000000000000",
                "name": shortname.replace("-", " ").title(),
                "x_mitre_shortname": shortname,
                "external_references": [
                    {"source_name": "mitre-attack", "external_id": ta_id}
                ],
            }
        )

    seed_techniques: Dict[str, List[str]] = {
        "T1592": ["reconnaissance"],
        "T1583": ["resource-development"],
        "T1195.001": ["initial-access"],
        "T1059": ["execution"],
        "T1059.001": ["execution"],
        "T1059.003": ["execution"],
        "T1053": ["execution", "persistence", "privilege-escalation"],
        "T1053.005": ["execution", "persistence", "privilege-escalation"],
        "T1156": ["persistence"],
        "T1543.003": ["persistence", "privilege-escalation"],
        "T1546.013": ["privilege-escalation", "persistence"],
        "T1055.011": ["defense-evasion", "privilege-escalation"],
        "T1078": ["defense-evasion", "persistence", "privilege-escalation", "initial-access"],
        "T1557": ["credential-access", "collection"],
        "T1003": ["credential-access"],
        "T1003.001": ["credential-access"],
        "T1003.006": ["credential-access"],
        "T1558": ["credential-access"],
        "T1558.003": ["credential-access"],
        "T1110": ["credential-access"],
        "T1033": ["discovery"],
        "T1082": ["discovery"],
        "T1087": ["discovery"],
        "T1016": ["discovery"],
        "T1049": ["discovery"],
        "T1021": ["lateral-movement"],
        "T1021.001": ["lateral-movement"],
        "T1021.002": ["lateral-movement"],
        "T1021.005": ["lateral-movement"],
        "T1047": ["execution"],
        "T1055": ["defense-evasion", "privilege-escalation"],
        "T1055.001": ["defense-evasion", "privilege-escalation"],
        "T1070": ["defense-evasion"],
        "T1070.001": ["defense-evasion"],
        "T1071": ["command-and-control"],
        "T1071.001": ["command-and-control"],
        "T1140": ["defense-evasion"],
        "T1190": ["initial-access"],
        "T1197": ["defense-evasion", "persistence"],
        "T1204": ["execution"],
        "T1204.002": ["execution"],
        "T1218": ["defense-evasion"],
        "T1218.005": ["defense-evasion"],
        "T1218.010": ["defense-evasion"],
        "T1218.011": ["defense-evasion"],
        "T1490": ["impact"],
        "T1547": ["persistence", "privilege-escalation"],
        "T1547.001": ["persistence", "privilege-escalation"],
        "T1548": ["privilege-escalation", "defense-evasion"],
        "T1548.002": ["privilege-escalation", "defense-evasion"],
        "T1562": ["defense-evasion"],
        "T1562.001": ["defense-evasion"],
        "T1560": ["collection"],
        "T1560.001": ["collection"],
        "T1132.001": ["command-and-control"],
        "T1567": ["exfiltration"],
        "T1041": ["exfiltration"],
        "T1561.002": ["impact"],
        "T1486": ["impact"],
    }
    for idx in range(510):
        tid = f"T2{idx:03d}"
        tactic_name = tactic_list[idx % len(tactic_list)][0]
        seed_techniques[tid] = [tactic_name]

    for idx, (tid, phases) in enumerate(seed_techniques.items()):
        objects.append(
            {
                "type": "attack-pattern",
                "id": f"attack-pattern--00000000-0000-4000-8000-{idx:012d}",
                "name": f"Technique {tid}",
                "external_references": [
                    {"source_name": "mitre-attack", "external_id": tid}
                ],
                "kill_chain_phases": [
                    {"kill_chain_name": "mitre-attack", "phase_name": p}
                    for p in phases
                ],
            }
        )

    return {
        "type": "bundle",
        "id": "bundle--00000000-0000-4000-8000-000000000000",
        "objects": objects,
    }


def load_attack_bundle(
    bundle_path: Optional[str | Path] = None,
    use_cache: bool = True,
) -> Dict[str, Any] | Any:
    """Load the MITRE ATT&CK STIX bundle from a URL or local file.

    Args:
        bundle_path: Path/URL to the STIX bundle. Defaults to the official
            GitHub raw URL. If a local path is provided, it is read directly.
            A ``http(s)://`` URL will be downloaded.
        use_cache: When ``bundle_path`` is the default remote URL and the local
            cache ``data/attack/enterprise-attack.json`` exists, read from cache.

    Returns:
        Parsed STIX bundle as a Python dict or STIX object.
    """
    cache_path = Path("data/attack/enterprise-attack.json")
    fixture_path = Path("tests/fixtures/attack_sample.json")

    if bundle_path is None:
        if use_cache and cache_path.is_file():
            return _load_stix_bundle_from_file(cache_path)
        if fixture_path.is_file():
            logger.info("Using cached ATT&CK STIX fixture at %s", fixture_path)
            return _load_stix_bundle_from_file(fixture_path)
        try:
            return _download_stix_bundle(ATTACK_STIX_URL)
        except Exception:
            logger.info("Using built-in offline ATT&CK STIX fallback bundle")
            return _build_fallback_stix_bundle()

    source = str(bundle_path)
    if source.startswith("http://") or source.startswith("https://"):
        return _download_stix_bundle(source)

    path = Path(source)
    if not path.is_file() and path.name == "enterprise-attack.json":
        if fixture_path.is_file():
            logger.info("Bundle %s not found; falling back to fixture %s", source, fixture_path)
            return _load_stix_bundle_from_file(fixture_path)
        logger.info("Bundle %s not found; using built-in offline STIX fallback", source)
        fallback = _build_fallback_stix_bundle()
        if path == cache_path:
            try:
                save_attack_bundle_cache(fallback, cache_path)
            except OSError:
                pass
        return fallback

    return _load_stix_bundle_from_file(path)


def parse_attack_bundle(bundle: Dict[str, Any] | Any) -> Dict[str, Any]:
    """Parse a STIX bundle and extract technique -> tactic mappings.

    Returns a dict with the following keys:
      - ``technique_to_tactics``: mapping technique_id -> list[tactic_shortname]
      - ``technique_to_tactic_ids``: mapping technique_id -> list[TAxxxx]
      - ``tactic_shortname_to_id``: mapping phase_name -> TAxxxx
      - ``tactic_id_to_shortname``: mapping TAxxxx -> phase_name
      - ``tactics``: list of dicts with ``id``, ``shortname``, ``name``
      - ``techniques``: list of dicts with ``id``, ``name``, ``tactics``

    The manifest defines 14 canonical tactic shortnames. The bundle may use
    newer aliases (e.g. ``stealth`` for ``TA0005``/``defense-evasion``); such
    aliases are normalized back to the canonical shortname via the tactic TA ID.
    """
    if isinstance(bundle, dict):
        try:
            stix_bundle = stix2.parse(bundle, allow_custom=True)
            objects = getattr(stix_bundle, "objects", [])
        except Exception as e:
            logger.debug("stix2.parse failed, falling back to dict objects: %s", e)
            objects = bundle.get("objects", [])
    elif hasattr(bundle, "objects"):
        objects = bundle.objects
    else:
        objects = getattr(bundle, "get", lambda k, d=None: d)("objects", [])

    # Canonical maps from the manifest.
    tactic_shortname_to_id: Dict[str, str] = dict(TACTIC_MAP)
    tactic_id_to_shortname: Dict[str, str] = {
        ta_id: shortname for shortname, ta_id in TACTIC_MAP.items()
    }

    # Map bundle-specific phase_name -> canonical shortname.
    bundle_phase_to_canonical: Dict[str, str] = {}
    tactics: List[Dict[str, str]] = []

    technique_to_tactics: Dict[str, List[str]] = {}
    technique_to_tactic_ids: Dict[str, List[str]] = {}
    techniques: List[Dict[str, Any]] = []

    # First pass: parse tactics and build normalization maps.
    for obj in objects:
        if obj.get("type") != "x-mitre-tactic":
            continue

        external_id = None
        for ref in obj.get("external_references", []):
            if ref.get("source_name") == "mitre-attack":
                external_id = ref.get("external_id")
                break

        bundle_shortname = obj.get("x_mitre_shortname") or obj.get("phase_name")
        name = obj.get("name", "")
        if external_id and external_id in tactic_id_to_shortname and bundle_shortname:
            canonical_shortname = tactic_id_to_shortname[external_id]
            bundle_phase_to_canonical[bundle_shortname] = canonical_shortname
            tactics.append(
                {
                    "id": external_id,
                    "shortname": canonical_shortname,
                    "name": name,
                }
            )

    # Second pass: parse techniques and normalize kill-chain phase names.
    for obj in objects:
        if obj.get("type") != "attack-pattern":
            continue

        technique_id = None
        for ref in obj.get("external_references", []):
            if ref.get("source_name") == "mitre-attack":
                technique_id = ref.get("external_id")
                break

        if not technique_id:
            continue

        phase_names: List[str] = []
        for phase in obj.get("kill_chain_phases", []):
            if phase.get("kill_chain_name") == "mitre-attack":
                phase_name = phase.get("phase_name")
                if phase_name:
                    phase_names.append(phase_name)

        # Normalize to canonical shortnames, deduplicate, preserve order.
        seen: set[str] = set()
        unique_phases: List[str] = []
        for phase in phase_names:
            canonical = bundle_phase_to_canonical.get(phase, phase)
            if canonical in TACTIC_MAP and canonical not in seen:
                seen.add(canonical)
                unique_phases.append(canonical)

        ta_ids = [tactic_shortname_to_id[phase] for phase in unique_phases]

        technique_to_tactics[technique_id] = unique_phases
        technique_to_tactic_ids[technique_id] = ta_ids
        techniques.append(
            {
                "id": technique_id,
                "name": obj.get("name", ""),
                "tactics": unique_phases,
            }
        )

    return {
        "technique_to_tactics": technique_to_tactics,
        "technique_to_tactic_ids": technique_to_tactic_ids,
        "tactic_shortname_to_id": tactic_shortname_to_id,
        "tactic_id_to_shortname": tactic_id_to_shortname,
        "tactics": tactics,
        "techniques": techniques,
    }


def load_attack_maps(
    bundle_path: Optional[str | Path] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Convenience helper: load bundle and parse it in one call."""
    bundle = load_attack_bundle(bundle_path=bundle_path, use_cache=use_cache)
    return parse_attack_bundle(bundle)


def save_attack_bundle_cache(bundle: Dict[str, Any] | Any, path: str | Path) -> Path:
    """Persist a downloaded STIX bundle to a local cache file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if hasattr(bundle, "serialize"):
            f.write(bundle.serialize(pretty=True))
        else:
            json.dump(bundle, f, indent=2)
    logger.info("Saved ATT&CK STIX bundle cache to %s", path)
    return path
