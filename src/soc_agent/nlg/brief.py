"""Incident-brief NLG primitives for R22 (Kaggle Benchmarks Model Proxy).

Pure building blocks with no network I/O so they can be unit-tested offline:
prompt/schema, grounding validator, deterministic stratified sample selection,
and a cheapest-flash model picker.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

LABEL2ID: dict[str, int] = {
    "execution": 0,
    "persistence": 1,
    "privilege-escalation": 2,
    "defense-evasion": 3,
    "credential-access": 4,
    "discovery": 5,
    "lateral-movement": 6,
    "benign": 7,
}
ID2LABEL: dict[int, str] = {idx: name for name, idx in LABEL2ID.items()}
CLASS_NAMES: tuple[str, ...] = tuple(ID2LABEL[i] for i in range(len(ID2LABEL)))
NUM_CLASSES: int = len(CLASS_NAMES)

# Classes 0..5 -> 4 samples, classes 6..7 -> 3 samples: 6*4 + 2*3 = 30.
PER_CLASS_CAPS: tuple[int, ...] = (4, 4, 4, 4, 4, 4, 3, 3)
TOTAL_SAMPLES: int = sum(PER_CLASS_CAPS)

SUMMARY_MAX_CHARS: int = 400
EVIDENCE_MIN_CHARS: int = 8
EVIDENCE_MAX: int = 5
ACTIONS_MAX: int = 5


class IncidentBrief(BaseModel):
    """Pydantic schema for the LLM-generated incident brief (JSON-only contract)."""

    summary: str = Field(description="Executive summary of the incident, <= 400 characters.")
    tactic: str = Field(
        description="Predicted tactic name; must equal the provided predicted_tactic."
    )
    evidence: list[str] = Field(description="1..5 short verbatim quotes from the event text.")
    recommended_actions: list[str] = Field(description="1..5 concrete, ordered response steps.")


def _collapse_whitespace(value: str) -> str:
    """Collapse all runs of whitespace to single spaces and strip the ends."""
    return " ".join(str(value).split())


def normalize_text(value: str) -> str:
    """Casefold + whitespace-normalize a string for evidence substring matching."""
    return _collapse_whitespace(value).casefold()


def strip_code_fences(raw: str) -> str:
    """Remove a single surrounding markdown code fence (`` ```...``` ``) if present."""
    s = str(raw).strip()
    lines = s.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def parse_brief_json(raw: str) -> dict[str, Any]:
    """Parse the raw LLM response into a dict, stripping code fences.

    Raises ``ValueError`` on non-JSON or non-object responses.
    """
    s = strip_code_fences(raw)
    try:
        obj = json.loads(s)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Response is not valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("Response JSON must be a JSON object, not an array or scalar.")
    return obj


def validate_brief(
    obj: Mapping[str, Any],
    *,
    text: str,
    predicted_tactic: str,
) -> tuple[bool, list[str]]:
    """Validate a parsed brief against the R03 schema + grounding rules.

    Returns ``(valid, errors)`` where ``errors`` lists human-readable reasons.
    """
    errors: list[str] = []

    try:
        brief = IncidentBrief.model_validate(obj)
    except Exception as exc:  # pydantic.ValidationError
        return False, [f"schema error: {exc}"]

    if brief.tactic != predicted_tactic:
        errors.append(f"tactic mismatch: got {brief.tactic!r}, expected {predicted_tactic!r}")

    if not brief.summary.strip():
        errors.append("summary is empty or whitespace-only")
    elif len(brief.summary) > SUMMARY_MAX_CHARS:
        errors.append(f"summary too long: {len(brief.summary)} > {SUMMARY_MAX_CHARS}")

    if not (1 <= len(brief.evidence) <= EVIDENCE_MAX):
        errors.append(f"evidence count {len(brief.evidence)} outside [1, {EVIDENCE_MAX}]")

    norm_text = normalize_text(text)
    for i, ev in enumerate(brief.evidence):
        nev = normalize_text(ev)
        if len(nev) < EVIDENCE_MIN_CHARS:
            errors.append(
                f"evidence[{i}] too short (< {EVIDENCE_MIN_CHARS} chars after normalization)"
            )
        elif nev not in norm_text:
            errors.append(f"evidence[{i}] is not a verbatim substring of the event text")

    if not (1 <= len(brief.recommended_actions) <= ACTIONS_MAX):
        errors.append(
            f"recommended_actions count {len(brief.recommended_actions)} outside [1, {ACTIONS_MAX}]"
        )

    return (len(errors) == 0), errors


SYSTEM_PROMPT: str = (
    "You are a SOC analyst assistant. Given a single security event log line, produce a "
    "concise structured incident brief. Respond with ONLY a single JSON object — no prose, "
    "no markdown fences, no trailing commentary. The JSON object must have exactly these keys:\n"
    '{"summary": string, "tactic": string, "evidence": [string, ...], '
    '"recommended_actions": [string, ...]}\n'
    "Constraints:\n"
    '- "tactic" must equal the predicted tactic given to you, verbatim.\n'
    '- "evidence" must contain 1..5 SHORT VERBATIM quotes copied word-for-word from the '
    "provided event text (each at least 8 characters after whitespace normalization).\n"
    '- "recommended_actions" must contain 1..5 concrete, actionable next steps.\n'
    '- "summary" is a 1-3 sentence executive summary (<= 400 characters).\n'
    "Respond in English."
)


def build_user_prompt(text: str, predicted_tactic: str, prob: float) -> str:
    """Build the user prompt containing the event text + predicted tactic (not y_true)."""
    return (
        "Event text:\n"
        f"{text}\n\n"
        f"Predicted tactic: {predicted_tactic} (model confidence {float(prob):.4f})\n\n"
        "Generate the incident brief as a single JSON object per the instructions."
    )


def build_messages(
    text: str,
    predicted_tactic: str,
    prob: float,
) -> list[dict[str, str]]:
    """Build the full system + user message list for the chat completion."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(text, predicted_tactic, prob)},
    ]


def _lookup_tactics_row(tactics_df: pd.DataFrame, idx: int) -> pd.Series:
    """Return the tactics row for a given OOF ``idx``.

    ``idx`` is the positional row index into ``tactics_v1.parquet``. If the frame already
    carries an ``idx`` column, match on it instead (for synthetic test frames).
    """
    if "idx" in tactics_df.columns:
        match = tactics_df.loc[tactics_df["idx"] == idx]
        if len(match) == 0:
            raise KeyError(f"tactics idx {idx} not found")
        return match.iloc[0]
    return tactics_df.iloc[idx]


def select_stratified_samples(
    oof_df: pd.DataFrame,
    tactics_df: pd.DataFrame,
    *,
    seed: int = 42,
    per_class: Sequence[int] = PER_CLASS_CAPS,
    k: int = 1,
    fold: int = 0,
) -> list[dict[str, Any]]:
    """Deterministically select up to ``per_class[label]`` rows per predicted tactic.

    Selects from OOF rows with ``k``/``fold`` matching the given values, grouped by
    ``y_pred``, taking the first rows after a seeded shuffle of each class's rows (sorted
    by ``idx`` first for stability). ``prob`` is ``max(proba)``; ``text`` (plus ``host``/
    ``ts`` if present) is joined from ``tactics_df`` by positional ``idx``.
    """
    required_oof = ("k", "fold", "idx", "y_pred", "proba")
    missing = [c for c in required_oof if c not in oof_df.columns]
    if missing:
        raise ValueError(f"OOF DataFrame missing required column(s): {missing}")
    if "text" not in tactics_df.columns:
        raise ValueError("tactics DataFrame missing required column 'text'")

    caps = list(per_class)
    if len(caps) != NUM_CLASSES:
        raise ValueError(f"per_class must have {NUM_CLASSES} entries, got {len(caps)}.")

    sub = oof_df[(oof_df["k"] == k) & (oof_df["fold"] == fold)]
    if len(sub) == 0:
        raise ValueError(f"No OOF rows for k={k}, fold={fold}.")

    proba_map: dict[int, list[float]] = {}
    for idx_val, proba in zip(sub["idx"], sub["proba"], strict=True):
        proba_map[int(idx_val)] = [float(p) for p in proba]

    rng = random.Random(seed)
    picked: list[tuple[int, int]] = []
    for label in range(NUM_CLASSES):
        mask = sub["y_pred"] == label
        idxs = sorted(int(v) for v in sub.loc[mask, "idx"].tolist())
        rng.shuffle(idxs)
        for idx in idxs[: int(caps[label])]:
            picked.append((idx, label))

    records: list[dict[str, Any]] = []
    for idx, label in picked:
        row = _lookup_tactics_row(tactics_df, idx)
        proba = proba_map[idx]
        record: dict[str, Any] = {
            "idx": int(idx),
            "predicted_tactic": ID2LABEL[label],
            "predicted_label": int(label),
            "prob": float(max(proba)) if proba else 0.0,
            "text": str(row["text"]),
        }
        if "host" in tactics_df.columns:
            host_val = row["host"]
            record["host"] = None if pd.isna(host_val) else str(host_val)
        if "ts" in tactics_df.columns:
            ts_val = row["ts"]
            record["ts"] = None if pd.isna(ts_val) else str(ts_val)
        records.append(record)

    return records


_FLASH_HINTS: tuple[str, ...] = (
    "flash",
    "haiku",
    "mini",
    "nano",
    "lite",
    "small",
    "turbo",
    "compact",
    "cheap",
)
_PREMIUM_HINTS: tuple[str, ...] = (
    "pro",
    "ultra",
    "max",
    "opus",
    "frontier",
    "reasoning",
    "preview",
    "o1",
    "o3",
    "large",
)


def is_flash_model(model_id: str) -> bool:
    """Return ``True`` if the model id looks like a flash-tier model."""
    return "flash" in str(model_id).lower()


def pick_flash_model(model_ids: Sequence[str], *, require_flash: bool = False) -> str:
    """Pick the cheapest flash-tier model from a list of model ids.

    Tiered preference: (1) ``google/gemini-3.5-flash-lite`` if present, (2) any
    ``flash-lite`` model, (3) any ``flash`` model, (4) cheapest overall (unless
    ``require_flash``). Deterministic: ties broken by shorter id then lexicographic.
    """
    ids = [str(m).strip() for m in model_ids if str(m).strip()]
    if not ids:
        raise ValueError("No model IDs available to pick from.")

    if "google/gemini-3.5-flash-lite" in ids:
        return "google/gemini-3.5-flash-lite"

    flash_lite_ids = [m for m in ids if "flash-lite" in str(m).lower()]
    if flash_lite_ids:
        return sorted(flash_lite_ids, key=lambda m: (len(m), m))[0]

    flash_ids = [m for m in ids if is_flash_model(m)]
    if flash_ids:
        pool = flash_ids
    elif require_flash:
        raise ValueError(f"No flash-tier model found among {ids}.")
    else:
        pool = ids

    def _rank(model_id: str) -> tuple[int, int, str]:
        low = model_id.lower()
        score = 0
        for hint in _PREMIUM_HINTS:
            if hint in low:
                score += 10
        for hint in _FLASH_HINTS:
            if hint in low:
                score -= 3
        return (score, len(model_id), model_id)

    return sorted(pool, key=_rank)[0]


def generate_incident_brief(
    client: Any,
    *,
    text: str,
    predicted_tactic: str,
    prob: float,
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Generate and validate one brief against a chat client, with one validation retry.

    ``client`` needs ``.complete(messages) -> (content, usage_or_none)`` and an optional
    ``.model_id`` attribute. Returns ``{brief, valid, attempts, model_id, tokens, error}``.
    """
    messages = build_messages(text, predicted_tactic, prob)
    model_id = getattr(client, "model_id", None)
    errors: list[str] = []
    usage: dict[str, Any] | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            content, usage = client.complete(messages)
        except Exception as exc:
            return {
                "brief": None,
                "valid": False,
                "attempts": attempt,
                "model_id": model_id,
                "tokens": None,
                "error": f"LLM call failed: {type(exc).__name__}: {exc}",
            }

        try:
            obj = parse_brief_json(content)
            ok, errors = validate_brief(obj, text=text, predicted_tactic=predicted_tactic)
        except ValueError as exc:
            ok = False
            errors = [str(exc)]

        if ok:
            return {
                "brief": obj,
                "valid": True,
                "attempts": attempt,
                "model_id": model_id,
                "tokens": usage,
                "error": None,
            }

        feedback = (
            "Your previous response was invalid. Fix ALL of the following issues and return "
            "ONLY a valid JSON object:\n- " + "\n- ".join(errors)
        )
        messages.append({"role": "user", "content": feedback})

    return {
        "brief": None,
        "valid": False,
        "attempts": max_attempts,
        "model_id": model_id,
        "tokens": usage,
        "error": "; ".join(errors) if errors else "exhausted attempts",
    }


def generate_briefs(
    samples: Sequence[Mapping[str, Any]],
    client: Any,
    *,
    max_attempts: int = 2,
) -> list[dict[str, Any]]:
    """Generate briefs for every sample, assembling the full per-sample output records."""
    records: list[dict[str, Any]] = []
    for sample in samples:
        text = str(sample["text"])
        predicted_tactic = str(sample["predicted_tactic"])
        prob = float(sample["prob"])
        result = generate_incident_brief(
            client,
            text=text,
            predicted_tactic=predicted_tactic,
            prob=prob,
            max_attempts=max_attempts,
        )
        record: dict[str, Any] = {
            "idx": int(sample["idx"]),
            "predicted_tactic": predicted_tactic,
            "predicted_label": int(sample["predicted_label"]),
            "prob": prob,
            "text": text,
            "brief": result["brief"],
            "valid": result["valid"],
            "attempts": result["attempts"],
            "model_id": result["model_id"],
            "tokens": result["tokens"],
            "error": result["error"],
        }
        if "host" in sample:
            record["host"] = sample["host"]
        if "ts" in sample:
            record["ts"] = sample["ts"]
        records.append(record)
    return records


def render_briefs_markdown(records: Sequence[Mapping[str, Any]]) -> str:
    """Render the INCIDENT_BRIEFS.md table for the harvested briefs."""
    lines: list[str] = [
        "# R22 NLG Incident Briefs",
        "",
        f"Model: `{records[0].get('model_id')}`" if records and records[0].get("model_id") else "",
        "",
        "| idx | tactic | prob | summary | #evidence | #actions | valid | attempts |",
        "|---|---:|---|---:|---:|---:|:--:|---:|",
    ]
    for r in records:
        brief = r.get("brief") or {}
        summary = (brief.get("summary") or "").replace("|", "\\|").replace("\n", " ")
        n_ev = len(brief.get("evidence") or [])
        n_act = len(brief.get("recommended_actions") or [])
        valid = "yes" if r.get("valid") else "no"
        lines.append(
            f"| {r['idx']} | {r['predicted_tactic']} | {r['prob']:.4f} | {summary} | "
            f"{n_ev} | {n_act} | {valid} | {r['attempts']} |"
        )
    return "\n".join(lines) + "\n"
