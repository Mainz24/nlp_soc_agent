"""R23 (T39) — automatic, human-free evaluation of R22 incident briefs.

``evaluate_auto(records, y_true_by_idx)`` is a pure-stdlib function that computes
the R23 auto-metrics over already-generated briefs. It never touches the network,
never mutates its inputs, and degrades gracefully on empty input (``n == 0``).

A CLI (``python3 -m soc_agent.nlg.eval_auto``) loads the briefs JSON and the ground
truth labels (primary ``tactics_v1.parquet`` or the T19 OOF fallback parquet) and
writes ``r23_auto_metrics.json`` + ``R23_AUTO_METRICS.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    "UNCERTAINTY_MARKERS",
    "evaluate_auto",
    "extract_entities",
    "count_uncertainty_markers",
    "spearmanr",
]

# --------------------------------------------------------------------------- #
# Uncertainty markers (word-boundary matched, case-insensitive, stem + common
# inflections).
# --------------------------------------------------------------------------- #

UNCERTAINTY_MARKERS: tuple[str, ...] = (
    "potential",
    "possibly",
    "may",
    "might",
    "could",
    "suggest",
    "suspicious",
    "appear",
    "likely",
    "uncertain",
    "investigate",
)

_UNCERTAINTY_RE = re.compile(
    r"\b(?:potential(?:ly)?|possibly|may|might|could|suggest(?:s|ed|ing)?|"
    r"suspicious(?:ly)?|appear(?:s|ed|ing)?|likely|uncertain(?:ty)?|"
    r"investigate(?:s|d|ing)?)\b",
    re.IGNORECASE,
)

# --------------------------------------------------------------------------- #
# Entity extraction patterns (executables, Windows paths, IPv4, hostnames,
# GUID-like tokens, ATT&CK technique IDs).
# --------------------------------------------------------------------------- #

_EXE_RE = re.compile(r"[A-Za-z0-9_.-]+\.exe", re.IGNORECASE)
_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s,;]+", re.IGNORECASE)
_IP_RE = re.compile(
    r"\b(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])"
    r"(?:\.(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])){3}\b"
)
_HOSTNAME_RE = re.compile(r"[\w.-]+\.(?:local|com|net|org|corp)", re.IGNORECASE)
_GUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_TECH_RE = re.compile(r"\bT1\d{3}(?:\.\d{3})?\b")

_ENTITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    _EXE_RE,
    _PATH_RE,
    _IP_RE,
    _HOSTNAME_RE,
    _GUID_RE,
    _TECH_RE,
)


def _strip_quotes_and_punct(value: str) -> str:
    """Strip surrounding quotes and trailing punctuation from a matched entity."""
    return value.strip().strip('"\'`').strip(".,;:()[]{}<>")


def _collapse_ws(value: str) -> str:
    return " ".join(str(value).split())


def _ratio(num: int, den: int) -> float:
    return float(num) / float(den) if den else 0.0


# --------------------------------------------------------------------------- #
# Standalone helpers (also used by the CLI/tests).
# --------------------------------------------------------------------------- #


def count_uncertainty_markers(summary: str) -> int:
    """Count uncertainty-marker matches in a summary string."""
    if not summary:
        return 0
    return len(_UNCERTAINTY_RE.findall(summary))


def extract_entities(brief: Mapping[str, Any] | None) -> list[str]:
    """Extract candidate entities from summary + evidence + recommended_actions.

    Returns de-duplicated (case-insensitive) entities in first-seen order.
    """
    if not brief:
        return []
    fields: list[str] = [str(brief.get("summary") or "")]
    for key in ("evidence", "recommended_actions"):
        for item in brief.get(key) or []:
            fields.append(str(item))

    seen: set[str] = set()
    entities: list[str] = []
    for text in fields:
        for pat in _ENTITY_PATTERNS:
            for match in pat.findall(text):
                cleaned = _strip_quotes_and_punct(match)
                key = cleaned.casefold()
                if key and key not in seen:
                    seen.add(key)
                    entities.append(cleaned)
    return entities


def _rank(values: Sequence[float]) -> list[float]:
    """Average ranks for ties (1-based)."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearmanr(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman rank correlation (Pearson on ranks). ``None`` when degenerate."""
    if len(x) < 2 or len(x) != len(y):
        return None
    rx = _rank(list(x))
    ry = _rank(list(y))
    n = len(rx)
    mx = sum(rx) / n
    my = sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    varx = sum((a - mx) ** 2 for a in rx)
    vary = sum((b - my) ** 2 for b in ry)
    if varx == 0.0 or vary == 0.0:
        return None
    return cov / math.sqrt(varx * vary)


# --------------------------------------------------------------------------- #
# Core metric computation.
# --------------------------------------------------------------------------- #


def _record_text(record: Mapping[str, Any]) -> str:
    return str(record.get("text") or "")


def _record_summary(record: Mapping[str, Any]) -> str:
    brief = record.get("brief") or {}
    return str(brief.get("summary") or "")


def _record_brief(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    brief = record.get("brief")
    return brief if isinstance(brief, Mapping) else None


def evaluate_auto(
    records: Sequence[Mapping[str, Any]],
    y_true_by_idx: Mapping[int, int],
) -> dict[str, Any]:
    """Compute all R23 auto-metrics.

    ``records`` follow the r22.v1 output schema; ``y_true_by_idx`` maps ``idx`` ->
    integer ground-truth label id (see ``LABEL2ID``).
    """
    n = len(records)

    # --- 1. schema validity -------------------------------------------------
    n_valid = sum(1 for r in records if bool(r.get("valid")))

    # --- 2. tactic consistency ----------------------------------------------
    n_consistent = 0
    for r in records:
        brief = _record_brief(r)
        if brief and brief.get("tactic") == r.get("predicted_tactic"):
            n_consistent += 1

    # --- 3. classifier accuracy on sample -----------------------------------
    n_correct = 0
    n_resolved = 0
    for r in records:
        y_true = y_true_by_idx.get(int(r.get("idx", -1)))
        if y_true is None:
            continue
        n_resolved += 1
        if int(r.get("predicted_label", -1)) == int(y_true):
            n_correct += 1

    # --- 4. hallucinated entities -------------------------------------------
    n_entities_total = 0
    n_hallucinated = 0
    n_briefs_hallucinated = 0
    examples: list[str] = []
    for r in records:
        text_cf = _record_text(r).casefold()
        record_entities = extract_entities(_record_brief(r))
        hallucinated_here = [
            e for e in record_entities if _strip_quotes_and_punct(e).casefold() not in text_cf
        ]
        n_entities_total += len(record_entities)
        n_hallucinated += len(hallucinated_here)
        if hallucinated_here:
            n_briefs_hallucinated += 1
            for e in hallucinated_here:
                if len(examples) < 20:
                    examples.append(e)

    # --- 5. error transfer ---------------------------------------------------
    error_idxs: list[int] = []
    confident_all = 0
    confident_errors = 0
    for r in records:
        summary = _record_summary(r)
        is_confident = count_uncertainty_markers(summary) == 0
        if is_confident:
            confident_all += 1
        y_true = y_true_by_idx.get(int(r.get("idx", -1)))
        is_error = y_true is not None and int(r.get("predicted_label", -1)) != int(y_true)
        if is_error:
            error_idxs.append(int(r.get("idx", -1)))
            if is_confident:
                confident_errors += 1

    n_errors = len(error_idxs)

    # --- 6. uncertainty spearman --------------------------------------------
    probs: list[float] = []
    marker_counts: list[float] = []
    for r in records:
        try:
            prob = float(r.get("prob", 0.0))
        except (TypeError, ValueError):
            prob = 0.0
        probs.append(prob)
        marker_counts.append(float(count_uncertainty_markers(_record_summary(r))))
    spearman = spearmanr(probs, marker_counts)

    # --- 7. evidence grounding ----------------------------------------------
    n_evidence_substring = 0
    n_evidence_total = 0
    n_evidence_sum = 0
    n_actions_sum = 0
    n_with_brief = 0
    for r in records:
        brief = _record_brief(r)
        if not brief:
            continue
        n_with_brief += 1
        text_cf = _collapse_ws(_record_text(r)).casefold()
        evidence = brief.get("evidence") or []
        actions = brief.get("recommended_actions") or []
        n_evidence_sum += len(evidence)
        n_actions_sum += len(actions)
        for ev in evidence:
            n_evidence_total += 1
            if _collapse_ws(ev).casefold() in text_cf:
                n_evidence_substring += 1

    # --- 8. cost -------------------------------------------------------------
    total_tokens = 0
    n_with_tokens = 0
    model_ids: list[str] = []
    for r in records:
        tokens = r.get("tokens")
        if isinstance(tokens, Mapping):
            try:
                total_tokens += int(tokens.get("total_tokens", 0) or 0)
                n_with_tokens += 1
            except (TypeError, ValueError):
                pass
        model_id = r.get("model_id")
        if model_id:
            model_ids.append(str(model_id))
    most_common_model = (
        Counter(model_ids).most_common(1)[0][0] if model_ids else "n/a"
    )

    return {
        "n": n,
        "schema_valid": {
            "num": n_valid,
            "den": n,
            "share": _ratio(n_valid, n),
        },
        "tactic_assert_consistent": {
            "num": n_consistent,
            "den": n,
            "share": _ratio(n_consistent, n),
        },
        "classifier_accuracy_on_sample": {
            "num": n_correct,
            "den": n_resolved,
            "share": _ratio(n_correct, n_resolved),
        },
        "hallucinated_entity_rate": {
            "n_entities": n_entities_total,
            "n_hallucinated_entities": n_hallucinated,
            "n_briefs_with_hallucination": n_briefs_hallucinated,
            "den_briefs": n,
            "share_briefs_with_any_hallucination": _ratio(n_briefs_hallucinated, n),
            "examples": examples,
        },
        "error_transfer": {
            "n_errors": n_errors,
            "error_idxs": error_idxs,
            "num_confident_errors": confident_errors,
            "den_errors": n_errors,
            "share_confident_among_errors": _ratio(confident_errors, n_errors),
            "num_confident_all": confident_all,
            "den_all": n,
            "share_confident_all": _ratio(confident_all, n),
        },
        "uncertainty_spearman": {
            "correlation": spearman,
            "n_pairs": n,
        },
        "evidence_grounding": {
            "num": n_evidence_substring,
            "den": n_evidence_total,
            "share_evidence_substring": _ratio(n_evidence_substring, n_evidence_total),
            "mean_n_evidence": _ratio(n_evidence_sum, n_with_brief),
            "mean_n_actions": _ratio(n_actions_sum, n_with_brief),
        },
        "cost": {
            "total_tokens": total_tokens,
            "n_with_tokens": n_with_tokens,
            "mean_tokens_per_brief": _ratio(total_tokens, n),
            "model_id": most_common_model,
        },
    }


# --------------------------------------------------------------------------- #
# CLI: label loading + markdown rendering.
# --------------------------------------------------------------------------- #


def _read_labels(path: Path, idxs: list[int]) -> dict[int, int]:
    """Read ``idx -> y_true`` labels from a parquet file (primary or OOF fallback)."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on runtime env
        raise RuntimeError(
            "pyarrow is required to read the ground-truth parquet labels"
        ) from exc

    cols = set(pq.ParquetFile(str(path)).schema.names)

    import pandas as pd

    if "y_true" in cols:
        df = pd.read_parquet(path, columns=["k", "fold", "idx", "y_true"])
        sub = df[(df["k"] == 1) & (df["fold"] == 0)]
        m = sub.set_index("idx")["y_true"].to_dict()
        return {i: int(m[i]) for i in idxs if i in m}
    if "label_id" in cols:
        s = pd.read_parquet(path, columns=["label_id"])["label_id"]
        return {
            i: int(s.iloc[i])
            for i in idxs
            if 0 <= i < len(s) and pd.notna(s.iloc[i])
        }
    if "label_tactic" in cols:
        from soc_agent.nlg.brief import LABEL2ID

        s = pd.read_parquet(path, columns=["label_tactic"])["label_tactic"]
        return {
            i: int(LABEL2ID[str(s.iloc[i])])
            for i in idxs
            if 0 <= i < len(s) and pd.notna(s.iloc[i])
        }
    raise ValueError(f"No label column (y_true / label_id / label_tactic) in {path}")


def _resolve_labels(records: Sequence[Mapping[str, Any]], labels_path: str | None) -> tuple[dict[int, int], str]:
    idxs = sorted({int(r["idx"]) for r in records})
    candidates: list[Path] = []
    if labels_path:
        candidates.append(Path(labels_path))
    candidates.append(Path("data/staging/soc-dsl-parquet/tactics_v1.parquet"))
    candidates.append(
        Path(
            "outputs/kaggle/hierarchical-secbert-all-folds/"
            "run_output_v1/outputs/oof_predictions.parquet"
        )
    )
    for path in candidates:
        if path.is_file():
            return _read_labels(path, idxs), str(path)
    raise FileNotFoundError(
        "No ground-truth parquet found; checked: " + ", ".join(str(p) for p in candidates)
    )


def _fmt_share(num: int, den: int) -> str:
    return f"{num}/{den} ({_ratio(num, den):.3f})"


def render_metrics_markdown(metrics: Mapping[str, Any], labels_source: str) -> str:
    """Render the R23_AUTO_METRICS.md table + conclusions."""
    m = metrics
    sv = m["schema_valid"]
    tc = m["tactic_assert_consistent"]
    ca = m["classifier_accuracy_on_sample"]
    h = m["hallucinated_entity_rate"]
    et = m["error_transfer"]
    us = m["uncertainty_spearman"]
    eg = m["evidence_grounding"]
    cost = m["cost"]
    corr = us["correlation"]
    corr_str = "null" if corr is None else f"{corr:.4f}"

    lines: list[str] = [
        "# R23 Auto Metrics (NLG briefs, no human annotators)",
        "",
        f"- n briefs: {m['n']}",
        f"- labels source: `{labels_source}`",
        "",
        "| metric | value | numerator/denominator | share |",
        "|---|---|---:|---:|",
        f"| schema_valid | {sv['share']:.3f} | {_fmt_share(sv['num'], sv['den'])} | {sv['share']:.3f} |",
        f"| tactic_assert_consistent | {tc['share']:.3f} | {_fmt_share(tc['num'], tc['den'])} | {tc['share']:.3f} |",
        f"| classifier_accuracy_on_sample | {ca['share']:.3f} | {_fmt_share(ca['num'], ca['den'])} | {ca['share']:.3f} |",
        f"| briefs_with_any_hallucination | {h['share_briefs_with_any_hallucination']:.3f} | {h['n_briefs_with_hallucination']}/{h['den_briefs']} | {h['share_briefs_with_any_hallucination']:.3f} |",
        f"| error_transfer (confident among errors) | {et['share_confident_among_errors']:.3f} | {et['num_confident_errors']}/{et['den_errors']} | {et['share_confident_among_errors']:.3f} |",
        f"| confident briefs (all) | {et['share_confident_all']:.3f} | {et['num_confident_all']}/{et['den_all']} | {et['share_confident_all']:.3f} |",
        f"| evidence substring grounding | {eg['share_evidence_substring']:.3f} | {_fmt_share(eg['num'], eg['den'])} | {eg['share_evidence_substring']:.3f} |",
        "",
        "| scalar metric | value |",
        "|---|---:|",
        f"| n_hallucinated_entities | {h['n_hallucinated_entities']} |",
        f"| n_entities (total) | {h['n_entities']} |",
        f"| uncertainty_spearman(prob, #markers) | {corr_str} |",
        f"| mean_n_evidence | {eg['mean_n_evidence']:.3f} |",
        f"| mean_n_actions | {eg['mean_n_actions']:.3f} |",
        f"| total_tokens | {cost['total_tokens']} |",
        f"| mean_tokens_per_brief | {cost['mean_tokens_per_brief']:.1f} |",
        f"| model_id | `{cost['model_id']}` |",
    ]

    if h["examples"]:
        lines += ["", "## Hallucinated entity examples", ""]
        for e in h["examples"]:
            lines.append(f"- `{e}`")

    lines += [
        "",
        "## Conclusions",
        "",
        f"Briefs are schema-valid ({sv['share']:.3f}) and tactic-consistent with the "
        f"classifier prediction ({tc['share']:.3f}), but the classifier itself is only "
        f"accurate on {ca['share']:.3f} of the sampled events, so {et['n_errors']} of the "
        f"{m['n']} briefs describe a wrong tactic — and {et['num_confident_errors']} of "
        f"those assert the wrong tactic without hedging.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R23 auto-metrics for R22 NLG briefs.")
    parser.add_argument("--briefs", required=True, help="Path to incident_briefs.json")
    parser.add_argument("--out-json", default=None, help="Output JSON path")
    parser.add_argument("--out-md", default=None, help="Output markdown path")
    parser.add_argument(
        "--labels",
        default=None,
        help="Optional ground-truth parquet (defaults to tactics_v1.parquet, then OOF fallback).",
    )
    args = parser.parse_args(argv)

    briefs_path = Path(args.briefs)
    with briefs_path.open(encoding="utf-8") as fh:
        doc = json.load(fh)
    records = doc["records"] if isinstance(doc, dict) and "records" in doc else doc

    y_true_by_idx, labels_source = _resolve_labels(records, args.labels)
    metrics = evaluate_auto(records, y_true_by_idx)

    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if args.out_md:
        Path(args.out_md).write_text(
            render_metrics_markdown(metrics, labels_source), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
