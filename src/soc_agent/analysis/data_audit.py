"""Data audit A1-A8 (R02 / T26).

``run_audit`` produces a JSON-serializable dict with keys ``A1``..``A8`` plus a
markdown ``markdown_table`` string. It never mutates the input DataFrame and
treats missing columns as ``"n/a"`` rather than raising, so it can be pointed at
arbitrary (partial) data.

The supplied ``mask_fn`` is expected to accept ``(text, host)`` and is used to
build the masked text (``mtext``) consumed by A2/A4/A8. It must be deterministic.
"""

from __future__ import annotations

import inspect
import json
import re
from collections import Counter
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

__all__ = ["LAB_MARKER_RE", "run_audit"]

LAB_MARKER_RE = re.compile(
    r"(workstation\d+|theshire|shire\.com|\.local|\bit00\d|pedro|lab[_-]?\d|seed[_-]?\d)",
    re.IGNORECASE,
)

_MISSING = "n/a"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _col(df: pd.DataFrame, name: str) -> Optional[pd.Series]:
    """Return a column as a Series, or ``None`` when absent."""
    if name is None or name not in df.columns:
        return None
    return df[name]


def _n_rows(df: pd.DataFrame) -> int:
    return int(len(df))


def _empty_mask(s: Optional[pd.Series]) -> Optional[np.ndarray]:
    """Boolean mask treating NaN and whitespace-only strings as empty."""
    if s is None:
        return None
    na = s.isna()
    filled = s.fillna("")
    blank = filled.astype(str).str.strip().eq("")
    return (na | blank).to_numpy()


def _ratio(mask: Optional[np.ndarray]) -> Any:
    if mask is None or len(mask) == 0:
        return _MISSING
    return float(np.mean(mask))


def _class_series(df: pd.DataFrame) -> Optional[pd.Series]:
    return _col(df, "label_tactic")


def _labels(df: pd.DataFrame) -> list[str]:
    s = _class_series(df)
    if s is None:
        return []
    return sorted(str(v) for v in s.dropna().unique().tolist())


def _mask_texts(
    mask_fn: Callable[..., Any],
    texts: Optional[pd.Series],
    hosts: Optional[pd.Series],
) -> Optional[list[str]]:
    """Apply ``mask_fn`` to every row, resolving the ``host`` call convention.

    Returns a list of masked strings (or ``None`` when text is missing). Handles
    both ``mask_fn(text, host)`` and keyword-only ``mask_fn(text, host=host)``.
    """
    if texts is None:
        return None

    use_keyword_host = False
    try:
        sig = inspect.signature(mask_fn)
        try:
            sig.bind("x", "y")
        except TypeError:
            use_keyword_host = True
    except (TypeError, ValueError):
        use_keyword_host = False

    text_list = texts.astype(str).tolist()
    host_list = hosts.astype(str).tolist() if hosts is not None else None

    out: list[str] = []
    if host_list is not None:
        if use_keyword_host:
            out = [str(mask_fn(t, host=h)) for t, h in zip(text_list, host_list, strict=True)]
        else:
            out = [str(mask_fn(t, h)) for t, h in zip(text_list, host_list, strict=True)]
    else:
        out = [str(mask_fn(t)) for t in text_list]
    return out


def _to_jsonable(x: Any) -> Any:
    """Recursively convert numpy scalars to plain Python primitives."""
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ---------------------------------------------------------------------------
# A1 — empty image / cmdline / parent_image
# ---------------------------------------------------------------------------


def _audit_a1(df: pd.DataFrame) -> dict[str, Any]:
    img = _empty_mask(_col(df, "image"))
    cmd = _empty_mask(_col(df, "cmdline"))
    par = _empty_mask(_col(df, "parent_image"))

    n = _n_rows(df)
    all_empty = (
        (img & cmd & par)
        if (img is not None and cmd is not None and par is not None)
        else None
    )

    out: dict[str, Any] = {
        "n_rows": n,
        "image_empty_ratio": _ratio(img),
        "cmdline_empty_ratio": _ratio(cmd),
        "all_three_empty_ratio": _ratio(all_empty),
    }

    ec = _col(df, "event_code")
    if ec is not None and all_empty is not None:
        vals = ec[all_empty].astype(str)
        top = vals.value_counts().head(5)
        out["top_event_codes_among_all_empty"] = [
            {"event_code": str(k), "count": int(v)} for k, v in top.items()
        ]
    else:
        out["top_event_codes_among_all_empty"] = _MISSING

    cls = _class_series(df)
    by_class: dict[str, Any] = {}
    if cls is not None:
        cls_str = cls.astype(str).to_numpy()
        for label in _labels(df):
            m = cls_str == label
            by_class[label] = {
                "n_rows": int(np.sum(m)),
                "image_empty_ratio": _ratio(img[m]) if img is not None else _MISSING,
                "cmdline_empty_ratio": _ratio(cmd[m]) if cmd is not None else _MISSING,
                "all_three_empty_ratio": (
                    _ratio(all_empty[m]) if all_empty is not None else _MISSING
                ),
            }
    out["by_class"] = by_class if by_class else _MISSING

    by_ec: list[dict[str, Any]] = []
    if ec is not None:
        ec_str = ec.astype(str)
        for code, _count in ec_str.value_counts().head(5).items():
            m = (ec_str == code).to_numpy()
            by_ec.append(
                {
                    "event_code": str(code),
                    "n_rows": int(np.sum(m)),
                    "image_empty_ratio": _ratio(img[m]) if img is not None else _MISSING,
                    "cmdline_empty_ratio": _ratio(cmd[m]) if cmd is not None else _MISSING,
                    "all_three_empty_ratio": (
                        _ratio(all_empty[m]) if all_empty is not None else _MISSING
                    ),
                }
            )
    out["by_event_code_top5"] = by_ec if by_ec else _MISSING

    return out


# ---------------------------------------------------------------------------
# A2 — masked-text collisions
# ---------------------------------------------------------------------------


def _audit_a2(df: pd.DataFrame, mtext: Optional[list[str]]) -> Any:
    cls = _class_series(df)
    fold_col = _col(df, "fold")
    if mtext is None or cls is None or fold_col is None:
        reason = []
        if mtext is None:
            reason.append("missing text")
        if cls is None:
            reason.append("missing label_tactic")
        if fold_col is None:
            reason.append("missing fold")
        return {"available": False, "reason": "n/a: " + ", ".join(reason)}

    n = _n_rows(df)
    tactic = cls.astype(str).to_numpy()
    fold_arr = fold_col.to_numpy()
    mtext_arr = np.asarray(mtext, dtype=object)

    if n == 0:
        return {"available": False, "reason": "n/a: empty dataframe"}

    ct = pd.crosstab(pd.Series(mtext_arr, name="mtext"), pd.Series(tactic, name="tactic"))
    bucket_size = ct.sum(axis=1)
    n_unique_mtext = int(len(bucket_size))

    # fraction of rows in buckets with >1 class
    bucket_nclass = (ct > 0).sum(axis=1)
    multi_bucket = set(bucket_size[bucket_nclass > 1].index)
    multi_row_share = float(np.mean([m in multi_bucket for m in mtext_arr]))

    # fraction of rows in top-2 buckets
    top2 = set(bucket_size.nlargest(2).index)
    top2_share = float(np.mean([m in top2 for m in mtext_arr]))

    # H(Y | mtext) in bits
    probs = ct.div(bucket_size, axis=0).replace(0.0, 1.0)
    entropy_per_bucket = -(probs * np.log2(probs)).sum(axis=1)
    h_cond = float((bucket_size / n * entropy_per_bucket).sum())

    # in-sample Bayes oracle: argmax class per bucket
    maj = ct.idxmax(axis=1)
    maj_map = dict(maj.items())
    oracle_pred = np.asarray([maj_map[m] for m in mtext_arr], dtype=object)
    y_true = tactic
    labels = sorted(set(tactic.tolist()))
    oracle_macro = float(f1_score(y_true, oracle_pred, average="macro", zero_division=0))
    oracle_acc = float(accuracy_score(y_true, oracle_pred))
    _p, _r, f1_per, _s = precision_recall_fscore_support(
        y_true, oracle_pred, labels=labels, average=None, zero_division=0
    )
    oracle_per_class = {str(lbl): float(v) for lbl, v in zip(labels, f1_per, strict=True)}

    # cross-fold exact lookup
    folds = sorted(int(f) for f in pd.Series(fold_arr).dropna().unique().tolist())
    tmp = pd.DataFrame({"mtext": mtext_arr, "tactic": tactic, "fold": fold_arr})
    lookup_pred = np.empty(n, dtype=object)
    covered = np.zeros(n, dtype=bool)
    for f in folds:
        test_mask = fold_arr == f
        train_sub = tmp[~test_mask]
        if len(train_sub) == 0:
            continue
        train_ct = pd.crosstab(train_sub["mtext"], train_sub["tactic"])
        train_maj = dict(train_ct.idxmax(axis=1).items())
        global_prior = train_sub["tactic"].value_counts().idxmax()
        test_mtext = tmp.loc[test_mask, "mtext"]
        mapped = test_mtext.map(train_maj)
        covered[test_mask] = mapped.notna().to_numpy()
        lookup_pred[test_mask] = mapped.fillna(global_prior).to_numpy()

    lookup_macro = float(f1_score(y_true, lookup_pred, average="macro", zero_division=0))
    lookup_coverage = float(np.mean(covered))

    return {
        "available": True,
        "n_rows": n,
        "n_unique_mtext": n_unique_mtext,
        "multi_class_bucket_row_share": multi_row_share,
        "top2_bucket_row_share": top2_share,
        "conditional_entropy_bits": h_cond,
        "in_sample_oracle": {
            "macro_f1": oracle_macro,
            "accuracy": oracle_acc,
            "per_class_f1": oracle_per_class,
        },
        "cross_fold_lookup": {
            "macro_f1": lookup_macro,
            "coverage": lookup_coverage,
        },
    }


# ---------------------------------------------------------------------------
# A3 — ontology (technique -> tactics)
# ---------------------------------------------------------------------------


def _audit_a3(df: pd.DataFrame) -> Any:
    tech = _col(df, "label_technique")
    cls = _class_series(df)
    if tech is None or cls is None:
        return {
            "available": False,
            "reason": "n/a: missing label_technique or label_tactic",
        }

    tech_str = tech.astype(str)
    cls_str = cls.astype(str)

    tech2tac: dict[str, set[str]] = {}
    for t, c in zip(tech_str, cls_str, strict=True):
        tech2tac.setdefault(t, set()).add(c)

    n_techniques = len(tech2tac)
    multi = {t: sorted(tacs) for t, tacs in tech2tac.items() if len(tacs) > 1}

    row_counts = tech_str.value_counts()
    top_conflicting: list[dict[str, Any]] = []
    for t in sorted(multi, key=lambda x: -int(row_counts.get(x, 0)))[:3]:
        top_conflicting.append(
            {
                "technique": t,
                "tactics": multi[t],
                "n_rows": int(row_counts.get(t, 0)),
                "row_share": float(row_counts.get(t, 0) / _n_rows(df)),
            }
        )

    conflicting_set = set(multi.keys())
    is_conflicting = tech_str.isin(conflicting_set).to_numpy()
    conflicting_row_share = float(np.mean(is_conflicting)) if len(is_conflicting) else 0.0

    by_class: dict[str, float] = {}
    n_conf = int(is_conflicting.sum())
    if n_conf > 0:
        csub = cls_str[is_conflicting]
        for label, cnt in csub.value_counts().items():
            by_class[label] = float(cnt / n_conf)
    else:
        for label in _labels(df):
            by_class[label] = 0.0

    return {
        "available": True,
        "technique_to_tactics": {t: sorted(tacs) for t, tacs in tech2tac.items()},
        "n_techniques": n_techniques,
        "n_multi_tactic_techniques": len(multi),
        "top_conflicting_techniques": top_conflicting,
        "conflicting_row_share": conflicting_row_share,
        "conflicting_rows_by_class": by_class,
    }


# ---------------------------------------------------------------------------
# A4 — recording noise
# ---------------------------------------------------------------------------


def _audit_a4(df: pd.DataFrame, mtext: Optional[list[str]]) -> Any:
    rec = _col(df, "recording_id")
    cls = _class_series(df)
    if rec is None:
        return {"available": False, "reason": "n/a: missing recording_id"}
    if cls is None:
        return {"available": False, "reason": "n/a: missing label_tactic"}

    rec_str = rec.astype(str)
    cls_str = cls.astype(str)

    is_attack = (cls_str != "benign").to_numpy()
    attack_recs = set(rec_str[is_attack].unique().tolist())

    tactics_per_rec: list[int] = []
    for r in sorted(attack_recs):
        sub = cls_str[rec_str == r]
        tactics_per_rec.append(int(sub.nunique()))
    arr = np.asarray(tactics_per_rec, dtype=np.float64)

    benign_mask = (cls_str == "benign").to_numpy()
    attack_rec_mask = rec_str.isin(attack_recs).to_numpy()

    if mtext is not None and len(mtext) > 0 and bool(attack_rec_mask.any()):
        benign_mtext = pd.Series(
            [mtext[i] for i in range(len(mtext)) if benign_mask[i]]
        )
        top50 = set(benign_mtext.value_counts().head(50).index)
        in_top50 = np.asarray([mtext[i] in top50 for i in range(len(mtext))])
        attack_in_top50_share = float(in_top50[attack_rec_mask].mean())
    else:
        attack_in_top50_share = _MISSING

    return {
        "available": True,
        "n_attack_recordings": len(attack_recs),
        "tactics_per_attack_recording": {
            "mean": float(np.mean(arr)) if arr.size else 0.0,
            "median": float(np.median(arr)) if arr.size else 0.0,
            "max": float(np.max(arr)) if arr.size else 0.0,
            "min": float(np.min(arr)) if arr.size else 0.0,
        },
        "attack_recording_rows_mtext_in_top50_benign_share": attack_in_top50_share,
    }


# ---------------------------------------------------------------------------
# A5 — host concentration
# ---------------------------------------------------------------------------


def _audit_a5(df: pd.DataFrame) -> Any:
    host = _col(df, "host")
    cls = _class_series(df)
    if host is None or cls is None:
        return {"available": False, "reason": "n/a: missing host or label_tactic"}

    host_str = host.astype(str)
    cls_str = cls.astype(str)
    n = _n_rows(df)

    if n == 0:
        return {"available": False, "reason": "n/a: empty dataframe"}

    host_counts = host_str.value_counts()
    top1_share = float(host_counts.iloc[0] / n) if len(host_counts) else 0.0
    top3_share = float(host_counts.head(3).sum() / n) if len(host_counts) else 0.0

    ct = pd.crosstab(host_str, cls_str)
    priors = ct.div(ct.sum(axis=1), axis=0)

    per_class_prior_stats: dict[str, Any] = {}
    for label in ("benign", "persistence"):
        if label in priors.columns:
            col = priors[label]
            nz = col[col > 0]
            per_class_prior_stats[label] = (
                {
                    "min_host_prior": float(nz.min()),
                    "max_host_prior": float(nz.max()),
                    "max_min_ratio": float(nz.max() / nz.min()),
                }
                if len(nz)
                else _MISSING
            )
        else:
            per_class_prior_stats[label] = _MISSING

    max_ratio = 0.0
    max_ratio_class: Any = None
    for label in priors.columns:
        col = priors[label]
        nz = col[col > 0]
        if len(nz) > 1:
            ratio = float(nz.max() / nz.min())
            if ratio > max_ratio:
                max_ratio = ratio
                max_ratio_class = str(label)
    max_prior_ratio = {"class": max_ratio_class, "ratio": max_ratio}

    top_hosts = [
        {"host": str(h), "n_rows": int(c)} for h, c in host_counts.head(5).items()
    ]

    return {
        "available": True,
        "top1_host_share": top1_share,
        "top3_host_share": top3_share,
        "per_class_prior_stats": per_class_prior_stats,
        "max_prior_ratio_between_hosts": max_prior_ratio,
        "top_hosts": top_hosts,
    }


# ---------------------------------------------------------------------------
# A6 — blind DSL (image and cmdline both empty)
# ---------------------------------------------------------------------------


def _audit_a6(df: pd.DataFrame) -> Any:
    img = _empty_mask(_col(df, "image"))
    cmd = _empty_mask(_col(df, "cmdline"))
    cls = _class_series(df)

    blind = (img & cmd) if (img is not None and cmd is not None) else None

    out: dict[str, Any] = {"blind_dsl_ratio": _ratio(blind)}
    by_class: dict[str, Any] = {}
    if cls is not None:
        cls_str = cls.astype(str).to_numpy()
        for label in _labels(df):
            m = cls_str == label
            by_class[label] = _ratio(blind[m]) if blind is not None else _MISSING
    out["by_class"] = by_class if by_class else _MISSING
    return out


# ---------------------------------------------------------------------------
# A7 — split
# ---------------------------------------------------------------------------


def _audit_a7(df: pd.DataFrame) -> Any:
    fold = _col(df, "fold")
    host = _col(df, "host")
    cls = _class_series(df)
    if fold is None:
        return {"available": False, "reason": "n/a: missing fold"}

    fold_arr = fold.to_numpy()
    folds = sorted(int(f) for f in np.unique(fold_arr).tolist())

    per_fold: dict[str, Any] = {}
    for f in folds:
        m = fold_arr == f
        entry: dict[str, Any] = {"n_rows": int(np.sum(m))}
        if host is not None:
            entry["n_hosts"] = int(host[m].nunique())
        if cls is not None:
            support = cls[m].astype(str).value_counts().to_dict()
            entry["class_support"] = {str(k): int(v) for k, v in support.items()}
            if support:
                vals = np.asarray(list(support.values()), dtype=np.float64)
                entry["max_min_prior_ratio"] = float(vals.max() / vals.min())
        per_fold[str(f)] = entry

    return {"available": True, "folds": folds, "n_folds": len(folds), "per_fold": per_fold}


# ---------------------------------------------------------------------------
# A8 — residual lab markers after masking
# ---------------------------------------------------------------------------


def _audit_a8(mtext: Optional[list[str]], df: pd.DataFrame) -> Any:
    cls = _class_series(df)
    if mtext is None:
        return {"available": False, "reason": "n/a: missing text"}

    matched_arr = np.asarray([bool(LAB_MARKER_RE.search(t)) for t in mtext])
    out: dict[str, Any] = {
        "available": True,
        "residual_lab_marker_ratio": _ratio(matched_arr),
    }

    by_class: dict[str, float] = {}
    if cls is not None:
        cls_str = cls.astype(str).to_numpy()
        for label in _labels(df):
            m = cls_str == label
            by_class[label] = float(np.mean(matched_arr[m]))
    out["by_class"] = by_class if by_class else _MISSING

    counter: Counter[str] = Counter()
    for i, t in enumerate(mtext):
        if matched_arr[i]:
            for found in LAB_MARKER_RE.findall(t):
                counter[found.lower()] += 1
    out["top_matched_substrings"] = [
        {"substring": s, "count": int(c)} for s, c in counter.most_common(5)
    ]
    return out


# ---------------------------------------------------------------------------
# Markdown table
# ---------------------------------------------------------------------------


def _render_markdown(result: dict[str, Any]) -> str:
    lines: list[str] = ["# T26 Data Audit (A1-A8)", ""]
    a1 = result["A1"]
    lines.append("## A1 — empty fields")
    lines.append(
        f"- image empty: {a1.get('image_empty_ratio', 'n/a')} | "
        f"cmdline empty: {a1.get('cmdline_empty_ratio', 'n/a')} | "
        f"all three empty: {a1.get('all_three_empty_ratio', 'n/a')}"
    )
    a2 = result["A2"]
    if isinstance(a2, dict) and a2.get("available"):
        lines.append("## A2 — masked-text collisions")
        lines.append(
            f"- unique mtext: {a2['n_unique_mtext']:,} | "
            f"multi-class bucket rows: {a2['multi_class_bucket_row_share']:.4f} | "
            f"top-2 bucket rows: {a2['top2_bucket_row_share']:.4f}"
        )
        lines.append(
            f"- H(Y|mtext): {a2['conditional_entropy_bits']:.4f} bits | "
            f"oracle macro-F1: {a2['in_sample_oracle']['macro_f1']:.4f} | "
            f"lookup macro-F1: {a2['cross_fold_lookup']['macro_f1']:.4f} "
            f"(cov {a2['cross_fold_lookup']['coverage']:.4f})"
        )
    a3 = result["A3"]
    if isinstance(a3, dict) and a3.get("available"):
        lines.append("## A3 — ontology")
        lines.append(
            f"- techniques: {a3['n_techniques']} | multi-tactic: "
            f"{a3['n_multi_tactic_techniques']} | conflicting rows: "
            f"{a3['conflicting_row_share']:.4f}"
        )
    a5 = result["A5"]
    if isinstance(a5, dict) and a5.get("available"):
        lines.append("## A5 — host concentration")
        lines.append(
            f"- top1 host share: {a5['top1_host_share']:.4f} | "
            f"top3 host share: {a5['top3_host_share']:.4f} | "
            f"max prior ratio: {a5['max_prior_ratio_between_hosts']['ratio']:.4f}"
        )
    a8 = result["A8"]
    if isinstance(a8, dict) and a8.get("available"):
        lines.append("## A8 — residual lab markers")
        ratio = a8["residual_lab_marker_ratio"]
        ratio_str = f"{ratio:.6f}" if isinstance(ratio, (int, float)) else str(ratio)
        lines.append(f"- residual lab-marker ratio: {ratio_str}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Top-level audit
# ---------------------------------------------------------------------------


def run_audit(df: pd.DataFrame, mask_fn: Callable[..., Any]) -> dict[str, Any]:
    """Run A1-A8 on ``df`` using ``mask_fn`` for masked-text metrics.

    Returns a dict with keys ``A1``..``A8`` and a ``markdown_table`` string.
    """
    mtext = _mask_texts(mask_fn, _col(df, "text"), _col(df, "host"))

    result: dict[str, Any] = {
        "A1": _to_jsonable(_audit_a1(df)),
        "A2": _to_jsonable(_audit_a2(df, mtext)),
        "A3": _to_jsonable(_audit_a3(df)),
        "A4": _to_jsonable(_audit_a4(df, mtext)),
        "A5": _to_jsonable(_audit_a5(df)),
        "A6": _to_jsonable(_audit_a6(df)),
        "A7": _to_jsonable(_audit_a7(df)),
        "A8": _to_jsonable(_audit_a8(mtext, df)),
    }
    result["markdown_table"] = _render_markdown(result)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    """CLI: ``python3 -m soc_agent.analysis.data_audit --parquet <p> --out <json>``."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run data audit A1-A8 on a parquet file.")
    parser.add_argument("--parquet", required=True, help="Path to input parquet file.")
    parser.add_argument("--out", required=True, help="Path to output JSON file.")
    args = parser.parse_args(argv)

    df = pd.read_parquet(args.parquet)
    from soc_agent.serialization import mask_host_tokens

    result = run_audit(df, mask_host_tokens)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote audit to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
