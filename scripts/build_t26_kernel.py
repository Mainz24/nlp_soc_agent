"""Build the self-contained T26 Kaggle CPU kernel (audit A1-A8 + T11 baseline).

Embeds a minimal ``soc_agent`` package (metrics.classification, metrics.bootstrap,
analysis.data_audit) as a base64 zip and a host-token masking helper into a
single ``main.py`` so the kernel runs on Kaggle without access to the repository
source tree.

Usage::

    .venv/bin/python scripts/build_t26_kernel.py

Writes ``outputs/kaggle/t26-audit-t11-baseline/main.py``.
"""

from __future__ import annotations

import base64
import hashlib
import inspect
import io
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "soc_agent"
OUT_DIR = REPO / "outputs" / "kaggle" / "t26-audit-t11-baseline"

sys.path.insert(0, str(REPO / "src"))
from soc_agent.serialization.serializer import mask_host_tokens  # noqa: E402

MASK_CONSTANTS = r'''_HOST_KV_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])(host=)([^\s\]|]+)")
_SESSION_KV_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])(session=)([^\s\]|]+)")
_INTERNAL_FQDN_RE = re.compile(
    r"(?i)\b[A-Za-z0-9](?:[A-Za-z0-9_-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9_-]*[A-Za-z0-9])?)*"
    r"\.(?:local|lan|corp|internal|domain|home)\b"
)
_SESSION_HOST_PREFIX_RE = re.compile(
    r"^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)(::.*|_(?:session|0x[0-9a-fA-F]+|\d+).*)$",
    re.IGNORECASE,
)
_HOST_PLACEHOLDER = "<HOST>"
'''

HEADER = r'''#!/usr/bin/env python3
"""Self-contained Kaggle CPU kernel: T26 data audit A1-A8 + T11 TF-IDF baseline.

Kernel ID: mainz24/soc-agent-t26-audit-t11-baseline (CPU only, no GPU, no internet).

The kernel embeds a minimal ``soc_agent`` package (metrics.classification,
metrics.bootstrap, analysis.data_audit) plus a host-token masking helper,
materializes them into ``/kaggle/working/_embedded_soc_agent`` at runtime, and
imports them. It then (1) runs the A1-A8 data audit and (2) fits the T11
TF-IDF + LogisticRegression / LinearSVC baseline under the host-grouped 3-fold
split, writing OOF predictions and host-cluster bootstrap CIs.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

'''

FOOTER = r'''

# ---------------------------------------------------------------------------
# Embedded package metadata + extraction
# ---------------------------------------------------------------------------

EMBEDDED_MODULES: dict[str, str] = __EMBEDDED_MODULES__


def _embedded_zip() -> bytes:
    return base64.b64decode(_EMBEDDED_PKG_B64)


def verify_embedded_modules() -> None:
    """Verify every embedded module matches its recorded SHA256."""
    with zipfile.ZipFile(io.BytesIO(_embedded_zip())) as zf:
        for relpath, expected_sha in EMBEDDED_MODULES.items():
            actual = hashlib.sha256(zf.read(relpath)).hexdigest()
            if actual != expected_sha:
                raise RuntimeError(
                    f"Embedded {relpath} SHA256 mismatch: got {actual}, expected {expected_sha}."
                )


def _materialize_package(dest: Path) -> None:
    """Extract the embedded ``soc_agent`` package into ``dest``."""
    with zipfile.ZipFile(io.BytesIO(_embedded_zip())) as zf:
        zf.extractall(dest)


_pkg_dest = Path("/kaggle/working/_embedded_soc_agent")
try:
    if not (_pkg_dest / "soc_agent").is_dir():
        _pkg_dest.mkdir(parents=True, exist_ok=True)
        _materialize_package(_pkg_dest)
except OSError:
    _pkg_dest = Path(tempfile.gettempdir()) / "_embedded_soc_agent"
    if not (_pkg_dest / "soc_agent").is_dir():
        _pkg_dest.mkdir(parents=True, exist_ok=True)
        _materialize_package(_pkg_dest)
if str(_pkg_dest) not in sys.path:
    sys.path.insert(0, str(_pkg_dest))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from soc_agent.analysis.data_audit import run_audit  # noqa: E402
from soc_agent.metrics.bootstrap import (  # noqa: E402
    balanced_accuracy,
    host_cluster_bootstrap,
)
from soc_agent.metrics.classification import macro_f1  # noqa: E402

# ---------------------------------------------------------------------------
# Host-token masking (byte-identical convention to soc_agent.serialization)
# ---------------------------------------------------------------------------

__MASK_FUNCTION__


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

KERNEL_ID = "mainz24/soc-agent-t26-audit-t11-baseline"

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
ID2LABEL: dict[int, str] = {v: k for k, v in LABEL2ID.items()}
N_CLASSES = 8
ATTACK_CLASSES = list(range(7))  # 0..6 (exclude benign=7)

WORD_VECTORIZER_KW = dict(ngram_range=(1, 2), sublinear_tf=True, max_features=200000)
CHAR_VECTORIZER_KW = dict(
    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=300000
)
N_BOOTSTRAP = 2000
SEED = 42


def _log(msg: str) -> None:
    print(f"[KAGGLE-T26] {msg}", flush=True)


def collect_runtime_versions() -> dict[str, str]:
    import platform

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": __import__("scipy").__version__,
        "sklearn": __import__("sklearn").__version__,
    }


# ---------------------------------------------------------------------------
# Input resolution
# ---------------------------------------------------------------------------


def resolve_input_parquet(input_root: str | Path) -> Path:
    """Find ``tactics_v1.parquet`` anywhere under ``input_root`` via rglob."""
    root = Path(input_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Kaggle input root not a directory: {root}")
    candidates = sorted(root.rglob("tactics_v1.parquet"))
    if not candidates:
        raise FileNotFoundError(f"tactics_v1.parquet not found under {root}")
    return candidates[0]


# ---------------------------------------------------------------------------
# T11 baseline
# ---------------------------------------------------------------------------


def _build_feature_texts(df: pd.DataFrame, variant: str) -> list[str]:
    text = df["text"].astype(str)
    if variant == "A":
        return text.tolist()
    eid = df["event_code"].astype(str)
    ch = df["channel"].astype(str)
    return (text + " eid=" + eid + " ch=" + ch).tolist()


def _dedup_train(texts: list[str], y: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    key_counts: dict[tuple[str, int], int] = {}
    for t, yi in zip(texts, y, strict=True):
        key = (t, int(yi))
        key_counts[key] = key_counts.get(key, 0) + 1
    keys = sorted(key_counts)
    d_texts = [k[0] for k in keys]
    d_y = np.asarray([k[1] for k in keys], dtype=np.int64)
    d_w = np.asarray([key_counts[k] for k in keys], dtype=np.float64)
    return d_texts, d_y, d_w


def _attack_only_macro_f1(y_true: Any, y_pred: Any) -> float:
    return float(f1_score(y_true, y_pred, labels=ATTACK_CLASSES, average="macro", zero_division=0))


def _pad_scores(scores: np.ndarray, classes: np.ndarray, fill: float) -> np.ndarray:
    """Pad a (n, |classes|) score matrix to (n, N_CLASSES) by class id."""
    full = np.full((scores.shape[0], N_CLASSES), fill, dtype=np.float32)
    for j, c in enumerate(classes):
        full[:, int(c)] = scores[:, j]
    return full


def run_t11_phase(df: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    _log("T11 baseline: starting")
    t_start = time.perf_counter()

    y = df["label_tactic"].map(LABEL2ID).astype(np.int64).to_numpy()
    host_arr = df["host"].astype(str).to_numpy()
    fold_arr = df["fold"].to_numpy()
    idx_arr = df["_idx"].to_numpy(dtype=np.int64)

    folds = sorted(int(f) for f in np.unique(fold_arr).tolist())
    variants = ("A", "B")
    classifiers = (
        ("logreg", lambda: LogisticRegression(max_iter=2000, solver="saga", n_jobs=2, random_state=42)),
        ("svc", lambda: LinearSVC(C=1.0, random_state=42)),
    )

    variant_oof: dict[str, dict[str, list[np.ndarray]]] = {}
    for variant in variants:
        variant_oof[variant] = {
            "idx": [], "fold": [], "y_true": [], "host": [],
            "lr_pred": [], "svc_pred": [], "lr_proba": [], "svc_decision": [],
        }

    metrics: dict[str, Any] = {"variants": {}}

    for variant in variants:
        feats = _build_feature_texts(df, variant)
        n_unique_train_total = 0
        v_t0 = time.perf_counter()
        for fold in folds:
            tr = fold_arr != fold
            te = fold_arr == fold
            tr_pos = np.flatnonzero(tr)
            te_pos = np.flatnonzero(te)

            d_texts, d_y, d_w = _dedup_train([feats[i] for i in tr_pos], y[tr_pos])
            n_unique_train_total += len(d_texts)

            wv = TfidfVectorizer(**WORD_VECTORIZER_KW)
            cv = TfidfVectorizer(**CHAR_VECTORIZER_KW)
            X_tr = sp.hstack([wv.fit_transform(d_texts), cv.fit_transform(d_texts)]).tocsr()

            test_texts = [feats[i] for i in te_pos]
            X_te = sp.hstack([wv.transform(test_texts), cv.transform(test_texts)]).tocsr()

            fold_preds: dict[str, np.ndarray] = {}
            fold_scores: dict[str, np.ndarray] = {}
            for clf_name, make_clf in classifiers:
                clf = make_clf()
                clf.fit(X_tr, d_y, sample_weight=d_w)
                fold_preds[clf_name] = clf.predict(X_te).astype(np.int8)
                if clf_name == "logreg":
                    fold_scores[clf_name] = _pad_scores(
                        clf.predict_proba(X_te).astype(np.float32), clf.classes_, 0.0
                    )
                else:
                    fold_scores[clf_name] = _pad_scores(
                        clf.decision_function(X_te).astype(np.float32),
                        clf.classes_,
                        float(np.finfo(np.float32).min),
                    )

            oof = variant_oof[variant]
            oof["idx"].append(idx_arr[te_pos])
            oof["fold"].append(fold_arr[te_pos].astype(np.int8))
            oof["y_true"].append(y[te_pos].astype(np.int8))
            oof["host"].append(host_arr[te_pos])
            oof["lr_pred"].append(fold_preds["logreg"])
            oof["svc_pred"].append(fold_preds["svc"])
            oof["lr_proba"].append(fold_scores["logreg"])
            oof["svc_decision"].append(fold_scores["svc"])
            _log(f"variant={variant} fold={fold} done (n_train_unique={len(d_texts)})")

        y_all = np.concatenate(variant_oof[variant]["y_true"])
        host_all = np.concatenate(variant_oof[variant]["host"])
        fold_all = np.concatenate(variant_oof[variant]["fold"])
        vmetrics: dict[str, Any] = {
            "n_unique_train_rows": int(n_unique_train_total),
            "wall_time_seconds": float(time.perf_counter() - v_t0),
        }
        for clf_name, _make in classifiers:
            prefix = "lr" if clf_name == "logreg" else "svc"
            pred_all = np.concatenate(variant_oof[variant][f"{prefix}_pred"])
            per_fold: dict[str, float] = {}
            for f in folds:
                m = fold_all == f
                per_fold[str(f)] = float(f1_score(y_all[m], pred_all[m], average="macro", zero_division=0))
            ci = host_cluster_bootstrap(
                y_all, pred_all, host_all, fold_all,
                metric_fn=macro_f1, n_boot=N_BOOTSTRAP, seed=SEED,
            )
            vmetrics[clf_name] = {
                "pooled_macro_f1": float(f1_score(y_all, pred_all, average="macro", zero_division=0)),
                "per_fold_macro_f1": per_fold,
                "attack_only_7cls_macro_f1": _attack_only_macro_f1(y_all, pred_all),
                "accuracy": float(accuracy_score(y_all, pred_all)),
                "balanced_acc": float(balanced_accuracy(y_all, pred_all, n_classes=N_CLASSES)),
                "bootstrap_ci": ci,
            }
        metrics["variants"][variant] = vmetrics

    _log("T11 baseline: writing OOF parquet")
    parts: list[pd.DataFrame] = []
    for variant in variants:
        oof = variant_oof[variant]
        base = pd.DataFrame({
            "idx": np.concatenate(oof["idx"]),
            "fold": np.concatenate(oof["fold"]),
            "variant": variant,
            "y_true": np.concatenate(oof["y_true"]),
            "lr_y_pred": np.concatenate(oof["lr_pred"]),
            "svc_y_pred": np.concatenate(oof["svc_pred"]),
        })
        lr_proba = np.concatenate(oof["lr_proba"], axis=0)
        svc_decision = np.concatenate(oof["svc_decision"], axis=0)
        for c in range(N_CLASSES):
            base[f"lr_p{c}"] = lr_proba[:, c]
            base[f"svc_d{c}"] = svc_decision[:, c]
        parts.append(base)

    oof_df = pd.concat(parts, ignore_index=True)
    oof_path = out_dir / "outputs" / "t11" / "t11_oof_predictions.parquet"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(oof_path, compression="snappy", index=False)

    metrics["n_oof_rows"] = int(len(oof_df))
    metrics["oof_path"] = str(oof_path)
    metrics["wall_time_seconds"] = float(time.perf_counter() - t_start)
    metrics["runtime_versions"] = collect_runtime_versions()
    _log(f"T11 baseline: done in {metrics['wall_time_seconds']:.1f}s")
    return metrics


# ---------------------------------------------------------------------------
# Markdown renderers
# ---------------------------------------------------------------------------


def render_t11_markdown(metrics: dict[str, Any]) -> str:
    lines = ["# T11 Baseline Results (TF-IDF + LR / LinearSVC)", ""]
    for variant in ("A", "B"):
        v = metrics["variants"][variant]
        lines.append(
            f"## Variant {variant} "
            f"(n_unique_train={v['n_unique_train_rows']:,}, {v['wall_time_seconds']:.1f}s)"
        )
        for clf_name in ("logreg", "svc"):
            m = v[clf_name]
            ci = m["bootstrap_ci"]
            lines.append(
                f"- {clf_name}: pooled macro-F1={m['pooled_macro_f1']:.4f} "
                f"(CI [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}], n_hosts={ci['n_hosts']}) | "
                f"attack-only={m['attack_only_7cls_macro_f1']:.4f} | "
                f"acc={m['accuracy']:.4f} | bal-acc={m['balanced_acc']:.4f}"
            )
            lines.append(
                "  per-fold macro-F1: "
                + ", ".join(f"{k}={v:.4f}" for k, v in m["per_fold_macro_f1"].items())
            )
    lines.append("")
    lines.append(f"OOF parquet: {metrics['oof_path']} ({metrics['n_oof_rows']:,} rows)")
    lines.append(f"Wall time: {metrics['wall_time_seconds']:.1f}s")
    return "\n".join(lines) + "\n"


def render_report_markdown(
    audit_done: bool, t11_done: bool, wall: float, versions: dict[str, str]
) -> str:
    lines = [
        "# T26 Audit + T11 Baseline — Kaggle CPU Run Report",
        "",
        f"- Audit A1-A8 computed: {audit_done}",
        f"- T11 baseline computed: {t11_done}",
        f"- Wall time: {wall:.1f}s",
        f"- Versions: {json.dumps(versions)}",
        "",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="T26 audit A1-A8 + T11 TF-IDF baseline (Kaggle CPU kernel)."
    )
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--skip-t11", action="store_true", help="Only run the audit.")
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = build_parser().parse_args(argv)

    verify_embedded_modules()
    _log(f"Kernel {KERNEL_ID} starting (embedded modules verified)")
    versions = collect_runtime_versions()
    _log(
        f"Runtime: python={versions['python']}, numpy={versions['numpy']}, "
        f"sklearn={versions['sklearn']}"
    )

    parquet_path = resolve_input_parquet(args.input_root)
    _log(f"Loading dataset from {parquet_path}")
    df = pd.read_parquet(parquet_path)
    df["_idx"] = np.arange(len(df), dtype=np.int64)
    _log(f"Loaded {len(df):,} rows")

    audit = run_audit(df, mask_host_tokens)
    audit_json = json.dumps(audit, indent=2, ensure_ascii=False)
    audit_out_dir = args.out_dir / "outputs" / "t26"
    audit_out_dir.mkdir(parents=True, exist_ok=True)
    (audit_out_dir / "data_audit_a1_a8.json").write_text(audit_json, encoding="utf-8")
    (audit_out_dir / "AUDIT_A1_A8.md").write_text(audit["markdown_table"], encoding="utf-8")
    _log("Audit written")

    t11_done = False
    if not args.skip_t11:
        t11_metrics = run_t11_phase(df, args.out_dir)
        t11_out_dir = args.out_dir / "outputs" / "t11"
        t11_out_dir.mkdir(parents=True, exist_ok=True)
        (t11_out_dir / "t11_metrics.json").write_text(
            json.dumps(t11_metrics, indent=2, default=str), encoding="utf-8"
        )
        (t11_out_dir / "T11_RESULTS.md").write_text(
            render_t11_markdown(t11_metrics), encoding="utf-8"
        )
        t11_done = True
        _log("T11 baseline written")

    wall = float(time.perf_counter() - t0)
    report = render_report_markdown(True, t11_done, wall, versions)
    (args.out_dir / "T26_AUDIT_T11_REPORT.md").write_text(report, encoding="utf-8")
    _log(f"Done in {wall:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

METRICS_INIT = (
    '"""Minimal metrics package for the self-contained T26 kernel."""\n'
    "\n"
    "from __future__ import annotations\n"
    "\n"
    "from .bootstrap import balanced_accuracy, host_cluster_bootstrap, per_host_macro_f1\n"
    "from .classification import macro_f1\n"
    "\n"
    '__all__ = ["balanced_accuracy", "host_cluster_bootstrap", "per_host_macro_f1", "macro_f1"]\n'
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for relpath, content in files.items():
            zf.writestr(relpath, content)
    return buf.getvalue()


def main() -> int:
    classification_src = _read(SRC / "metrics" / "classification.py")
    bootstrap_src = _read(SRC / "metrics" / "bootstrap.py")
    data_audit_src = _read(SRC / "analysis" / "data_audit.py")
    pkg_init_src = _read(SRC / "__init__.py")
    analysis_init_src = _read(SRC / "analysis" / "__init__.py")
    metrics_init_src = METRICS_INIT

    files = {
        "soc_agent/__init__.py": pkg_init_src,
        "soc_agent/metrics/__init__.py": metrics_init_src,
        "soc_agent/metrics/classification.py": classification_src,
        "soc_agent/metrics/bootstrap.py": bootstrap_src,
        "soc_agent/analysis/__init__.py": analysis_init_src,
        "soc_agent/analysis/data_audit.py": data_audit_src,
    }

    zip_bytes = _build_zip(files)
    b64 = base64.b64encode(zip_bytes).decode("ascii")

    shas = {rel: hashlib.sha256(content.encode("utf-8")).hexdigest() for rel, content in files.items()}
    embedded_modules_literal = repr(shas)

    mask_src = MASK_CONSTANTS + "\n\n" + inspect.getsource(mask_host_tokens)

    footer = FOOTER
    footer = footer.replace("__EMBEDDED_MODULES__", embedded_modules_literal)
    footer = footer.replace("__MASK_FUNCTION__", mask_src)

    out = HEADER + "\n" + f"_EMBEDDED_PKG_B64 = {b64!r}\n" + footer
    out_path = OUT_DIR / "main.py"
    out_path.write_text(out, encoding="utf-8")
    print(f"Wrote {out_path} ({len(out)} bytes)")
    print("Embedded SHA256:")
    for rel, sha in shas.items():
        print(f"  {rel}: {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
