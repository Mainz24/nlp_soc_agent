"""Build the self-contained T31 ``T19-Clean`` Kaggle GPU kernel.

Embeds a minimal ``soc_agent`` package (``modeling.hierarchical``, ``modeling.t31``,
``metrics.classification``, ``metrics.bootstrap``) as a base64 zip and a host-token
masking helper into a single ``main.py`` so the kernel runs on Kaggle without access
to the repository source tree.

The kernel implements the honest host-disjoint protocol (``manifests/t31-t19-clean-impl.md``):
frozen SecBERT fold encoders + 2-layer ``WindowAggregator``, 5 seeds, host-tempered
ERM, EMA, left-padded windows (all rows), K in {1, 3, 5, 7, 15}, and 0-parameter
factorization ``K1 x K7 / K15``.

Usage::

    .venv/bin/python scripts/build_t31_kernel.py

Writes ``outputs/kaggle/t31-t19-clean/main.py``.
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
OUT_DIR = REPO / "outputs" / "kaggle" / "t31-t19-clean"

sys.path.insert(0, str(REPO / "src"))
from soc_agent.serialization.serializer import mask_host_tokens  # noqa: E402

MASK_CONSTANTS = r"""_HOST_KV_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])(host=)([^\s\]|]+)")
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
"""

HEADER = r'''#!/usr/bin/env python3
"""Self-contained Kaggle GPU kernel: T31 ``T19-Clean`` (honest protocol) + K1xK7/K15 factorization.

Kernel ID: mainz24/soc-agent-t31-t19-clean (GPU, internet enabled).

Implements the pre-registered honest re-run of T19 (``manifests/T25_preregistration.md``,
``manifests/t31-t19-clean-impl.md``):

- Frozen SecBERT fold encoders ``Mainz24/secbert-soc-tactic@fold-{f}`` encode all
  events (fp16), cached to disk and deleted after each fold.
- Left-padded windows covering ALL rows for K in {1, 3, 5, 7, 15}.
- Outer fold read exactly once; epoch/best selection only on host-grouped inner_val.
- Host-tempered ERM (sample weight N_host^-0.5), EMA weights (decay 0.99), 5 seeds.
- 0-parameter factorization P_K1(benign) x P_K(c|attack) for K in {5, 7, 15}.
- Host-cluster bootstrap CIs (B=2000) on pooled macro-F1 and paired delta vs K=1.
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
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support  # noqa: E402

# Override batch runner API endpoint before UserSecretsClient resolves base URL.
os.environ["KAGGLE_URL_BASE"] = "https://www.kaggle.com"
try:
    from kaggle_secrets import UserSecretsClient
except ImportError:
    UserSecretsClient = None  # type: ignore[assignment]
try:
    from transformers import AutoModel, AutoTokenizer, set_seed
except ImportError:  # pragma: no cover - transformers is present on Kaggle GPU images
    AutoModel = AutoTokenizer = None  # type: ignore[assignment]
    set_seed = None  # type: ignore[assignment]

from soc_agent.metrics.bootstrap import (  # noqa: E402
    balanced_accuracy,
    host_cluster_bootstrap,
    paired_host_bootstrap_delta,
    per_host_macro_f1,
)
from soc_agent.metrics.classification import macro_f1  # noqa: E402
from soc_agent.modeling.hierarchical import WindowAggregator  # noqa: E402
from soc_agent.modeling.t31 import (  # noqa: E402
    apply_mask_to_embeddings,
    build_left_padded_window_index,
    ema_init,
    ema_update,
    factorize_benign_attack,
    host_tempered_sample_weights,
    make_host_grouped_inner_split,
    mask_lab_markers,
)

# ---------------------------------------------------------------------------
# Host-token masking (byte-identical convention to soc_agent.serialization)
# ---------------------------------------------------------------------------

__MASK_FUNCTION__


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

KERNEL_ID = "mainz24/soc-agent-t31-t19-clean"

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
BENIGN_ID = 7
ATTACK_CLASS_IDS = list(range(7))

SEEDS = [42, 1337, 2026, 7, 123]
K_GRID = [1, 3, 5, 7, 15]
FACTORIZATION_KS = [5, 7, 15]  # K=5 exploratory, K=7/15 primary

N_EPOCHS = 8
EMA_DECAY = 0.99
LR = 1e-3
WEIGHT_DECAY = 0.01
BATCH_SIZE = 512
VAL_EVERY = 5

ENCODER_REPO_ID = "Mainz24/secbert-soc-tactic"
ENCODER_MAX_LENGTH = 128
ENCODER_BATCH_SIZE = 128
DEFAULT_HIDDEN_DIM = 768

D_MODEL = 256
N_LAYERS = 2
N_HEADS = 4
FF_DIM = 512
DROPOUT = 0.15

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42


def _log(msg: str) -> None:
    print(f"[KAGGLE-T31] {msg}", flush=True)


def load_runtime_env() -> None:
    """Populate HF_TOKEN from Kaggle Secrets when not already set."""
    if UserSecretsClient is not None:
        try:
            client = UserSecretsClient()
            for env_name in ("HF_TOKEN",):
                if os.environ.get(env_name):
                    continue
                try:
                    secret_val = client.get_secret(env_name)
                    if secret_val:
                        os.environ[env_name] = secret_val.strip()
                except Exception as exc:  # pragma: no cover - depends on secret availability
                    _log(f"warning: could not read Kaggle secret {env_name}: {exc}")
        except Exception as exc:  # pragma: no cover
            _log(f"warning: UserSecretsClient init failed: {exc}")


def resolve_input_parquet(input_root: str | Path) -> Path:
    root = Path(input_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Kaggle input root not a directory: {root}")
    candidates = sorted(root.rglob("tactics_v1.parquet"))
    if not candidates:
        raise FileNotFoundError(f"tactics_v1.parquet not found under {root}")
    return candidates[0]


def _resolve_writable_dir(preferred: str | Path, fallback_name: str) -> Path:
    target = Path(preferred)
    try:
        target.mkdir(parents=True, exist_ok=True)
        return target
    except OSError:
        fallback = Path(tempfile.gettempdir()) / fallback_name
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


# ---------------------------------------------------------------------------
# Frozen encoder: encode all events to fp16
# ---------------------------------------------------------------------------


def encode_all_events_frozen(
    texts: list[str],
    fold_idx: int,
    hf_token: str | None,
    device: torch.device,
) -> tuple[np.ndarray, int]:
    if AutoModel is None or AutoTokenizer is None:
        raise RuntimeError("transformers is required but not installed.")
    t0 = time.perf_counter()
    revision = f"fold-{fold_idx}"
    try:
        tokenizer = AutoTokenizer.from_pretrained(ENCODER_REPO_ID, revision=revision, token=hf_token)
        raw_encoder = AutoModel.from_pretrained(ENCODER_REPO_ID, revision=revision, token=hf_token)
    except Exception as exc:
        raise RuntimeError(
            f"[T31] failed to load frozen fold encoder {ENCODER_REPO_ID}@fold-{fold_idx}: {exc}"
        ) from exc

    raw_encoder.requires_grad_(False)
    raw_encoder.eval()
    encoder_dim = int(getattr(getattr(raw_encoder, "config", None), "hidden_size", DEFAULT_HIDDEN_DIM))
    use_fp16 = device.type == "cuda"
    if use_fp16:
        raw_encoder = raw_encoder.half()
    raw_encoder = raw_encoder.to(device)
    eval_encoder = (
        torch.nn.DataParallel(raw_encoder)
        if (device.type == "cuda" and torch.cuda.device_count() > 1)
        else raw_encoder
    )
    eval_encoder.eval()

    n_total = len(texts)
    embeddings = np.empty((n_total, encoder_dim), dtype=np.float16)
    lengths = np.fromiter((len(t) for t in texts), dtype=np.int32, count=n_total)
    len_order = np.argsort(lengths, kind="mergesort")

    with torch.no_grad():
        for start in range(0, n_total, ENCODER_BATCH_SIZE):
            batch_indices = len_order[start : start + ENCODER_BATCH_SIZE]
            batch_texts = [texts[int(i)] for i in batch_indices]
            enc_inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=ENCODER_MAX_LENGTH,
                return_tensors="pt",
            )
            enc_inputs = {k: v.to(device) for k, v in enc_inputs.items()}
            outputs = eval_encoder(**enc_inputs)
            if getattr(outputs, "last_hidden_state", None) is not None:
                cls_vec = outputs.last_hidden_state[:, 0, :]
            elif getattr(outputs, "hidden_states", None):
                cls_vec = outputs.hidden_states[-1][:, 0, :]
            else:
                raise RuntimeError("Frozen encoder output missing last_hidden_state.")
            embeddings[batch_indices] = cls_vec.detach().cpu().to(torch.float16).numpy()

    elapsed = time.perf_counter() - t0
    _log(f"encoded fold {fold_idx} events in {elapsed:.2f}s (n={n_total}, dim={encoder_dim})")
    del eval_encoder, raw_encoder, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embeddings, encoder_dim


# ---------------------------------------------------------------------------
# Aggregator forward / evaluation / prediction helpers
# ---------------------------------------------------------------------------


def _forward(
    aggregator: WindowAggregator,
    embeddings: np.ndarray,
    win_rows: np.ndarray,
    mask: np.ndarray,
    positions: np.ndarray,
    batch_size: int,
    device: torch.device,
    return_logits: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    n_pos = int(positions.shape[0])
    preds = np.empty(n_pos, dtype=np.int64)
    logits_all = np.empty((n_pos, N_CLASSES), dtype=np.float32) if return_logits else None
    with torch.no_grad():
        for start in range(0, n_pos, batch_size):
            end = min(start + batch_size, n_pos)
            b_pos = positions[start:end]
            b_win = win_rows[b_pos]
            b_mask = mask[b_pos]
            safe_rows = np.where(b_mask, b_win, 0).astype(np.int64)
            b_emb = torch.from_numpy(embeddings[safe_rows]).to(device, torch.float32)
            b_mask_t = torch.from_numpy(b_mask).to(device, torch.bool)
            b_emb = apply_mask_to_embeddings(b_emb, b_mask_t)
            logits = aggregator(b_emb, mask=b_mask_t)
            preds[start:end] = logits.argmax(dim=-1).cpu().numpy()
            if return_logits:
                logits_all[start:end] = logits.cpu().to(torch.float32).numpy()
    return preds, logits_all


def evaluate_macro_f1(
    aggregator: WindowAggregator,
    embeddings: np.ndarray,
    win_rows: np.ndarray,
    mask: np.ndarray,
    positions: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> float:
    preds, _ = _forward(
        aggregator, embeddings, win_rows, mask, positions, batch_size, device, return_logits=False
    )
    return float(f1_score(y[positions], preds, average="macro", zero_division=0))


def predict_proba(
    aggregator: WindowAggregator,
    embeddings: np.ndarray,
    win_rows: np.ndarray,
    mask: np.ndarray,
    positions: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    _, logits = _forward(
        aggregator, embeddings, win_rows, mask, positions, batch_size, device, return_logits=True
    )
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    proba = exp_scores / np.maximum(np.sum(exp_scores, axis=-1, keepdims=True), 1e-12)
    return proba.astype(np.float16)


def train_aggregator_one_seed(
    *,
    seed: int,
    fold_idx: int,
    win_k: int,
    aggregator: WindowAggregator,
    embeddings: np.ndarray,
    win_rows: np.ndarray,
    mask: np.ndarray,
    y_sorted: np.ndarray,
    inner_train_pos: np.ndarray,
    inner_val_pos: np.ndarray,
    inner_train_w: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Train one aggregator with host-tempered ERM + EMA; return best inner_val EMA shadow."""
    optimizer = torch.optim.AdamW(aggregator.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    ema = ema_init(aggregator.state_dict())
    best_mf1 = -1.0
    best_ema: dict[str, torch.Tensor] = {k: v.clone() for k, v in ema.items()}
    n_train = int(inner_train_pos.shape[0])

    for epoch in range(1, N_EPOCHS + 1):
        aggregator.train()
        rng = np.random.default_rng(seed + fold_idx * 1009 + win_k * 97 + epoch)
        perm = rng.permutation(n_train)
        epoch_loss = 0.0
        for start in range(0, n_train, BATCH_SIZE):
            b_idx = perm[start : start + BATCH_SIZE]
            b_pos = inner_train_pos[b_idx]
            b_win = win_rows[b_pos]
            b_mask = mask[b_pos]
            safe_rows = np.where(b_mask, b_win, 0).astype(np.int64)
            b_emb = torch.from_numpy(embeddings[safe_rows]).to(device, torch.float32)
            b_mask_t = torch.from_numpy(b_mask).to(device, torch.bool)
            b_emb = apply_mask_to_embeddings(b_emb, b_mask_t)
            b_y = torch.from_numpy(y_sorted[b_pos]).to(device, torch.long)
            b_w = torch.from_numpy(inner_train_w[b_idx]).to(device, torch.float32)

            optimizer.zero_grad(set_to_none=True)
            logits = aggregator(b_emb, mask=b_mask_t)
            loss = F.cross_entropy(logits, b_y, reduction="none")
            loss = (loss * b_w).mean()
            loss.backward()
            optimizer.step()
            ema_update(ema, aggregator.state_dict(), EMA_DECAY)
            epoch_loss += float(loss.item()) * int(len(b_idx))

        aggregator.eval()
        prev_state = {k: v.clone() for k, v in aggregator.state_dict().items()}
        aggregator.load_state_dict(ema)
        val_mf1 = evaluate_macro_f1(
            aggregator, embeddings, win_rows, mask, inner_val_pos, y_sorted, BATCH_SIZE, device
        )
        aggregator.load_state_dict(prev_state)

        _log(
            f"fold={fold_idx} K={win_k} seed={seed} epoch={epoch} "
            f"loss={epoch_loss / max(1, n_train):.4f} inner_val_mf1={val_mf1:.4f}"
        )
        if val_mf1 > best_mf1 + 1e-12:
            best_mf1 = val_mf1
            best_ema = {k: v.clone() for k, v in ema.items()}

    return best_ema


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _attack_only_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=ATTACK_CLASS_IDS, average="macro", zero_division=0))


def _per_class_f1_recall(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float]]:
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(N_CLASSES)), average=None, zero_division=0
    )
    return {
        ID2LABEL[c]: {"f1": float(f1[c]), "recall": float(rec[c]), "precision": float(prec[c])}
        for c in range(N_CLASSES)
    }


def compute_variant_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    host: np.ndarray,
    fold: np.ndarray,
    *,
    per_seed_preds: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    folds = sorted(int(v) for v in np.unique(fold))
    per_fold: dict[str, float] = {}
    for f in folds:
        m = fold == f
        per_fold[str(f)] = float(f1_score(y_true[m], y_pred[m], average="macro", zero_division=0))

    ci = host_cluster_bootstrap(
        y_true, y_pred, host, fold, metric_fn=macro_f1, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
    )

    seed_f1s: list[float] = []
    if per_seed_preds:
        for sp in per_seed_preds:
            seed_f1s.append(float(f1_score(y_true, sp, average="macro", zero_division=0)))
    seed_mean = float(np.mean(seed_f1s)) if seed_f1s else None
    seed_std = float(np.std(seed_f1s, ddof=1)) if len(seed_f1s) > 1 else 0.0

    per_host = per_host_macro_f1(y_true, y_pred, host, fold)
    host_vals = list(per_host.values())
    host_summary = {
        "n_hosts": len(host_vals),
        "mean": float(np.mean(host_vals)) if host_vals else 0.0,
        "std": float(np.std(host_vals)) if host_vals else 0.0,
        "min": float(np.min(host_vals)) if host_vals else 0.0,
        "max": float(np.max(host_vals)) if host_vals else 0.0,
    }

    return {
        "pooled_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "seed_mean_macro_f1": seed_mean,
        "seed_std_macro_f1": seed_std,
        "per_fold_macro_f1": per_fold,
        "attack_only_7cls_macro_f1": _attack_only_macro_f1(y_true, y_pred),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy(y_true, y_pred, n_classes=N_CLASSES)),
        "per_class": _per_class_f1_recall(y_true, y_pred),
        "per_host_macro_f1": host_summary,
        "bootstrap_ci": ci,
    }


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def render_results_markdown(variants: dict[str, dict[str, Any]]) -> str:
    lines = [
        "# T31 `T19-Clean` Results — honest host-disjoint protocol + K1xK factorization",
        "",
        "primary: pooled OOF macro-F1 (mean over 5 seeds). CI = host-cluster bootstrap (B=2000, seed 42).",
        "",
        "| variant | macro-F1 | mean±std (5 seeds) | CI 95% | fold0 | fold1 | fold2 | attack-only | acc | bal-acc |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in variants.items():
        if name == "delta":
            continue
        ci = m["bootstrap_ci"]
        per_fold = m["per_fold_macro_f1"]
        lines.append(
            f"| {name} | {m['pooled_macro_f1']:.4f} | "
            f"{m['seed_mean_macro_f1']:.4f}±{m['seed_std_macro_f1']:.4f} | "
            f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] | "
            f"{per_fold.get('0', 0.0):.4f} | {per_fold.get('1', 0.0):.4f} | "
            f"{per_fold.get('2', 0.0):.4f} | {m['attack_only_7cls_macro_f1']:.4f} | "
            f"{m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} |"
        )
    lines.append("")
    if "delta" in variants:
        d = variants["delta"]
        lines.append("## Paired delta vs K=1 baseline (host-cluster bootstrap)")
        for name, dm in d.items():
            lines.append(
                f"- {name}: Δ={dm['point']:.4f} CI [{dm['ci_low']:.4f}, {dm['ci_high']:.4f}]"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="T31 T19-Clean honest protocol (Kaggle GPU kernel).")
    p.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    p.add_argument("--folds", type=str, default="0,1,2")
    p.add_argument("--ks", type=str, default="1,3,5,7,15")
    p.add_argument("--seeds", type=str, default="42,1337,2026,7,123")
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--n-bootstrap", type=int, default=None)
    p.add_argument("--smoke", action="store_true", help="1 epoch, single seed, 2 bootstrap draws.")
    return p


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    global N_EPOCHS, N_BOOTSTRAP  # noqa: PLW0603

    verify_embedded_modules()
    _log(f"kernel {KERNEL_ID} starting (embedded modules verified)")

    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]
    ks = [int(x) for x in args.ks.split(",") if x.strip() != ""]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip() != ""]
    if args.max_epochs is not None:
        N_EPOCHS = int(args.max_epochs)
    if args.n_bootstrap is not None:
        N_BOOTSTRAP = int(args.n_bootstrap)
    if args.smoke:
        N_EPOCHS = 1
        N_BOOTSTRAP = 2
        seeds = seeds[:1]
        _log("smoke mode: 1 epoch, 1 seed, 2 bootstrap draws")

    t_start = time.perf_counter()
    load_runtime_env()
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None

    parquet_path = resolve_input_parquet(args.input_root)
    _log(f"loading dataset from {parquet_path}")
    df = pd.read_parquet(parquet_path)
    df["_idx"] = np.arange(len(df), dtype=np.int64)
    n = len(df)
    _log(f"loaded {n:,} rows")

    required = ("text", "host", "ts", "label_tactic", "fold")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"dataset missing columns: {missing}")
    if "label_id" not in df.columns:
        df["label_id"] = df["label_tactic"].map(LABEL2ID)
    if df["label_id"].isna().any():
        raise ValueError("label_tactic contains values missing from the fixed LABEL2ID map.")
    df["label_id"] = df["label_id"].astype(np.int64)
    y_oof = df["label_id"].to_numpy()
    host_oof = df["host"].astype(str).to_numpy()
    fold_oof = df["fold"].astype(np.int64).to_numpy()
    idx_oof = np.arange(n, dtype=np.int64)
    folds_present = sorted(int(v) for v in np.unique(fold_oof).tolist())
    if folds_present != [0, 1, 2]:
        raise ValueError(f"expected folds 0,1,2 but found {folds_present}.")
    if int(y_oof.min()) < 0 or int(y_oof.max()) >= N_CLASSES:
        raise ValueError("label_id values outside [0, 8).")

    texts_host_masked = [
        mask_host_tokens(str(t), host=None if pd.isna(h) else str(h))
        for t, h in zip(df["text"].tolist(), df["host"].tolist(), strict=True)
    ]
    texts_for_encoder = mask_lab_markers(texts_host_masked)
    _lab_masked_rows = sum(
        1 for a, b in zip(texts_host_masked, texts_for_encoder, strict=True) if a != b
    )
    _log(f"lab_masked_rows={_lab_masked_rows} lab_masked_share={_lab_masked_rows / max(1, n):.6f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"device={device}, gpu_count={torch.cuda.device_count() if device.type == 'cuda' else 0}")

    n_seeds = len(seeds)
    oof_proba: dict[int, np.ndarray] = {k: np.empty((n_seeds, n, N_CLASSES), dtype=np.float16) for k in ks}

    # Reference window index (K=1) supplies per-row fold/host in sorted order.
    ref_win = build_left_padded_window_index(
        df, 1, host_col="host", ts_col="ts", label_col="label_id", fold_col="fold"
    )
    sorted_fold = ref_win.fold
    sorted_host = ref_win.host
    sorted_last_idx = ref_win.last_idx

    window_indices: dict[int, Any] = {}
    for k in ks:
        window_indices[k] = build_left_padded_window_index(
            df, k, host_col="host", ts_col="ts", label_col="label_id", fold_col="fold"
        )
        _log(f"K={k}: window index built ({window_indices[k].n_windows:,} windows)")

    out_root = _resolve_writable_dir(args.out_dir / "outputs" / "t31", "soc_t31_outputs")
    cache_dir = _resolve_writable_dir(args.out_dir / "emb_cache", "soc_t31_emb_cache")

    per_fold_wall: dict[str, float] = {}
    for fold_idx in folds:
        fold_t0 = time.perf_counter()
        _log(f"=== fold {fold_idx}: encoding all events ===")
        embeddings, encoder_dim = encode_all_events_frozen(
            texts_for_encoder, fold_idx, hf_token, device
        )
        cache_path = cache_dir / f"emb_fold{fold_idx}.npy"
        np.save(cache_path, embeddings)
        _log(f"cached embeddings to {cache_path} ({cache_path.stat().st_size / 1e6:.0f} MB)")

        train_pool = sorted_fold != fold_idx
        outer_test = sorted_fold == fold_idx
        outer_test_last_idx = sorted_last_idx[outer_test]

        train_hosts = np.unique(sorted_host[train_pool])
        inner_train_hosts, inner_val_hosts = make_host_grouped_inner_split(train_hosts, val_every=VAL_EVERY)
        inner_train_mask = train_pool & np.isin(sorted_host, inner_train_hosts)
        inner_val_mask = train_pool & np.isin(sorted_host, inner_val_hosts)
        inner_train_pos = np.flatnonzero(inner_train_mask)
        inner_val_pos = np.flatnonzero(inner_val_mask)
        _log(
            f"fold={fold_idx}: inner_train={len(inner_train_pos):,} inner_val={len(inner_val_pos):,} "
            f"outer_test={int(outer_test.sum()):,} (val_hosts={len(inner_val_hosts)})"
        )

        for win_k in ks:
            win = window_indices[win_k]
            y_sorted = win.y
            inner_train_w = host_tempered_sample_weights(win.host[inner_train_pos])
            k_t0 = time.perf_counter()
            for seed_idx, seed in enumerate(seeds):
                if set_seed is not None:
                    set_seed(seed)
                agg_max_window = win_k if win_k > 1 else 7
                aggregator = WindowAggregator(
                    num_labels=N_CLASSES,
                    encoder_dim=encoder_dim,
                    d_model=D_MODEL,
                    n_layers=N_LAYERS,
                    n_heads=N_HEADS,
                    ff_dim=FF_DIM,
                    dropout=DROPOUT,
                    max_window=agg_max_window,
                    seed=seed,
                ).to(device)

                best_ema = train_aggregator_one_seed(
                    seed=seed,
                    fold_idx=fold_idx,
                    win_k=win_k,
                    aggregator=aggregator,
                    embeddings=embeddings,
                    win_rows=win.win_rows,
                    mask=win.mask,
                    y_sorted=y_sorted,
                    inner_train_pos=inner_train_pos,
                    inner_val_pos=inner_val_pos,
                    inner_train_w=inner_train_w,
                    device=device,
                )

                aggregator.eval()
                aggregator.load_state_dict(best_ema)
                proba = predict_proba(
                    aggregator,
                    embeddings,
                    win.win_rows,
                    win.mask,
                    np.flatnonzero(outer_test),
                    BATCH_SIZE,
                    device,
                )
                oof_proba[win_k][seed_idx, outer_test_last_idx, :] = proba
                del aggregator
            _log(f"fold={fold_idx} K={win_k}: done in {time.perf_counter() - k_t0:.1f}s")

        per_fold_wall[str(fold_idx)] = float(time.perf_counter() - fold_t0)
        _log(f"=== fold {fold_idx} done in {per_fold_wall[str(fold_idx)]:.1f}s ===")
        del embeddings
        if cache_path.exists():
            cache_path.unlink()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Metrics (mean-over-seeds probabilities), factorization, delta CI
    # ------------------------------------------------------------------
    variants: dict[str, dict[str, Any]] = {}
    p_mean: dict[int, np.ndarray] = {}
    for win_k in ks:
        pm = oof_proba[win_k].astype(np.float32).mean(axis=0)
        p_mean[win_k] = pm
        y_pred = np.argmax(pm, axis=-1).astype(np.int64)
        per_seed_preds = [np.argmax(oof_proba[win_k][s], axis=-1).astype(np.int64) for s in range(n_seeds)]
        variants[f"K={win_k}"] = compute_variant_metrics(
            y_oof, y_pred, host_oof, fold_oof, per_seed_preds=per_seed_preds
        )

    if 1 not in ks:
        _log("warning: K=1 not present; factorization and delta vs K=1 skipped.")
        base_pred: np.ndarray | None = None
        fact_ks: list[int] = []
    else:
        base_pred = np.argmax(p_mean[1], axis=-1).astype(np.int64)
        fact_ks = [fk for fk in FACTORIZATION_KS if fk in ks]

    for fk in fact_ks:
        p_fact = factorize_benign_attack(p_mean[1], p_mean[fk], benign_id=BENIGN_ID)
        y_pred = np.argmax(p_fact, axis=-1).astype(np.int64)
        per_seed_preds = [
            np.argmax(
                factorize_benign_attack(oof_proba[1][s], oof_proba[fk][s], benign_id=BENIGN_ID),
                axis=-1,
            ).astype(np.int64)
            for s in range(n_seeds)
        ]
        variants[f"K1xK{fk}"] = compute_variant_metrics(
            y_oof, y_pred, host_oof, fold_oof, per_seed_preds=per_seed_preds
        )

    delta: dict[str, dict[str, Any]] = {}
    for fk in fact_ks:
        p_fact = factorize_benign_attack(p_mean[1], p_mean[fk], benign_id=BENIGN_ID)
        y_pred = np.argmax(p_fact, axis=-1).astype(np.int64)
        delta[f"K1xK{fk}-K1"] = paired_host_bootstrap_delta(
            y_oof, base_pred, y_pred, host_oof, fold_oof,
            metric_fn=macro_f1, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED,
        )

    wall = float(time.perf_counter() - t_start)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    gpu_hours = wall * max(1, n_gpus) / 3600.0

    metrics_payload = {
        "kernel_id": KERNEL_ID,
        "primary_metric": "pooled_macro_f1",
        "n_rows": n,
        "n_seeds": n_seeds,
        "seeds": seeds,
        "k_grid": ks,
        "factorization_ks": FACTORIZATION_KS,
        "variants": variants,
        "delta_vs_k1": delta,
        "wall_time_seconds": wall,
        "gpu_hours": gpu_hours,
        "per_fold_wall_seconds": per_fold_wall,
    }
    (out_root / "t31_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    (out_root / "T31_RESULTS.md").write_text(
        render_results_markdown({**variants, "delta": delta}), encoding="utf-8"
    )

    oof_path = out_root / "t31_oof_probabilities.npz"
    np.savez_compressed(
        oof_path,
        idx=idx_oof,
        y_true=y_oof.astype(np.int8),
        host=host_oof,
        fold=fold_oof.astype(np.int8),
        **{f"proba_k{k}": oof_proba[k] for k in ks},
    )
    _log(f"wrote OOF probabilities to {oof_path} ({oof_path.stat().st_size / 1e6:.0f} MB)")

    run_manifest = {
        "kernel_id": KERNEL_ID,
        "seeds": seeds,
        "k_grid": ks,
        "factorization_ks": FACTORIZATION_KS,
        "epochs": N_EPOCHS,
        "ema_decay": EMA_DECAY,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "val_every": VAL_EVERY,
        "encoder_repo_id": ENCODER_REPO_ID,
        "encoder_max_length": ENCODER_MAX_LENGTH,
        "aggregator": {"d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": N_HEADS, "ff_dim": FF_DIM, "dropout": DROPOUT},
        "wall_time_seconds": wall,
        "gpu_hours": gpu_hours,
        "per_fold_wall_seconds": per_fold_wall,
    }
    (out_root / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    _log(f"done in {wall:.1f}s ({gpu_hours:.2f} GPU-hours)")
    for name, m in variants.items():
        _log(f"{name}: pooled_macro_f1={m['pooled_macro_f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
'''

METRICS_INIT = (
    '"""Minimal metrics package for the self-contained T31 kernel."""\n'
    "\n"
    "from __future__ import annotations\n"
    "\n"
    "from .bootstrap import (\n"
    "    balanced_accuracy,\n"
    "    host_cluster_bootstrap,\n"
    "    paired_host_bootstrap_delta,\n"
    "    per_host_macro_f1,\n"
    ")\n"
    "from .classification import macro_f1\n"
    "\n"
    "__all__ = [\n"
    '    "balanced_accuracy",\n'
    '    "host_cluster_bootstrap",\n'
    '    "paired_host_bootstrap_delta",\n'
    '    "per_host_macro_f1",\n'
    '    "macro_f1",\n'
    "]\n"
)

MODELING_INIT = (
    '"""Minimal modeling package for the self-contained T31 kernel."""\n'
    "\n"
    "from __future__ import annotations\n"
    "\n"
    "from .hierarchical import WindowAggregator\n"
    "from .t31 import (\n"
    "    LeftPaddedWindowIndex,\n"
    "    apply_mask_to_embeddings,\n"
    "    build_left_padded_window_index,\n"
    "    ema_init,\n"
    "    ema_update,\n"
    "    factorize_benign_attack,\n"
    "    host_tempered_sample_weights,\n"
    "    make_host_grouped_inner_split,\n"
    "    mask_lab_markers,\n"
    ")\n"
    "\n"
    "__all__ = [\n"
    '    "LeftPaddedWindowIndex",\n'
    '    "WindowAggregator",\n'
    '    "apply_mask_to_embeddings",\n'
    '    "build_left_padded_window_index",\n'
    '    "ema_init",\n'
    '    "ema_update",\n'
    '    "factorize_benign_attack",\n'
    '    "host_tempered_sample_weights",\n'
    '    "make_host_grouped_inner_split",\n'
    '    "mask_lab_markers",\n'
    "]\n"
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _build_zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for relpath, content in files.items():
            zf.writestr(relpath, content)
    return buf.getvalue()


def main() -> int:
    pkg_init_src = _read(SRC / "__init__.py")
    hierarchical_src = _read(SRC / "modeling" / "hierarchical.py")
    t31_src = _read(SRC / "modeling" / "t31.py")
    classification_src = _read(SRC / "metrics" / "classification.py")
    bootstrap_src = _read(SRC / "metrics" / "bootstrap.py")

    files = {
        "soc_agent/__init__.py": pkg_init_src,
        "soc_agent/modeling/__init__.py": MODELING_INIT,
        "soc_agent/modeling/hierarchical.py": hierarchical_src,
        "soc_agent/modeling/t31.py": t31_src,
        "soc_agent/metrics/__init__.py": METRICS_INIT,
        "soc_agent/metrics/classification.py": classification_src,
        "soc_agent/metrics/bootstrap.py": bootstrap_src,
    }

    zip_bytes = _build_zip(files)
    b64 = base64.b64encode(zip_bytes).decode("ascii")

    shas = {
        rel: hashlib.sha256(content.encode("utf-8")).hexdigest() for rel, content in files.items()
    }
    embedded_modules_literal = repr(shas)

    mask_src = MASK_CONSTANTS + "\n\n" + inspect.getsource(mask_host_tokens)

    footer = FOOTER
    footer = footer.replace("__EMBEDDED_MODULES__", embedded_modules_literal)
    footer = footer.replace("__MASK_FUNCTION__", mask_src)

    out = HEADER + "\n" + f"_EMBEDDED_PKG_B64 = {b64!r}\n" + footer
    out_path = OUT_DIR / "main.py"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out, encoding="utf-8")
    print(f"Wrote {out_path} ({len(out)} bytes)")
    print("Embedded SHA256:")
    for rel, sha in shas.items():
        print(f"  {rel}: {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
