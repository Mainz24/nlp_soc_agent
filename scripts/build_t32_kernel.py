"""Build the self-contained T32 ``Schema-Aware`` Kaggle GPU kernel (G2 A/B).

Embeds a minimal ``soc_agent`` package (``modeling.hierarchical``,
``modeling.t31``, ``modeling.t32``, ``metrics.classification``,
``metrics.bootstrap``) as a base64 zip plus a host-token masking helper into a
single ``main.py`` so the kernel runs on Kaggle without access to the repository
source tree.

The kernel implements the G2 schema-aware A/B study (``manifests/t32-schema-aware-impl.md``):

- Track A (1152-d): frozen ``[SecBERT_768 || MiniLM_384]`` event embeddings.
- Track B (1216-d): Track A || 64-d metadata embedding (learnable event_code/
  channel lookups + empty/IP/hash flags + log1p(Δt) + 16-bin eid histogram).
- Honest T31 protocol (inner_val, EMA, host-tempered ERM, 5 seeds, K in {1,7},
  K1xK7 factorization), both tracks in a single kernel.
- Explicit G2 verdict (B - A per fold + paired host-cluster CI delta).

Usage::

    .venv/bin/python scripts/build_t32_kernel.py

Writes ``outputs/kaggle/t32-schema-aware/main.py``.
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
OUT_DIR = REPO / "outputs" / "kaggle" / "t32-schema-aware"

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
"""Self-contained Kaggle GPU kernel: T32 Schema-Aware A/B (G2 verdict).

Kernel ID: mainz24/soc-agent-t32-schema-aware (GPU, internet enabled).

Implements the G2 schema-aware A/B study (``manifests/t32-schema-aware-impl.md``)
on the honest T31 protocol:

- Track A (1152-d): frozen ``[SecBERT_768 || MiniLM_384]`` event embeddings
  (SecBERT fold-f private encoder + public MiniLM, both frozen).
- Track B (1216-d): Track A || 64-d metadata embedding (learnable event_code/
  channel lookups + is_empty_img/is_empty_cmd/has_ip/has_hashes flags +
  log1p(Δt) + 16-bin eid histogram over the K-window).
- 2-layer WindowAggregator on both tracks, K in {1, 7}, 5 seeds, host-tempered
  ERM, EMA (decay 0.99), left-padded windows (all rows), inner-val only.
- 0-parameter factorization P_K1(benign) x P_K7(c|attack) for both tracks.
- Explicit G2 verdict: B - A per fold + paired host-cluster bootstrap CI.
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
import torch.nn as nn  # noqa: E402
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
from soc_agent.modeling.t32 import (  # noqa: E402
    HIST_BINS,
    MINILM_DIM,
    SECBERT_DIM,
    TRACK_A_DIM,
    TRACK_B_DIM,
    SchemaMetadataEmbedding,
    build_event_code_histogram,
    build_fixed_metadata,
    build_row_features,
    fit_vocab,
)

# ---------------------------------------------------------------------------
# Host-token masking (byte-identical convention to soc_agent.serialization)
# ---------------------------------------------------------------------------

__MASK_FUNCTION__


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

KERNEL_ID = "mainz24/soc-agent-t32-schema-aware"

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
K_GRID = [1, 7]
FACTORIZATION_KS = [7]  # K1 x K7
TRACKS = ["A", "B"]

N_EPOCHS = 8
EMA_DECAY = 0.99
LR = 1e-3
WEIGHT_DECAY = 0.01
BATCH_SIZE = 512
VAL_EVERY = 5

SECBERT_REPO_ID = "Mainz24/secbert-soc-tactic"
MINILM_REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_MAX_LENGTH = 128
ENCODER_BATCH_SIZE = 128

D_MODEL = 256
N_LAYERS = 2
N_HEADS = 4
FF_DIM = 512
DROPOUT = 0.15

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42


def _log(msg: str) -> None:
    print(f"[KAGGLE-T32] {msg}", flush=True)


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
# Frozen encoders
# ---------------------------------------------------------------------------


def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden.dtype)
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return summed / denom


def encode_texts_frozen(
    texts: list[str],
    repo_id: str,
    revision: str | None,
    hf_token: str | None,
    device: torch.device,
    *,
    pooling: str,
    default_dim: int,
    label: str,
) -> tuple[np.ndarray, int]:
    """Encode all texts with a frozen HF model to fp16; ``pooling`` in {cls, mean}."""
    if AutoModel is None or AutoTokenizer is None:
        raise RuntimeError("transformers is required but not installed.")
    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision, token=hf_token)
        raw_encoder = AutoModel.from_pretrained(repo_id, revision=revision, token=hf_token)
    except Exception as exc:
        raise RuntimeError(f"[T32] failed to load frozen encoder {repo_id}@{(revision or 'main')}: {exc}") from exc

    raw_encoder.requires_grad_(False)
    raw_encoder.eval()
    encoder_dim = int(getattr(getattr(raw_encoder, "config", None), "hidden_size", default_dim))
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
            last_hidden = outputs.last_hidden_state
            if pooling == "cls":
                vec = last_hidden[:, 0, :]
            else:
                vec = _mean_pool(last_hidden, enc_inputs["attention_mask"])
            embeddings[batch_indices] = vec.detach().cpu().to(torch.float16).numpy()

    elapsed = time.perf_counter() - t0
    _log(f"encoded {label} events in {elapsed:.2f}s (n={n_total}, dim={encoder_dim})")
    del eval_encoder, raw_encoder, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embeddings, encoder_dim


# ---------------------------------------------------------------------------
# Track B model (aggregator + learnable metadata embedding)
# ---------------------------------------------------------------------------


class TrackBModel(nn.Module):
    """WindowAggregator over Track B inputs: concat(text_emb, metadata)."""

    def __init__(self, aggregator: WindowAggregator, meta: SchemaMetadataEmbedding) -> None:
        super().__init__()
        self.aggregator = aggregator
        self.meta = meta

    def forward(
        self,
        text_emb: torch.Tensor,
        ec_ids: torch.Tensor,
        ch_ids: torch.Tensor,
        fixed: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta = self.meta(ec_ids, ch_ids, fixed)
        x = torch.cat([text_emb, meta], dim=-1)
        return self.aggregator(x, mask=mask)


# ---------------------------------------------------------------------------
# Gather / forward / eval / predict helpers (track-agnostic)
# ---------------------------------------------------------------------------


def _gather_and_call(
    model: nn.Module,
    text_emb: np.ndarray,
    meta_arrays: dict[str, np.ndarray] | None,
    b_win: np.ndarray,
    b_mask: np.ndarray,
    device: torch.device,
    is_track_b: bool,
) -> torch.Tensor:
    safe_rows = np.where(b_mask, b_win, 0).astype(np.int64)
    x = torch.from_numpy(text_emb[safe_rows]).to(device, torch.float32)
    b_mask_t = torch.from_numpy(b_mask).to(device, torch.bool)
    x = apply_mask_to_embeddings(x, b_mask_t)
    if is_track_b:
        ec = torch.from_numpy(meta_arrays["ec_ids"][safe_rows]).to(device, torch.long)
        ch = torch.from_numpy(meta_arrays["ch_ids"][safe_rows]).to(device, torch.long)
        fx = torch.from_numpy(meta_arrays["fixed"][safe_rows]).to(device, torch.float32)
        return model(x, ec, ch, fx, mask=b_mask_t)
    return model(x, mask=b_mask_t)


def _forward_logits(
    model: nn.Module,
    text_emb: np.ndarray,
    meta_arrays: dict[str, np.ndarray] | None,
    is_track_b: bool,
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
            logits = _gather_and_call(
                model, text_emb, meta_arrays, win_rows[b_pos], mask[b_pos], device, is_track_b
            )
            preds[start:end] = logits.argmax(dim=-1).cpu().numpy()
            if return_logits:
                logits_all[start:end] = logits.cpu().to(torch.float32).numpy()
    return preds, logits_all


def evaluate_macro_f1(
    model: nn.Module,
    text_emb: np.ndarray,
    meta_arrays: dict[str, np.ndarray] | None,
    is_track_b: bool,
    win_rows: np.ndarray,
    mask: np.ndarray,
    positions: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> float:
    preds, _ = _forward_logits(
        model, text_emb, meta_arrays, is_track_b, win_rows, mask, positions, batch_size, device, False
    )
    return float(f1_score(y[positions], preds, average="macro", zero_division=0))


def predict_proba(
    model: nn.Module,
    text_emb: np.ndarray,
    meta_arrays: dict[str, np.ndarray] | None,
    is_track_b: bool,
    win_rows: np.ndarray,
    mask: np.ndarray,
    positions: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    _, logits = _forward_logits(
        model, text_emb, meta_arrays, is_track_b, win_rows, mask, positions, batch_size, device, True
    )
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    proba = exp_scores / np.maximum(np.sum(exp_scores, axis=-1, keepdims=True), 1e-12)
    return proba.astype(np.float16)


def train_one_seed(
    *,
    seed: int,
    fold_idx: int,
    win_k: int,
    track: str,
    model: nn.Module,
    text_emb: np.ndarray,
    meta_arrays: dict[str, np.ndarray] | None,
    is_track_b: bool,
    win_rows: np.ndarray,
    mask: np.ndarray,
    y_sorted: np.ndarray,
    inner_train_pos: np.ndarray,
    inner_val_pos: np.ndarray,
    inner_train_w: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Train one model (aggregator [+ metadata lookups]) with host-tempered ERM + EMA."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    ema = ema_init(model.state_dict())
    best_mf1 = -1.0
    best_ema: dict[str, torch.Tensor] = {k: v.clone() for k, v in ema.items()}
    n_train = int(inner_train_pos.shape[0])

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        rng = np.random.default_rng(seed + fold_idx * 1009 + win_k * 97 + epoch)
        perm = rng.permutation(n_train)
        epoch_loss = 0.0
        for start in range(0, n_train, BATCH_SIZE):
            b_idx = perm[start : start + BATCH_SIZE]
            b_pos = inner_train_pos[b_idx]
            b_win = win_rows[b_pos]
            b_mask = mask[b_pos]
            b_y = torch.from_numpy(y_sorted[b_pos]).to(device, torch.long)
            b_w = torch.from_numpy(inner_train_w[b_idx]).to(device, torch.float32)

            optimizer.zero_grad(set_to_none=True)
            logits = _gather_and_call(model, text_emb, meta_arrays, b_win, b_mask, device, is_track_b)
            loss = F.cross_entropy(logits, b_y, reduction="none")
            loss = (loss * b_w).mean()
            loss.backward()
            optimizer.step()
            ema_update(ema, model.state_dict(), EMA_DECAY)
            epoch_loss += float(loss.item()) * int(len(b_idx))

        model.eval()
        prev_state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema)
        val_mf1 = evaluate_macro_f1(
            model, text_emb, meta_arrays, is_track_b, win_rows, mask,
            inner_val_pos, y_sorted, BATCH_SIZE, device,
        )
        model.load_state_dict(prev_state)

        _log(
            f"fold={fold_idx} K={win_k} track={track} seed={seed} epoch={epoch} "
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


def _variant_row(name: str, m: dict[str, Any]) -> str:
    ci = m["bootstrap_ci"]
    per_fold = m["per_fold_macro_f1"]
    return (
        f"| {name} | {m['pooled_macro_f1']:.4f} | "
        f"{m['seed_mean_macro_f1']:.4f}±{m['seed_std_macro_f1']:.4f} | "
        f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] | "
        f"{per_fold.get('0', 0.0):.4f} | {per_fold.get('1', 0.0):.4f} | "
        f"{per_fold.get('2', 0.0):.4f} | {m['attack_only_7cls_macro_f1']:.4f} | "
        f"{m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} |"
    )


def render_results_markdown(variants: dict[str, dict[str, dict[str, Any]]], g2: dict[str, Any]) -> str:
    lines = [
        "# T32 Schema-Aware Results — G2 A/B on honest T31 protocol",
        "",
        "primary: pooled OOF macro-F1 (mean over 5 seeds). CI = host-cluster bootstrap (B=2000, seed 42).",
        "",
        "| track.variant | macro-F1 | mean±std (5 seeds) | CI 95% | fold0 | fold1 | fold2 | attack-only | acc | bal-acc |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for track in TRACKS:
        for name, m in variants[track].items():
            lines.append(_variant_row(f"{track}.{name}", m))
    lines.append("")
    lines.append("## G2 verdict — Track B − Track A")
    lines.append(f"criterion: B−A ≥ +0.01 on every fold OR lower 95% CI bound > 0 (primary variant `{g2.get('primary_variant')}`).")
    lines.append("")
    for vname, v in g2["per_variant"].items():
        fold_str = " ".join(f"{f}:{d:+.4f}" for f, d in v["per_fold_delta"].items())
        lines.append(
            f"- {vname}: Δ={v['point']:+.4f} CI [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] "
            f"per-fold [{fold_str}]"
        )
    lines.append("")
    lines.append(f"**G2 verdict: {g2['verdict']}** (foldwise_pass={g2['foldwise_pass']}, ci_pass={g2['ci_pass']})")
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="T32 Schema-Aware A/B (Kaggle GPU kernel).")
    p.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    p.add_argument("--folds", type=str, default="0,1,2")
    p.add_argument("--ks", type=str, default="1,7")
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
    oof: dict[str, dict[int, np.ndarray]] = {
        t: {k: np.empty((n_seeds, n, N_CLASSES), dtype=np.float16) for k in ks} for t in TRACKS
    }

    # MiniLM is fold-independent (public model) -> encode once.
    minilm_emb, minilm_dim = encode_texts_frozen(
        texts_for_encoder, MINILM_REPO_ID, None, hf_token, device,
        pooling="mean", default_dim=MINILM_DIM, label="MiniLM",
    )
    if minilm_dim != MINILM_DIM:
        raise ValueError(f"expected MiniLM dim {MINILM_DIM}, got {minilm_dim}.")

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

    out_root = _resolve_writable_dir(args.out_dir / "outputs" / "t32", "soc_t32_outputs")
    meta_missing_by_fold: dict[str, list[str]] = {}

    per_fold_wall: dict[str, float] = {}
    for fold_idx in folds:
        fold_t0 = time.perf_counter()
        _log(f"=== fold {fold_idx}: encoding SecBERT ===")
        sec_emb, sec_dim = encode_texts_frozen(
            texts_for_encoder, SECBERT_REPO_ID, f"fold-{fold_idx}", hf_token, device,
            pooling="cls", default_dim=SECBERT_DIM, label=f"SecBERT fold{fold_idx}",
        )
        if sec_dim != SECBERT_DIM:
            raise ValueError(f"expected SecBERT dim {SECBERT_DIM}, got {sec_dim}.")
        text_emb = np.concatenate([sec_emb, minilm_emb], axis=1)
        del sec_emb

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

        # Metadata: fit vocab on train pool only (label-encode only train).
        ec_vocab = fit_vocab(df.loc[train_pool, "event_code"].tolist()) if "event_code" in df.columns else []
        ch_vocab = fit_vocab(df.loc[train_pool, "channel"].tolist()) if "channel" in df.columns else []
        row_feats = build_row_features(df, ec_vocab=ec_vocab, ch_vocab=ch_vocab)
        meta_missing_by_fold[str(fold_idx)] = list(row_feats.missing_columns)
        _log(
            f"fold={fold_idx}: metadata_missing={row_feats.missing_columns} "
            f"n_ec={len(ec_vocab)} n_ch={len(ch_vocab)}"
        )

        for win_k in ks:
            win = window_indices[win_k]
            y_sorted = win.y
            inner_train_w = host_tempered_sample_weights(win.host[inner_train_pos])

            hist = build_event_code_histogram(row_feats.ec_ids, win.win_rows, win.mask, n_bins=HIST_BINS)
            fixed = build_fixed_metadata(flags=row_feats.flags, delta_t=row_feats.delta_t, hist=hist)
            meta_arrays: dict[str, np.ndarray] = {
                "ec_ids": row_feats.ec_ids,
                "ch_ids": row_feats.ch_ids,
                "fixed": fixed,
            }

            for track in TRACKS:
                is_b = track == "B"
                enc_dim = TRACK_B_DIM if is_b else TRACK_A_DIM
                k_t0 = time.perf_counter()
                for seed_idx, seed in enumerate(seeds):
                    if set_seed is not None:
                        set_seed(seed)
                    agg = WindowAggregator(
                        num_labels=N_CLASSES,
                        encoder_dim=enc_dim,
                        d_model=D_MODEL,
                        n_layers=N_LAYERS,
                        n_heads=N_HEADS,
                        ff_dim=FF_DIM,
                        dropout=DROPOUT,
                        max_window=7,
                        seed=seed,
                    )
                    if is_b:
                        meta_emb = SchemaMetadataEmbedding(
                            n_event_codes=len(ec_vocab) + 1, n_channels=len(ch_vocab) + 1
                        )
                        model: nn.Module = TrackBModel(agg, meta_emb)
                    else:
                        model = agg
                    model.to(device)

                    best_ema = train_one_seed(
                        seed=seed,
                        fold_idx=fold_idx,
                        win_k=win_k,
                        track=track,
                        model=model,
                        text_emb=text_emb,
                        meta_arrays=(meta_arrays if is_b else None),
                        is_track_b=is_b,
                        win_rows=win.win_rows,
                        mask=win.mask,
                        y_sorted=y_sorted,
                        inner_train_pos=inner_train_pos,
                        inner_val_pos=inner_val_pos,
                        inner_train_w=inner_train_w,
                        device=device,
                    )

                    model.eval()
                    model.load_state_dict(best_ema)
                    proba = predict_proba(
                        model, text_emb, (meta_arrays if is_b else None), is_b,
                        win.win_rows, win.mask, np.flatnonzero(outer_test), BATCH_SIZE, device,
                    )
                    oof[track][win_k][seed_idx, outer_test_last_idx, :] = proba
                    del model
                _log(f"fold={fold_idx} K={win_k} track={track}: done in {time.perf_counter() - k_t0:.1f}s")

        per_fold_wall[str(fold_idx)] = float(time.perf_counter() - fold_t0)
        _log(f"=== fold {fold_idx} done in {per_fold_wall[str(fold_idx)]:.1f}s ===")
        del text_emb, row_feats, fixed, hist
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del minilm_emb

    # ------------------------------------------------------------------
    # Metrics (mean-over-seeds probabilities), factorization, G2 verdict
    # ------------------------------------------------------------------
    variants: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in TRACKS}
    preds: dict[str, dict[str, np.ndarray]] = {t: {} for t in TRACKS}
    p_mean: dict[str, dict[int, np.ndarray]] = {t: {} for t in TRACKS}

    for track in TRACKS:
        for win_k in ks:
            pm = oof[track][win_k].astype(np.float32).mean(axis=0)
            p_mean[track][win_k] = pm
            y_pred = np.argmax(pm, axis=-1).astype(np.int64)
            per_seed_preds = [np.argmax(oof[track][win_k][s], axis=-1).astype(np.int64) for s in range(n_seeds)]
            variants[track][f"K={win_k}"] = compute_variant_metrics(
                y_oof, y_pred, host_oof, fold_oof, per_seed_preds=per_seed_preds
            )
            preds[track][f"K={win_k}"] = y_pred

        if 1 in ks and 7 in ks:
            p_fact = factorize_benign_attack(p_mean[track][1], p_mean[track][7], benign_id=BENIGN_ID)
            y_pred = np.argmax(p_fact, axis=-1).astype(np.int64)
            per_seed_preds = [
                np.argmax(
                    factorize_benign_attack(oof[track][1][s], oof[track][7][s], benign_id=BENIGN_ID),
                    axis=-1,
                ).astype(np.int64)
                for s in range(n_seeds)
            ]
            variants[track]["K1xK7"] = compute_variant_metrics(
                y_oof, y_pred, host_oof, fold_oof, per_seed_preds=per_seed_preds
            )
            preds[track]["K1xK7"] = y_pred

    # G2 verdict: B - A, per variant.
    g2_per_variant: dict[str, dict[str, Any]] = {}
    for vname in ["K=1", "K=7", "K1xK7"]:
        if vname not in preds["A"] or vname not in preds["B"]:
            continue
        yA = preds["A"][vname]
        yB = preds["B"][vname]
        delta = paired_host_bootstrap_delta(
            y_oof, yA, yB, host_oof, fold_oof,
            metric_fn=macro_f1, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED,
        )
        per_fold_delta: dict[str, float] = {}
        for f in folds_present:
            m = fold_oof == f
            fa = float(f1_score(y_oof[m], yA[m], average="macro", zero_division=0))
            fb = float(f1_score(y_oof[m], yB[m], average="macro", zero_division=0))
            per_fold_delta[str(f)] = fb - fa
        g2_per_variant[vname] = {
            "point": float(delta["point"]),
            "ci_low": float(delta["ci_low"]),
            "ci_high": float(delta["ci_high"]),
            "a_point": float(delta["a_point"]),
            "b_point": float(delta["b_point"]),
            "per_fold_delta": per_fold_delta,
        }

    primary_variant = "K=7"
    if primary_variant in g2_per_variant:
        pv = g2_per_variant[primary_variant]
        foldwise_pass = bool(all(v >= 0.01 for v in pv["per_fold_delta"].values()))
        ci_pass = bool(pv["ci_low"] > 0)
        verdict = "PASS" if (foldwise_pass or ci_pass) else "FAIL"
    else:
        foldwise_pass = False
        ci_pass = False
        verdict = "NOT_EVALUABLE"
    g2_verdict: dict[str, Any] = {
        "criterion": "Track B - Track A >= +0.01 on every fold OR lower 95% CI bound > 0",
        "primary_variant": primary_variant,
        "foldwise_pass": foldwise_pass,
        "ci_pass": ci_pass,
        "verdict": verdict,
        "per_variant": g2_per_variant,
    }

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
        "tracks": TRACKS,
        "factorization": "K1xK7",
        "variants": variants,
        "g2_verdict": g2_verdict,
        "metadata_missing_by_fold": meta_missing_by_fold,
        "wall_time_seconds": wall,
        "gpu_hours": gpu_hours,
        "per_fold_wall_seconds": per_fold_wall,
    }
    (out_root / "t32_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    (out_root / "T32_RESULTS.md").write_text(
        render_results_markdown(variants, g2_verdict), encoding="utf-8"
    )

    oof_path = out_root / "t32_oof_probabilities.npz"
    np.savez_compressed(
        oof_path,
        idx=idx_oof,
        y_true=y_oof.astype(np.int8),
        host=host_oof,
        fold=fold_oof.astype(np.int8),
        **{f"proba_{t}_k{k}": oof[t][k] for t in TRACKS for k in ks},
    )
    _log(f"wrote OOF probabilities to {oof_path} ({oof_path.stat().st_size / 1e6:.0f} MB)")

    run_manifest = {
        "kernel_id": KERNEL_ID,
        "seeds": seeds,
        "k_grid": ks,
        "tracks": TRACKS,
        "factorization": "K1xK7",
        "epochs": N_EPOCHS,
        "ema_decay": EMA_DECAY,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "val_every": VAL_EVERY,
        "secbert_repo_id": SECBERT_REPO_ID,
        "minilm_repo_id": MINILM_REPO_ID,
        "encoder_max_length": ENCODER_MAX_LENGTH,
        "track_a_dim": TRACK_A_DIM,
        "track_b_dim": TRACK_B_DIM,
        "aggregator": {"d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": N_HEADS, "ff_dim": FF_DIM, "dropout": DROPOUT},
        "wall_time_seconds": wall,
        "gpu_hours": gpu_hours,
        "per_fold_wall_seconds": per_fold_wall,
    }
    (out_root / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    _log(f"done in {wall:.1f}s ({gpu_hours:.2f} GPU-hours)")
    _log(f"G2 verdict: {verdict}")
    for track in TRACKS:
        for name, m in variants[track].items():
            _log(f"{track}.{name}: pooled_macro_f1={m['pooled_macro_f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
'''

METRICS_INIT = (
    '"""Minimal metrics package for the self-contained T32 kernel."""\n'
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
    '"""Minimal modeling package for the self-contained T32 kernel."""\n'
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
    "from .t32 import (\n"
    "    HIST_BINS,\n"
    "    MINILM_DIM,\n"
    "    SECBERT_DIM,\n"
    "    TRACK_A_DIM,\n"
    "    TRACK_B_DIM,\n"
    "    SchemaMetadataEmbedding,\n"
    "    build_event_code_histogram,\n"
    "    build_fixed_metadata,\n"
    "    build_row_features,\n"
    "    fit_vocab,\n"
    ")\n"
    "\n"
    "__all__ = [\n"
    '    "HIST_BINS",\n'
    '    "LeftPaddedWindowIndex",\n'
    '    "MINILM_DIM",\n'
    '    "SECBERT_DIM",\n'
    '    "TRACK_A_DIM",\n'
    '    "TRACK_B_DIM",\n'
    '    "SchemaMetadataEmbedding",\n'
    '    "WindowAggregator",\n'
    '    "apply_mask_to_embeddings",\n'
    '    "build_event_code_histogram",\n'
    '    "build_fixed_metadata",\n'
    '    "build_left_padded_window_index",\n'
    '    "build_row_features",\n'
    '    "ema_init",\n'
    '    "ema_update",\n'
    '    "factorize_benign_attack",\n'
    '    "fit_vocab",\n'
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
    t32_src = _read(SRC / "modeling" / "t32.py")
    classification_src = _read(SRC / "metrics" / "classification.py")
    bootstrap_src = _read(SRC / "metrics" / "bootstrap.py")

    files = {
        "soc_agent/__init__.py": pkg_init_src,
        "soc_agent/modeling/__init__.py": MODELING_INIT,
        "soc_agent/modeling/hierarchical.py": hierarchical_src,
        "soc_agent/modeling/t31.py": t31_src,
        "soc_agent/modeling/t32.py": t32_src,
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
