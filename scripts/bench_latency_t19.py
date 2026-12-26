#!/usr/bin/env python3
"""R21 Latency Benchmark Harness for T19 K=1 Fold-0 (CPU & CUDA, batch 1 & 32).

Measures end-to-end per-request inference latency (tokenize -> frozen SecBERT encoder ->
2-layer WindowAggregator K=1 -> softmax) strictly without training or modifying weights.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import transformers
from torch import nn
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from soc_agent.metrics.latency import latency_percentiles  # noqa: E402
from soc_agent.modeling.hierarchical import WindowAggregator  # noqa: E402
from soc_agent.serialization.serializer import mask_host_tokens  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[R21-BENCH] %(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger("soc_agent.bench_latency_t19")

MODEL_NAME = "T19_K1_fold0"
DEFAULT_CHECKPOINT_DIR = Path(
    "outputs/kaggle/hierarchical-secbert-all-folds/run_output_v1/checkpoints/k1-fold-0"
)
DEFAULT_OUT_JSON = Path("outputs/latency/latency_benchmark.json")
HIERARCHICAL_SOURCE_PATH = SRC_DIR / "soc_agent" / "modeling" / "hierarchical.py"
EXPECTED_HIERARCHICAL_SHA256 = "c8f03254ad8e548b66d00809beb3ed10d11dea6be002d51b6e9e999997d62cc5"

DEFAULT_PROTOCOL: dict[int, dict[str, int]] = {
    1: {"warmup": 20, "n_iters": 200},
    32: {"warmup": 10, "n_iters": 50},
}


def compute_hierarchical_sha256(path: Path = HIERARCHICAL_SOURCE_PATH) -> str:
    """Return hex SHA256 digest of ``src/soc_agent/modeling/hierarchical.py``."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def get_protocol_for_batch_size(
    batch_size: int,
    *,
    warmup_override: int | None = None,
    n_iters_override: int | None = None,
) -> dict[str, int]:
    """Resolve ``{"warmup", "n_iters"}`` for a given ``batch_size`` per R02/R04."""
    if isinstance(batch_size, bool) or int(batch_size) < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
    bsz = int(batch_size)

    if bsz in DEFAULT_PROTOCOL:
        base = DEFAULT_PROTOCOL[bsz]
        warmup = base["warmup"] if warmup_override is None else int(warmup_override)
        n_iters = base["n_iters"] if n_iters_override is None else int(n_iters_override)
    else:
        if warmup_override is None or n_iters_override is None:
            raise ValueError(
                f"No default protocol for batch_size={bsz} (supported defaults: "
                f"{sorted(DEFAULT_PROTOCOL)}); pass --warmup and --n-iters explicitly."
            )
        warmup = int(warmup_override)
        n_iters = int(n_iters_override)

    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}.")
    if n_iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters}.")
    return {"warmup": warmup, "n_iters": n_iters}


def parse_batch_sizes(raw: str | Sequence[int]) -> list[int]:
    """Parse comma-separated batch sizes string or integer sequence into positive ints."""
    if isinstance(raw, str):
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
        if not tokens:
            raise ValueError("batch_sizes cannot be empty.")
        values = [int(tok) for tok in tokens]
    else:
        values = [int(v) for v in raw]
        if not values:
            raise ValueError("batch_sizes cannot be empty.")

    deduped: list[int] = []
    for val in values:
        if val < 1:
            raise ValueError(f"Batch size must be >= 1, got {val}.")
        if val not in deduped:
            deduped.append(val)
    return deduped


def parse_devices(
    raw: str | Sequence[str],
    *,
    cuda_available: bool | None = None,
) -> list[str]:
    """Parse device specification ('auto' or comma-separated 'cpu'/'cuda')."""
    has_cuda = bool(torch.cuda.is_available()) if cuda_available is None else bool(cuda_available)

    if isinstance(raw, str):
        stripped = raw.strip().lower()
        if not stripped:
            raise ValueError("devices cannot be empty.")
        if stripped == "auto":
            return ["cuda", "cpu"] if has_cuda else ["cpu"]
        tokens = [tok.strip().lower() for tok in stripped.split(",") if tok.strip()]
    else:
        tokens = [str(tok).strip().lower() for tok in raw if str(tok).strip()]
        if len(tokens) == 1 and tokens[0] == "auto":
            return ["cuda", "cpu"] if has_cuda else ["cpu"]

    if not tokens:
        raise ValueError("devices cannot be empty.")

    resolved: list[str] = []
    for tok in tokens:
        if tok not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported device {tok!r}; expected 'cpu', 'cuda', or 'auto'.")
        if tok == "cuda" and not has_cuda:
            raise RuntimeError(
                "Device 'cuda' was requested, but torch.cuda.is_available() is False."
            )
        if tok not in resolved:
            resolved.append(tok)
    return resolved


def compute_throughput_req_s(n_iters: int, batch_size: int, total_seconds: float) -> float:
    """Compute throughput ``(N * B) / total_seconds`` rounded to 4 decimals."""
    if n_iters <= 0 or batch_size <= 0 or total_seconds <= 0.0:
        return 0.0
    return round(float(n_iters * batch_size) / float(total_seconds), 4)


def summarize_timings(
    batch_wall_times: Sequence[float],
    *,
    batch_size: int,
    warmup: int,
    device: str,
    model_name: str = MODEL_NAME,
) -> dict[str, Any]:
    """Compute per-request and batch-level latency statistics using ``latency_percentiles``."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    batch_times = [float(t) for t in batch_wall_times]
    per_req_times = [t / float(batch_size) for t in batch_times]

    req_pct = latency_percentiles(per_req_times)
    batch_pct = latency_percentiles(batch_times)

    n_iters = int(req_pct["count"])
    total_seconds = float(sum(batch_times))
    total_requests = int(n_iters * batch_size)
    req_s = compute_throughput_req_s(n_iters, batch_size, total_seconds)

    if n_iters > 0:
        req_arr = np.asarray(per_req_times, dtype=np.float64)
        batch_arr = np.asarray(batch_times, dtype=np.float64)
        p50_ms = round(float(np.percentile(req_arr, 50)) * 1000.0, 3)
        p95_ms = round(float(np.percentile(req_arr, 95)) * 1000.0, 3)
        mean_ms = round(float(np.mean(req_arr)) * 1000.0, 3)
        b_p50_ms = round(float(np.percentile(batch_arr, 50)) * 1000.0, 3)
        b_p95_ms = round(float(np.percentile(batch_arr, 95)) * 1000.0, 3)
        b_mean_ms = round(float(np.mean(batch_arr)) * 1000.0, 3)
    else:
        p50_ms = p95_ms = mean_ms = 0.0
        b_p50_ms = b_p95_ms = b_mean_ms = 0.0

    return {
        "model": str(model_name),
        "device": str(device),
        "batch_size": int(batch_size),
        "warmup": int(warmup),
        "n_iters": n_iters,
        "n": n_iters,
        "count": n_iters,
        "total_requests": total_requests,
        "total_seconds": round(total_seconds, 6),
        "p50": float(req_pct["p50"]),
        "p95": float(req_pct["p95"]),
        "mean": float(req_pct["mean"]),
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "mean_ms": mean_ms,
        "req_s": req_s,
        "batch_stats": {
            "p50": float(batch_pct["p50"]),
            "p95": float(batch_pct["p95"]),
            "mean": float(batch_pct["mean"]),
            "count": int(batch_pct["count"]),
            "p50_ms": b_p50_ms,
            "p95_ms": b_p95_ms,
            "mean_ms": b_mean_ms,
        },
        "raw": per_req_times,
        "raw_per_request_seconds": per_req_times,
        "raw_batch_seconds": batch_times,
    }


def select_fold0_samples(
    df: pd.DataFrame,
    n_samples: int = 200,
    *,
    mask_host: bool = True,
) -> list[dict[str, Any]]:
    """Select the first ``n_samples`` valid fold-0 rows ordered by ``idx`` (R01/R02).

    Preserves explicit ``idx`` column if present, or assigns positional ``0..len(df)-1``
    before filtering so ``idx`` aligns 1-to-1 with T19 ``oof_predictions.parquet``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}.")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")

    required = ("text", "fold")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame missing required column(s): {missing}")

    work = df.copy()
    if "idx" in work.columns:
        if work["idx"].isna().any():
            work = work[work["idx"].notna()].copy()
        work["_bench_idx"] = work["idx"].astype(np.int64)
    else:
        work["_bench_idx"] = np.arange(len(work), dtype=np.int64)

    check_cols = [c for c in ("text", "fold", "label_id", "host", "ts") if c in work.columns]
    valid_mask = np.ones(len(work), dtype=bool)
    for col in check_cols:
        valid_mask &= work[col].notna().to_numpy(dtype=bool)

    work = work[valid_mask].copy()
    if len(work) == 0:
        raise ValueError(f"Requested {n_samples} valid fold-0 rows, but 0 valid rows remain.")

    non_empty_text = work["text"].astype(str).str.strip() != ""
    work = work[non_empty_text].copy()

    fold_int = work["fold"].astype(np.int64)
    fold0 = work[fold_int == 0].sort_values("_bench_idx", kind="mergesort")

    if len(fold0) < n_samples:
        raise ValueError(f"Requested {n_samples} valid fold-0 rows, but only {len(fold0)} found.")

    selected = fold0.iloc[:n_samples]
    has_host = "host" in selected.columns
    has_label = "label_id" in selected.columns

    records: list[dict[str, Any]] = []
    for row_pos in range(len(selected)):
        row = selected.iloc[row_pos]
        raw_text = str(row["text"])
        host_val = None if (not has_host or pd.isna(row["host"])) else str(row["host"])
        final_text = mask_host_tokens(raw_text, host=host_val) if mask_host else raw_text
        label_val = None if (not has_label or pd.isna(row["label_id"])) else int(row["label_id"])
        records.append(
            {
                "idx": int(row["_bench_idx"]),
                "text": final_text,
                "host": host_val,
                "label_id": label_val,
            }
        )
    return records


def load_fold0_samples(
    parquet_path: Path | str,
    n_samples: int = 200,
    *,
    mask_host: bool = True,
) -> list[dict[str, Any]]:
    """Read Parquet dataset and return the first ``n_samples`` valid fold-0 rows."""
    p = Path(parquet_path)
    if not p.is_file():
        raise FileNotFoundError(f"Input Parquet file not found: {p}")
    df = pd.read_parquet(p)
    return select_fold0_samples(df, n_samples=n_samples, mask_host=mask_host)


def build_batch_texts(texts: Sequence[str], *, step: int, batch_size: int) -> list[str]:
    """Deterministically slice ``batch_size`` texts from ``texts`` with cyclic wrap-around."""
    n_pool = len(texts)
    if n_pool == 0:
        raise ValueError("texts pool cannot be empty.")
    start = step * batch_size
    return [texts[(start + offset) % n_pool] for offset in range(batch_size)]


def _detect_cpu_model() -> str:
    """Best-effort CPU model string lookup on Linux / POSIX / macOS."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    parts = line.split(":", 1)
                    if len(parts) == 2 and parts[1].strip():
                        return parts[1].strip()
        except OSError:
            pass
    proc = platform.processor().strip()
    if proc:
        return proc
    return platform.machine() or "unknown"


def collect_environment_info(
    *,
    n_samples: int,
    max_len: int,
    devices: Sequence[str],
) -> dict[str, Any]:
    """Collect runtime hardware and library metadata for benchmark reproducibility (R02/R06)."""
    cuda_avail = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else None
    gpu_count = int(torch.cuda.device_count()) if cuda_avail else 0
    cudnn_ver = (
        int(torch.backends.cudnn.version())
        if (cuda_avail and torch.backends.cudnn.is_available())
        else None
    )
    cpu_model = _detect_cpu_model()
    primary_device_name = gpu_name if ("cuda" in devices and gpu_name) else cpu_model

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda,
        "cudnn_version": cudnn_ver,
        "device_name": primary_device_name,
        "gpu_name": gpu_name,
        "gpu_count": gpu_count,
        "cpu_model": cpu_model,
        "cpu_count_logical": os.cpu_count(),
        "cpu_threads": int(torch.get_num_threads()),
        "interop_threads": int(torch.get_num_interop_threads()),
        "sample_count": int(n_samples),
        "max_len": int(max_len),
    }


def load_aggregator_from_checkpoint(
    checkpoint_dir: Path | str,
) -> tuple[WindowAggregator, dict[str, Any], dict[str, Any]]:
    """Load ``WindowAggregator`` strictly from T19 K=1 fold-0 checkpoint directory."""
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    weights_path = ckpt_dir / "aggregator.pt"
    config_path = ckpt_dir / "config.json"
    enc_ref_path = ckpt_dir / "encoder_reference.json"

    for req_file in (weights_path, config_path, enc_ref_path):
        if not req_file.is_file():
            raise FileNotFoundError(f"Required checkpoint file missing: {req_file}")

    cfg: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    enc_ref: dict[str, Any] = json.loads(enc_ref_path.read_text(encoding="utf-8"))

    win_size = int(cfg.get("window_size", 1))
    if win_size != 1:
        raise ValueError(
            f"R21 latency benchmark requires K=1 checkpoint (window_size=1), got {win_size}."
        )

    aggregator = WindowAggregator(
        num_labels=int(cfg["num_labels"]),
        encoder_dim=int(cfg.get("encoder_dim", 768)),
        d_model=int(cfg.get("d_model", 256)),
        n_layers=int(cfg.get("n_layers", 2)),
        n_heads=int(cfg.get("n_heads", 4)),
        ff_dim=int(cfg.get("ff_dim", 512)),
        dropout=float(cfg.get("dropout", 0.15)),
        max_window=int(cfg.get("max_window", 7)),
    )
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    aggregator.load_state_dict(state_dict, strict=True)
    aggregator.requires_grad_(False)
    aggregator.eval()
    return aggregator, cfg, enc_ref


def resolve_hf_token(env_name: str = "HF_TOKEN") -> str:
    """Resolve private Hugging Face token from environment or Kaggle UserSecretsClient."""
    token = os.environ.get(env_name, "").strip()
    if token:
        return token

    os.environ.setdefault("KAGGLE_URL_BASE", "https://www.kaggle.com")
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
    except ImportError:
        UserSecretsClient = None  # type: ignore[assignment]

    if UserSecretsClient is not None:
        try:
            secret_val = UserSecretsClient().get_secret(env_name)
            if secret_val and secret_val.strip():
                token = secret_val.strip()
                os.environ[env_name] = token
                return token
        except Exception as exc:
            logger.warning("Failed retrieving %s from Kaggle UserSecretsClient: %s", env_name, exc)

    raise RuntimeError(
        f"Hugging Face token not found in environment variable {env_name!r} (or Kaggle Secrets). "
        "Private encoder Mainz24/secbert-soc-tactic@fold-0 requires authentication."
    )


def load_hf_encoder(
    enc_ref: Mapping[str, Any],
    *,
    hf_token: str | None,
) -> tuple[Any, nn.Module]:
    """Load frozen SecBERT tokenizer and encoder from Hugging Face Hub."""
    repo_id = str(enc_ref.get("repo_id") or "Mainz24/secbert-soc-tactic")
    revision = str(enc_ref.get("revision") or "fold-0")
    logger.info(
        "Loading frozen encoder %s@%s (expected sha=%s)",
        repo_id,
        revision,
        enc_ref.get("model_sha"),
    )

    tokenizer = AutoTokenizer.from_pretrained(
        repo_id,
        revision=revision,
        token=hf_token,
    )
    encoder = AutoModel.from_pretrained(
        repo_id,
        revision=revision,
        token=hf_token,
    )
    encoder.requires_grad_(False)
    encoder.eval()
    return tokenizer, encoder


def forward_k1_probabilities(
    *,
    batch_texts: list[str],
    tokenizer: Any,
    encoder: nn.Module,
    aggregator: nn.Module,
    device: torch.device,
    max_len: int,
) -> torch.Tensor:
    """Execute full single-request/batch inference path: tokenize -> encoder -> K=1 aggregator -> softmax."""
    enc_inputs = tokenizer(
        batch_texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    enc_inputs = {k: v.to(device) for k, v in enc_inputs.items()}
    outputs = encoder(**enc_inputs)
    if getattr(outputs, "last_hidden_state", None) is not None:
        cls_vec = outputs.last_hidden_state[:, 0, :]
    elif getattr(outputs, "hidden_states", None):
        cls_vec = outputs.hidden_states[-1][:, 0, :]
    else:
        raise RuntimeError("Frozen encoder output missing last_hidden_state.")
    logits = aggregator(cls_vec.unsqueeze(1))
    return torch.softmax(logits.float(), dim=-1)


def benchmark_single_config(
    *,
    texts: Sequence[str],
    sample_indices: Sequence[int],
    tokenizer: Any,
    encoder: nn.Module,
    aggregator: nn.Module,
    device: torch.device,
    batch_size: int,
    warmup: int,
    n_iters: int,
    max_len: int,
    model_name: str = MODEL_NAME,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    """Run warmup + timed benchmark loop for one ``(device, batch_size)`` configuration."""
    is_cuda = device.type == "cuda"
    encoder.eval()
    aggregator.eval()

    logger.info(
        "Starting config device=%s batch_size=%d (warmup=%d, n_iters=%d, max_len=%d)",
        device.type,
        batch_size,
        warmup,
        n_iters,
        max_len,
    )

    batch_wall_times: list[float] = []
    captured_probs: list[torch.Tensor] = []
    capture_b1_preds = batch_size == 1 and n_iters >= len(texts)

    with torch.no_grad():
        for w_step in range(warmup):
            w_texts = build_batch_texts(texts, step=w_step, batch_size=batch_size)
            _ = forward_k1_probabilities(
                batch_texts=w_texts,
                tokenizer=tokenizer,
                encoder=encoder,
                aggregator=aggregator,
                device=device,
                max_len=max_len,
            )
        if is_cuda:
            torch.cuda.synchronize(device)

        for step in range(n_iters):
            b_texts = build_batch_texts(texts, step=step, batch_size=batch_size)
            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            probs = forward_k1_probabilities(
                batch_texts=b_texts,
                tokenizer=tokenizer,
                encoder=encoder,
                aggregator=aggregator,
                device=device,
                max_len=max_len,
            )
            if is_cuda:
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            batch_wall_times.append(elapsed)

            if capture_b1_preds and step < len(texts):
                captured_probs.append(probs.detach().cpu())

    stats = summarize_timings(
        batch_wall_times,
        batch_size=batch_size,
        warmup=warmup,
        device=device.type,
        model_name=model_name,
    )
    logger.info(
        "Finished device=%s batch_size=%d: p50=%.4fs (%.2fms) p95=%.4fs (%.2fms) mean=%.4fs req/s=%.2f",
        device.type,
        batch_size,
        stats["p50"],
        stats["p50_ms"],
        stats["p95"],
        stats["p95_ms"],
        stats["mean"],
        stats["req_s"],
    )

    preds_out: list[dict[str, Any]] | None = None
    if capture_b1_preds and len(captured_probs) == len(texts):
        preds_out = []
        for idx_val, prob_tensor in zip(sample_indices, captured_probs, strict=True):
            row_prob = prob_tensor[0]
            max_prob_t, y_pred_t = torch.max(row_prob, dim=-1)
            preds_out.append(
                {
                    "idx": int(idx_val),
                    "y_pred": int(y_pred_t.item()),
                    "max_prob": float(max_prob_t.item()),
                }
            )

    return stats, preds_out


def compute_sample_predictions(
    *,
    samples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    encoder: nn.Module,
    aggregator: nn.Module,
    device: torch.device,
    max_len: int,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Compute deterministic ``[{idx, y_pred, max_prob}]`` for all ``samples`` (untimed fallback)."""
    encoder.eval()
    aggregator.eval()
    preds: list[dict[str, Any]] = []
    texts = [str(s["text"]) for s in samples]
    indices = [int(s["idx"]) for s in samples]

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            end = min(start + batch_size, len(texts))
            probs = (
                forward_k1_probabilities(
                    batch_texts=texts[start:end],
                    tokenizer=tokenizer,
                    encoder=encoder,
                    aggregator=aggregator,
                    device=device,
                    max_len=max_len,
                )
                .detach()
                .cpu()
            )
            for offset, idx_val in enumerate(indices[start:end]):
                max_prob_t, y_pred_t = torch.max(probs[offset], dim=-1)
                preds.append(
                    {
                        "idx": int(idx_val),
                        "y_pred": int(y_pred_t.item()),
                        "max_prob": float(max_prob_t.item()),
                    }
                )
    return preds


def verify_oof_sanity(
    sample_preds: Sequence[Mapping[str, Any]],
    oof_df: pd.DataFrame,
    *,
    k: int = 1,
    fold: int = 0,
    min_argmax_match: float = 0.99,
    max_prob_tol: float = 1e-4,
) -> dict[str, Any]:
    """Compare ``sample_preds`` against saved T19 OOF Parquet rows by ``idx`` (R03/R07)."""
    if not sample_preds:
        raise ValueError("sample_preds cannot be empty for OOF sanity verification.")

    sub = oof_df
    if "k" in sub.columns:
        sub = sub[sub["k"] == int(k)]
    if "fold" in sub.columns:
        sub = sub[sub["fold"] == int(fold)]

    oof_by_idx: dict[int, tuple[int, float]] = {}
    for row_idx, y_p, proba in zip(
        sub["idx"].tolist(),
        sub["y_pred"].tolist(),
        sub["proba"].tolist(),
        strict=True,
    ):
        prob_arr = np.asarray(proba, dtype=np.float64)
        oof_by_idx[int(row_idx)] = (int(y_p), float(np.max(prob_arr)))

    matches = 0
    abs_diffs: list[float] = []
    missing_indices: list[int] = []
    for item in sample_preds:
        s_idx = int(item["idx"])
        if s_idx not in oof_by_idx:
            missing_indices.append(s_idx)
            continue
        ref_pred, ref_max_prob = oof_by_idx[s_idx]
        if int(item["y_pred"]) == ref_pred:
            matches += 1
        abs_diffs.append(abs(float(item["max_prob"]) - ref_max_prob))

    if missing_indices:
        raise ValueError(
            f"{len(missing_indices)} sample idx value(s) missing from OOF (first 5: {missing_indices[:5]})."
        )

    n_compared = len(sample_preds)
    argmax_match_rate = float(matches) / float(n_compared)
    max_abs_diff = float(max(abs_diffs)) if abs_diffs else 0.0
    mean_abs_diff = float(np.mean(abs_diffs)) if abs_diffs else 0.0
    passed = bool(argmax_match_rate >= min_argmax_match and max_abs_diff <= max_prob_tol)

    return {
        "n_compared": n_compared,
        "argmax_matches": matches,
        "argmax_match_rate": round(argmax_match_rate, 6),
        "max_abs_max_prob_diff": max_abs_diff,
        "mean_abs_max_prob_diff": mean_abs_diff,
        "min_argmax_match_threshold": min_argmax_match,
        "max_prob_tolerance": max_prob_tol,
        "passed": passed,
    }


def render_latency_markdown(payload: Mapping[str, Any]) -> str:
    """Format benchmark JSON payload into human-readable Markdown report (spec R10)."""
    model_info = payload.get("model") or {}
    env = payload.get("environment") or {}
    proto = payload.get("protocol") or {}
    results: Sequence[Mapping[str, Any]] = payload.get("results") or []

    lines: list[str] = [
        "# T19 K=1 (Fold-0) Inference Latency Benchmark (R21)",
        "",
        "## Model & Protocol",
        "",
        f"- **Model:** `{model_info.get('name', MODEL_NAME)}` "
        f"(`{model_info.get('encoder_repo_id', 'Mainz24/secbert-soc-tactic')}"
        f"@{model_info.get('encoder_revision', 'fold-0')}` + `WindowAggregator` K=1)",
        f"- **Encoder SHA:** `{model_info.get('encoder_sha', 'unknown')}`",
        f"- **Parameters:** aggregator `{model_info.get('aggregator_params', 0):,}`, "
        f"encoder `{model_info.get('encoder_params', 0):,}`, "
        f"total `{model_info.get('total_params', 0):,}`",
        f"- **Input Slice:** first `{proto.get('n_samples', 200)}` valid fold-0 rows of "
        f"`tactics_v1.parquet` (`max_len={proto.get('max_len', 128)}`)",
        "- **Timed Path:** `tokenize -> frozen SecBERT encoder -> WindowAggregator (K=1) -> softmax` "
        "(`eval()`, `torch.no_grad()`, `torch.cuda.synchronize()` around each CUDA batch)",
        "",
        "## Latency & Throughput Summary",
        "",
        "| Model | Device | Batch | Warmup | N (Batches) | Total Reqs | Per-Req p50 (s) | Per-Req p95 (s) | Per-Req Mean (s) | Per-Req p50 (ms) | Per-Req p95 (ms) | Req/s | Batch Window p50 (s) | Batch Window p95 (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for res in results:
        b_stats = res.get("batch_stats") or {}
        lines.append(
            f"| `{res['model']}` | `{res['device']}` | {res['batch_size']} | "
            f"{res['warmup']} | {res['n']} | {res['total_requests']} | "
            f"{res['p50']:.4f} | {res['p95']:.4f} | {res['mean']:.4f} | "
            f"{res.get('p50_ms', res['p50'] * 1000.0):.3f} | "
            f"{res.get('p95_ms', res['p95'] * 1000.0):.3f} | "
            f"{res['req_s']:.2f} | "
            f"{b_stats.get('p50', 0.0):.4f} | {b_stats.get('p95', 0.0):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Runtime Environment",
            "",
            f"- **Timestamp (UTC):** `{env.get('timestamp', '')}`",
            f"- **Python:** `{env.get('python_version', '')}` (`{env.get('platform', '')}`)",
            f"- **PyTorch / CUDA:** `torch={env.get('torch_version', '')}`, "
            f"`cuda={env.get('cuda_version', None)}`, `cudnn={env.get('cudnn_version', None)}`",
            f"- **Transformers:** `{env.get('transformers_version', '')}`",
            f"- **GPU:** `{env.get('gpu_name', None)}` (count: `{env.get('gpu_count', 0)}`)",
            f"- **CPU:** `{env.get('cpu_model', 'unknown')}` "
            f"(logical cores: `{env.get('cpu_count_logical', None)}`, "
            f"`torch_num_threads={env.get('cpu_threads', None)}`)",
        ]
    )

    sanity = payload.get("sanity_check")
    if isinstance(sanity, Mapping):
        lines.extend(
            [
                "",
                "## OOF Reconstruction Sanity Check (R07)",
                "",
                f"- **Source Config:** `{payload.get('sample_preds_source', '')}`",
                f"- **Compared Samples:** `{sanity.get('n_compared', 0)}`",
                f"- **Argmax Match Rate:** `{sanity.get('argmax_match_rate', 0.0) * 100.0:.2f}%` "
                f"(`{sanity.get('argmax_matches', 0)}/{sanity.get('n_compared', 0)}`)",
                f"- **Max `|Δmax_prob|`:** `{sanity.get('max_abs_max_prob_diff', 0.0):.6e}`",
                f"- **Status:** `{'PASS' if sanity.get('passed') else 'FAIL'}`",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def run_latency_benchmark(
    *,
    checkpoint_dir: Path | str,
    samples: Sequence[Mapping[str, Any]],
    devices: Sequence[str],
    batch_sizes: Sequence[int],
    max_len: int = 128,
    warmup_override: int | None = None,
    n_iters_override: int | None = None,
    hf_token_env: str = "HF_TOKEN",
    mask_host: bool = True,
    cuda_fp16: bool = True,
    tokenizer: Any | None = None,
    encoder: nn.Module | None = None,
    aggregator: WindowAggregator | None = None,
    agg_cfg: Mapping[str, Any] | None = None,
    enc_ref: Mapping[str, Any] | None = None,
    oof_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Execute the R21 latency benchmark across all requested ``(device, batch_size)`` pairs."""
    if not samples:
        raise ValueError("samples list cannot be empty.")

    resolved_devices = parse_devices(devices)
    resolved_batches = parse_batch_sizes(batch_sizes)

    if aggregator is None or agg_cfg is None or enc_ref is None:
        loaded_agg, loaded_cfg, loaded_ref = load_aggregator_from_checkpoint(checkpoint_dir)
        aggregator = loaded_agg if aggregator is None else aggregator
        agg_cfg = loaded_cfg if agg_cfg is None else agg_cfg
        enc_ref = loaded_ref if enc_ref is None else enc_ref

    if tokenizer is None or encoder is None:
        hf_token = resolve_hf_token(hf_token_env)
        loaded_tok, loaded_enc = load_hf_encoder(enc_ref, hf_token=hf_token)
        tokenizer = loaded_tok if tokenizer is None else tokenizer
        encoder = loaded_enc if encoder is None else encoder

    encoder.requires_grad_(False)
    encoder.eval()
    aggregator.requires_grad_(False)
    aggregator.eval()

    encoder_params = sum(p.numel() for p in encoder.parameters())
    aggregator_params = int(aggregator.num_parameters)

    texts = [str(s["text"]) for s in samples]
    sample_indices = [int(s["idx"]) for s in samples]

    protocol_by_batch = {
        b: get_protocol_for_batch_size(
            b,
            warmup_override=warmup_override,
            n_iters_override=n_iters_override,
        )
        for b in resolved_batches
    }

    results_list: list[dict[str, Any]] = []
    sample_preds_by_device: dict[str, list[dict[str, Any]]] = {}

    for dev_name in resolved_devices:
        dev = torch.device(dev_name)
        if dev.type == "cuda":
            dev_encoder = copy.deepcopy(encoder)
            if cuda_fp16:
                dev_encoder = dev_encoder.half()
            dev_encoder = dev_encoder.to(dev)
        else:
            dev_encoder = encoder.to(dev)
        dev_encoder.eval()

        dev_aggregator = copy.deepcopy(aggregator).to(dev)
        dev_aggregator.eval()

        for bsz in resolved_batches:
            proto = protocol_by_batch[bsz]
            stats, maybe_preds = benchmark_single_config(
                texts=texts,
                sample_indices=sample_indices,
                tokenizer=tokenizer,
                encoder=dev_encoder,
                aggregator=dev_aggregator,
                device=dev,
                batch_size=bsz,
                warmup=proto["warmup"],
                n_iters=proto["n_iters"],
                max_len=max_len,
                model_name=MODEL_NAME,
            )
            stats["encoder_dtype"] = "float16" if (dev.type == "cuda" and cuda_fp16) else "float32"
            results_list.append(stats)
            if maybe_preds is not None and dev_name not in sample_preds_by_device:
                sample_preds_by_device[dev_name] = maybe_preds

        if dev_name not in sample_preds_by_device:
            sample_preds_by_device[dev_name] = compute_sample_predictions(
                samples=samples,
                tokenizer=tokenizer,
                encoder=dev_encoder,
                aggregator=dev_aggregator,
                device=dev,
                max_len=max_len,
                batch_size=min(32, max(1, len(samples))),
            )

        del dev_aggregator
        if dev.type == "cuda":
            del dev_encoder
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Prefer cuda/batch=1 predictions when CUDA ran (exact fp16 match to T19 OOF), else first device.
    primary_pred_dev = "cuda" if "cuda" in sample_preds_by_device else resolved_devices[0]
    sample_preds = sample_preds_by_device[primary_pred_dev]
    sample_preds_source = (
        f"{primary_pred_dev}/batch=1"
        if (1 in resolved_batches and protocol_by_batch[1]["n_iters"] >= len(samples))
        else f"{primary_pred_dev}/untimed"
    )

    hier_sha = (
        compute_hierarchical_sha256()
        if HIERARCHICAL_SOURCE_PATH.is_file()
        else EXPECTED_HIERARCHICAL_SHA256
    )

    payload: dict[str, Any] = {
        "schema_version": "r21.v1",
        "model": {
            "name": MODEL_NAME,
            "architecture": str(agg_cfg.get("architecture", "WindowAggregator")),
            "window_size": int(agg_cfg.get("window_size", 1)),
            "fold": 0,
            "encoder_repo_id": str(enc_ref.get("repo_id", "Mainz24/secbert-soc-tactic")),
            "encoder_revision": str(enc_ref.get("revision", "fold-0")),
            "encoder_sha": enc_ref.get("model_sha"),
            "aggregator_params": aggregator_params,
            "encoder_params": int(encoder_params),
            "total_params": int(encoder_params + aggregator_params),
            "checkpoint_dir": str(checkpoint_dir),
            "hierarchical_sha256": hier_sha,
        },
        "protocol": {
            "n_samples": len(samples),
            "max_len": int(max_len),
            "mask_host_tokens": bool(mask_host),
            "cuda_fp16_encoder": bool(cuda_fp16),
            "devices": resolved_devices,
            "batch_sizes": resolved_batches,
            "per_batch_size": {str(k): v for k, v in protocol_by_batch.items()},
        },
        "environment": collect_environment_info(
            n_samples=len(samples),
            max_len=max_len,
            devices=resolved_devices,
        ),
        "results": results_list,
        "configs": {f"{r['device']}_b{r['batch_size']}": r for r in results_list},
        "sample_preds_source": sample_preds_source,
        "sample_preds": sample_preds,
        "sample_preds_by_device": sample_preds_by_device,
    }

    if oof_df is not None:
        payload["sanity_check"] = verify_oof_sanity(sample_preds, oof_df, k=1, fold=0)

    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``scripts/bench_latency_t19.py`` (R01 / spec R08)."""
    parser = argparse.ArgumentParser(
        description=(
            "Measure end-to-end per-request inference latency for T19 K=1 fold-0 "
            "(frozen SecBERT + 2-layer WindowAggregator) on CPU and CUDA at batch 1 and 32."
        )
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help=f"Path to T19 k1-fold-0 checkpoint directory (default: {DEFAULT_CHECKPOINT_DIR})",
    )
    parser.add_argument(
        "--input-parquet",
        "--tactics-parquet",
        dest="input_parquet",
        type=Path,
        required=True,
        help="Path to tactics_v1.parquet dataset",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=200,
        help="Number of valid fold-0 samples to select in idx order (default: 200)",
    )
    parser.add_argument(
        "--devices",
        "--device",
        dest="devices",
        type=str,
        default="auto",
        help="Comma-separated devices ('cpu,cuda', 'cuda,cpu', 'cpu') or 'auto' (default: auto)",
    )
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default="1,32",
        help="Comma-separated batch sizes to benchmark (default: '1,32')",
    )
    parser.add_argument(
        "--out-json",
        "--out",
        dest="out_json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help=f"Output JSON path (default: {DEFAULT_OUT_JSON})",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional output Markdown summary table path",
    )
    parser.add_argument(
        "--hf-token-env",
        type=str,
        default="HF_TOKEN",
        help="Environment variable / Kaggle secret name for Hugging Face token (default: HF_TOKEN)",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=128,
        help="Tokenizer max_length matching T19 encoder configuration (default: 128)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Optional override for warmup iterations (default: 20 for b=1, 10 for b=32)",
    )
    parser.add_argument(
        "--n-iters",
        "--n",
        dest="n_iters",
        type=int,
        default=None,
        help="Optional override for timed iterations N (default: 200 for b=1, 50 for b=32)",
    )
    parser.add_argument(
        "--oof-parquet",
        type=Path,
        default=None,
        help="Optional path to T19 oof_predictions.parquet for inline R07 sanity check",
    )
    parser.add_argument(
        "--no-mask-host-tokens",
        action="store_true",
        default=False,
        help="Disable idempotent host-token masking (enabled by default to match T19)",
    )
    parser.add_argument(
        "--no-cuda-fp16",
        action="store_true",
        default=False,
        help="Run CUDA encoder in fp32 instead of T19 default fp16",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)

    samples = load_fold0_samples(
        args.input_parquet,
        n_samples=args.n_samples,
        mask_host=not args.no_mask_host_tokens,
    )
    oof_df = pd.read_parquet(args.oof_parquet) if args.oof_parquet is not None else None

    payload = run_latency_benchmark(
        checkpoint_dir=args.checkpoint_dir,
        samples=samples,
        devices=args.devices,
        batch_sizes=args.batch_sizes,
        max_len=args.max_len,
        warmup_override=args.warmup,
        n_iters_override=args.n_iters,
        hf_token_env=args.hf_token_env,
        mask_host=not args.no_mask_host_tokens,
        cuda_fp16=not args.no_cuda_fp16,
        oof_df=oof_df,
    )

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote benchmark JSON: %s", out_json)

    if args.out_md is not None:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_latency_markdown(payload), encoding="utf-8")
        logger.info("Wrote benchmark Markdown: %s", out_md)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
