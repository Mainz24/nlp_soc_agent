"""SecureBERT 2.0 (ModernBERT) LoRA fine-tuning utilities, losses, and OOF metrics (T24).

Implements:
- R02: Dynamic ModernBERT LoRA target discovery (attention + MLP projections, e.g.
  ``attn.Wqkv``, ``attn.Wo``, ``mlp.Wi``, ``mlp.Wo``) and 8-way classification head
  discovery (``modules_to_save=["classifier"]``), plus ``peft.LoraConfig`` assembly
  with a pure-Python fallback spec when ``peft`` is absent locally.
- R04: Balanced Softmax loss (Ren et al., NeurIPS 2020) using training-fold class priors
  ``CE(logits + log(prior), y)`` and post-hoc logit-adjustment ``tau``-sweep
  ``logits - tau * log(prior)`` over ``tau in {0, 0.25, 0.5, 0.75, 1.0}``.
- R05: Deterministic host-grouped inner train/validation split (zero host leakage),
  seeded AdamW + linear warmup recipe, early stopping on inner-validation macro-F1.
- R06: Fold-aligned OOF predictions verification (``idx -> fold``), metrics JSON
  assembly, and T19-convention ``ML_RUN_REPORT.md`` renderer.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

SECUREBERT2_MODEL_ID: str = "cisco-ai/SecureBERT2.0-base"
DEFAULT_T24_KERNEL_ID: str = "mainz24/soc-agent-hierarchical-secbert-all-folds"

CANONICAL_8CLASS_LABEL2ID: dict[str, int] = {
    "execution": 0,
    "persistence": 1,
    "privilege-escalation": 2,
    "defense-evasion": 3,
    "credential-access": 4,
    "discovery": 5,
    "lateral-movement": 6,
    "benign": 7,
}
CANONICAL_8CLASS_ID2LABEL: dict[int, str] = {
    idx: lbl for lbl, idx in CANONICAL_8CLASS_LABEL2ID.items()
}
BENIGN_CLASS_ID: int = 7
ATTACK_CLASS_IDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
DEFAULT_TAU_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

REFERENCE_METRICS: dict[str, float] = {
    "T19_K1_pooled_macro_f1": 0.23461,
    "T19_K1_pooled_accuracy": 0.46608,
    "T19_K1_attack_only_7class_macro_f1": 0.15932,
    "T19_K1_fold0_macro_f1": 0.13688,
    "T18_v6_pooled_macro_f1": 0.21480,
    "T23_concat_head_pooled_macro_f1": 0.21700,
    "T23_concat_head_fold0_macro_f1": 0.13613,
    "T23_control8_pooled_macro_f1": 0.21519,
    "T23_control8_fold0_macro_f1": 0.13560,
}

DEFAULT_SECUREBERT2_LORA_HYPERPARAMETERS: dict[str, Any] = {
    "model_id": SECUREBERT2_MODEL_ID,
    "num_labels": 8,
    "problem_type": "single_label_classification",
    "max_length": 128,
    "padding": "max_length",
    "truncation": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_bias": "none",
    "lora_task_type": "SEQ_CLS",
    "seed": 42,
    "lr": 1e-4,
    "weight_decay": 0.01,
    "warmup_ratio": 0.10,
    "max_epochs": 3,
    "patience": 1,
    "inner_val_splits": 6,
    "per_gpu_train_batch_size": 32,
    "effective_train_batch_size": 64,
    "per_gpu_eval_batch_size": 128,
    "max_grad_norm": 1.0,
    "fp16": True,
    "max_wall_hours": 1.5,
    "tau_grid": list(DEFAULT_TAU_GRID),
}

_ATTN_PARENT_NAMES: frozenset[str] = frozenset(
    {"attn", "attention", "self", "self_attn", "self_attention"}
)
_MLP_PARENT_NAMES: frozenset[str] = frozenset({"mlp", "ffn", "feed_forward", "intermediate"})
_HEAD_ROOT_EXCLUSIONS: frozenset[str] = frozenset(
    {"classifier", "score", "classification_head", "head", "decoder", "lm_head"}
)
_FALLBACK_ATTN_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "Wqkv",
        "wqkv",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "qkv_proj",
        "out_proj",
        "query",
        "key",
        "value",
    }
)
_FALLBACK_MLP_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "Wi",
        "wi",
        "Wo",
        "wo",
        "gate_proj",
        "up_proj",
        "down_proj",
        "fc1",
        "fc2",
        "c_fc",
        "c_proj",
        "dense",
    }
)
_CANONICAL_CLASSIFIER_NAMES: tuple[str, ...] = (
    "classifier",
    "score",
    "classification_head",
)


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, PyTorch CPU/CUDA, and Transformers RNGs deterministically."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    try:
        from transformers import set_seed

        set_seed(s)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Balanced Softmax Loss & Class Priors (R04, R09)
# ---------------------------------------------------------------------------


def compute_class_priors(
    labels: Sequence[int] | np.ndarray,
    num_classes: int = 8,
) -> np.ndarray:
    """Compute empirical class prior vector ``pi_c = count(y == c) / N`` on training folds."""
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("labels must be a non-empty 1-D integer array.")
    n_cls = int(num_classes)
    if n_cls < 2:
        raise ValueError(f"num_classes must be >= 2, got {n_cls}.")
    if bool(np.any(y < 0)) or bool(np.any(y >= n_cls)):
        raise ValueError(f"labels must lie in [0, {n_cls - 1}].")
    counts = np.bincount(y, minlength=n_cls).astype(np.float64)
    total = float(np.sum(counts))
    if total <= 0.0:
        raise ValueError("Total label count must be positive.")
    return counts / total


def balanced_softmax_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_priors: torch.Tensor | np.ndarray | Sequence[float],
    *,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute Balanced Softmax cross-entropy loss (Ren et al., NeurIPS 2020).

    Formula (R04):
        ``loss = CE(logits + log(class_prior), y)``
        ``     = -log( exp(z_y + log(pi_y)) / sum_c exp(z_c + log(pi_c)) )``

    Accepts either normalized class priors or raw class counts (normalized internally).
    Upcasts FP16/BF16 logits to FP32 for numerical stability under AMP while preserving
    FP64 precision when FP64 tensors are supplied in unit tests.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D (B, C), got shape {tuple(logits.shape)}.")
    batch_size, num_classes = logits.shape
    if batch_size == 0:
        return logits.sum() * 0.0

    priors_t = torch.as_tensor(class_priors, dtype=torch.float64, device=logits.device)
    if priors_t.ndim != 1 or priors_t.shape[0] != num_classes:
        raise ValueError(
            f"class_priors must be 1-D of length {num_classes}, got shape {tuple(priors_t.shape)}."
        )
    if bool((priors_t < 0).any()):
        raise ValueError("class_priors must be non-negative.")
    total_mass = float(priors_t.sum().item())
    if total_mass <= 0.0 or not math.isfinite(total_mass):
        raise ValueError("class_priors must have a finite positive sum.")

    norm_priors = priors_t / total_mass
    work_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    work_logits = logits.to(dtype=work_dtype)
    log_priors = torch.log(torch.clamp(norm_priors, min=float(eps))).to(dtype=work_dtype)
    adjusted_logits = work_logits + log_priors.unsqueeze(0)
    log_probs = F.log_softmax(adjusted_logits, dim=-1)

    if targets.ndim == 1:
        if targets.shape[0] != batch_size:
            raise ValueError(f"1-D targets length {targets.shape[0]} != batch_size {batch_size}.")
        per_sample = F.nll_loss(
            log_probs,
            targets.to(device=logits.device, dtype=torch.long),
            reduction="none",
        )
    elif targets.ndim == 2:
        if targets.shape != (batch_size, num_classes):
            raise ValueError(
                f"2-D soft targets shape {tuple(targets.shape)} != {(batch_size, num_classes)}."
            )
        soft_targets = targets.to(device=logits.device, dtype=work_dtype)
        per_sample = -torch.sum(soft_targets * log_probs, dim=-1)
    else:
        raise ValueError(
            f"targets must be 1-D class IDs or 2-D soft probabilities, got ndim={targets.ndim}."
        )

    if reduction == "mean":
        return per_sample.mean()
    if reduction == "sum":
        return per_sample.sum()
    if reduction == "none":
        return per_sample
    raise ValueError(f"Unsupported reduction '{reduction}'; expected 'mean', 'sum', or 'none'.")


class BalancedSoftmaxLoss(nn.Module):
    """Stateful ``nn.Module`` wrapper for Balanced Softmax loss (Ren et al., 2020)."""

    priors: torch.Tensor
    log_priors: torch.Tensor

    def __init__(
        self,
        class_priors: torch.Tensor | np.ndarray | Sequence[float],
        *,
        eps: float = 1e-12,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        raw = torch.as_tensor(class_priors, dtype=torch.float64)
        if raw.ndim != 1 or raw.numel() == 0:
            raise ValueError("class_priors must be a non-empty 1-D sequence.")
        if bool((raw < 0).any()):
            raise ValueError("class_priors must be non-negative.")
        total = float(raw.sum().item())
        if total <= 0.0 or not math.isfinite(total):
            raise ValueError("class_priors must have a finite positive sum.")
        norm_p = (raw / total).to(dtype=torch.float32)
        log_p = torch.log(torch.clamp(raw / total, min=float(eps))).to(dtype=torch.float32)
        self.register_buffer("priors", norm_p)
        self.register_buffer("log_priors", log_p)
        self.eps = float(eps)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Balanced Softmax loss on ``logits`` against ``targets``."""
        return balanced_softmax_loss(
            logits,
            targets,
            self.priors,
            eps=self.eps,
            reduction=self.reduction,
        )


# ---------------------------------------------------------------------------
# LoRA Target Module Discovery & Config Assembly (R02, R09)
# ---------------------------------------------------------------------------


@dataclass
class LoraConfigSpec:
    """Pure-Python ``LoraConfig`` representation used when ``peft`` is not installed locally."""

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=list)
    modules_to_save: list[str] = field(default_factory=list)
    bias: str = "none"
    task_type: str = "SEQ_CLS"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of LoRA configuration fields."""
        return {
            "r": int(self.r),
            "lora_alpha": int(self.lora_alpha),
            "lora_dropout": float(self.lora_dropout),
            "target_modules": list(self.target_modules),
            "modules_to_save": list(self.modules_to_save),
            "bias": str(self.bias),
            "task_type": str(self.task_type),
        }


def _is_excluded_head_module(module_name: str) -> bool:
    parts = [p for p in module_name.split(".") if p]
    if not parts:
        return True
    if parts[0] in _HEAD_ROOT_EXCLUSIONS:
        return True
    if len(parts) >= 2 and parts[-2] in _HEAD_ROOT_EXCLUSIONS:
        return True
    if parts[-1] in _HEAD_ROOT_EXCLUSIONS:
        return True
    return False


def discover_lora_target_modules(model: nn.Module) -> list[str]:
    """Discover attention and MLP ``nn.Linear`` projection module names on ``model`` (R02).

    On ``ModernBertForSequenceClassification`` (``cisco-ai/SecureBERT2.0-base``), this
    discovers ``["attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo"]`` directly from the live
    module hierarchy while excluding ``head.dense`` and ``classifier``.
    """
    structured_attn: list[str] = []
    structured_mlp: list[str] = []
    structured_ordered: list[str] = []
    seen_structured: set[str] = set()

    fallback_ordered: list[str] = []
    seen_fallback: set[str] = set()

    for mod_name, mod in model.named_modules():
        if not mod_name or not isinstance(mod, nn.Linear):
            continue
        if _is_excluded_head_module(mod_name):
            continue

        parts = mod_name.split(".")
        leaf = parts[-1]
        parent = parts[-2] if len(parts) >= 2 else ""
        parent_low = parent.lower()

        if parent_low in _ATTN_PARENT_NAMES or parent_low in _MLP_PARENT_NAMES:
            qualified = f"{parent}.{leaf}"
            if qualified not in seen_structured:
                seen_structured.add(qualified)
                structured_ordered.append(qualified)
            if parent_low in _ATTN_PARENT_NAMES and qualified not in structured_attn:
                structured_attn.append(qualified)
            if parent_low in _MLP_PARENT_NAMES and qualified not in structured_mlp:
                structured_mlp.append(qualified)

        if leaf in _FALLBACK_ATTN_LEAF_NAMES or leaf in _FALLBACK_MLP_LEAF_NAMES:
            cand = f"{parent}.{leaf}" if (parent and leaf == "dense") else leaf
            if cand not in seen_fallback:
                seen_fallback.add(cand)
                fallback_ordered.append(cand)

    if structured_attn and structured_mlp:
        return structured_ordered
    if structured_ordered:
        # Combine structured hits with any additional fallback projections not yet covered
        combined = list(structured_ordered)
        covered_leaves = {item.split(".")[-1] for item in combined}
        for fb in fallback_ordered:
            if fb.split(".")[-1] not in covered_leaves and fb not in combined:
                combined.append(fb)
        return combined
    if fallback_ordered:
        return fallback_ordered

    raise ValueError(
        "Unable to discover attention/MLP Linear projection target modules for LoRA on model "
        f"{type(model).__name__}."
    )


discover_modernbert_lora_targets = discover_lora_target_modules


def discover_classifier_modules_to_save(
    model: nn.Module,
    *,
    num_labels: Optional[int] = 8,
) -> list[str]:
    """Discover the classification head module name(s) for ``modules_to_save`` (R02).

    Returns ``["classifier"]`` for ``ModernBertForSequenceClassification`` (or the
    equivalent top-level / nested head attribute such as ``"score"`` or
    ``"classification_head"``).
    """
    direct_children = dict(model.named_children())
    for cand in _CANONICAL_CLASSIFIER_NAMES:
        if cand in direct_children:
            return [cand]

    all_modules = dict(model.named_modules())
    for cand in _CANONICAL_CLASSIFIER_NAMES:
        for mod_name in all_modules:
            if mod_name == cand or mod_name.split(".")[-1] == cand:
                return [cand]

    if num_labels is not None:
        target_out = int(num_labels)
        for mod_name, mod in reversed(list(model.named_modules())):
            if not mod_name or not isinstance(mod, nn.Linear):
                continue
            if int(mod.out_features) == target_out:
                leaf = mod_name.split(".")[-1]
                return [leaf]

    raise ValueError(
        f"Unable to discover sequence classification head for modules_to_save on {type(model).__name__}."
    )


def assemble_lora_config(
    model: Optional[nn.Module] = None,
    *,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    bias: str = "none",
    task_type: str = "SEQ_CLS",
    num_labels: Optional[int] = 8,
    target_modules: Optional[Sequence[str]] = None,
    modules_to_save: Optional[Sequence[str]] = None,
    require_peft: bool = False,
) -> Any:
    """Assemble ``peft.LoraConfig`` (or ``LoraConfigSpec`` when ``peft`` is absent locally).

    Defaults strictly follow R02: ``r=16``, ``lora_alpha=32``, ``lora_dropout=0.05``,
    dynamically discovered ModernBERT attention + MLP projections, and
    ``modules_to_save=["classifier"]`` (or discovered equivalent).
    """
    if int(r) <= 0:
        raise ValueError(f"LoRA rank r must be positive, got {r}.")
    if int(lora_alpha) <= 0:
        raise ValueError(f"lora_alpha must be positive, got {lora_alpha}.")
    if not (0.0 <= float(lora_dropout) < 1.0):
        raise ValueError(f"lora_dropout must be in [0.0, 1.0), got {lora_dropout}.")

    if target_modules is not None:
        resolved_targets = [str(m).strip() for m in target_modules if str(m).strip()]
    elif model is not None:
        resolved_targets = discover_lora_target_modules(model)
    else:
        raise ValueError("Either model or explicit target_modules must be provided.")

    if not resolved_targets:
        raise ValueError("target_modules for LoRA cannot be empty.")

    if modules_to_save is not None:
        resolved_save = [str(m).strip() for m in modules_to_save if str(m).strip()]
    elif model is not None:
        resolved_save = discover_classifier_modules_to_save(model, num_labels=num_labels)
    else:
        resolved_save = ["classifier"]

    if not resolved_save:
        raise ValueError("modules_to_save for sequence classification cannot be empty.")

    overlap = set(resolved_targets) & set(resolved_save)
    if overlap:
        raise ValueError(
            f"LoRA target_modules and modules_to_save must be disjoint; overlap={sorted(overlap)}."
        )

    try:
        from peft import LoraConfig, TaskType

        peft_task = getattr(TaskType, str(task_type), str(task_type))
        return LoraConfig(
            r=int(r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=list(resolved_targets),
            modules_to_save=list(resolved_save),
            bias=str(bias),
            task_type=peft_task,
        )
    except ImportError:
        if require_peft:
            raise
        return LoraConfigSpec(
            r=int(r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=list(resolved_targets),
            modules_to_save=list(resolved_save),
            bias=str(bias),
            task_type=str(task_type),
        )


build_lora_config = assemble_lora_config


def lora_config_to_dict(lora_cfg: Any) -> dict[str, Any]:
    """Serialize either ``peft.LoraConfig`` or ``LoraConfigSpec`` to a clean JSON dict."""
    raw_targets = getattr(lora_cfg, "target_modules", []) or []
    raw_save = getattr(lora_cfg, "modules_to_save", []) or []
    task_val = getattr(lora_cfg, "task_type", "SEQ_CLS")
    task_str = str(getattr(task_val, "value", task_val))
    return {
        "r": int(getattr(lora_cfg, "r", 16)),
        "lora_alpha": int(getattr(lora_cfg, "lora_alpha", 32)),
        "lora_dropout": float(getattr(lora_cfg, "lora_dropout", 0.05)),
        "target_modules": sorted(str(t) for t in raw_targets),
        "modules_to_save": [str(m) for m in raw_save],
        "bias": str(getattr(lora_cfg, "bias", "none")),
        "task_type": task_str,
    }


def apply_lora_to_model(
    model: nn.Module,
    lora_cfg: Any,
) -> tuple[nn.Module, dict[str, Any]]:
    """Wrap ``model`` with ``peft.get_peft_model`` and return ``(peft_model, param_stats)``."""
    from peft import LoraConfig, TaskType, get_peft_model

    if isinstance(lora_cfg, LoraConfigSpec):
        peft_task = getattr(TaskType, lora_cfg.task_type, lora_cfg.task_type)
        peft_cfg = LoraConfig(
            r=int(lora_cfg.r),
            lora_alpha=int(lora_cfg.lora_alpha),
            lora_dropout=float(lora_cfg.lora_dropout),
            target_modules=list(lora_cfg.target_modules),
            modules_to_save=list(lora_cfg.modules_to_save),
            bias=str(lora_cfg.bias),
            task_type=peft_task,
        )
    else:
        peft_cfg = lora_cfg

    peft_model = get_peft_model(model, peft_cfg)
    total_params = sum(int(p.numel()) for p in peft_model.parameters())
    trainable_params = sum(int(p.numel()) for p in peft_model.parameters() if p.requires_grad)
    if trainable_params <= 0:
        raise RuntimeError("LoRA wrapping resulted in 0 trainable parameters.")

    stats = {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(100.0 * float(trainable_params) / float(max(total_params, 1)), 4),
    }
    return peft_model, stats


# ---------------------------------------------------------------------------
# Fold Validation, Host-Grouped Inner Split & Fold Alignment (R03, R05, R06, R09)
# ---------------------------------------------------------------------------


def validate_host_fold_split(
    df: pd.DataFrame,
    *,
    n_splits: int = 3,
    fold_col: str = "fold",
    host_col: str = "host",
) -> dict[str, Any]:
    """Validate integer folds ``0..n_splits-1``, non-empty folds, and 0 hosts crossing folds."""
    for req_col in (fold_col, host_col):
        if req_col not in df.columns:
            raise ValueError(f"DataFrame missing required column '{req_col}'.")
        if bool(df[req_col].isna().any()):
            raise ValueError(f"Column '{req_col}' contains null/NaN values.")

    folds = df[fold_col].to_numpy(dtype=np.int64)
    expected = set(range(int(n_splits)))
    observed = set(int(v) for v in np.unique(folds))
    unexpected = sorted(observed - expected)
    if unexpected:
        raise ValueError(f"Unexpected fold indices {unexpected}; expected {sorted(expected)}.")
    empty = sorted(expected - observed)
    if empty:
        raise ValueError(f"Empty fold(s) {empty}; all {n_splits} folds must be non-empty.")

    hosts = df[host_col].astype(str)
    host_fold_counts = (
        df.assign(_host_str=hosts, _fold_int=folds).groupby("_host_str")["_fold_int"].nunique()
    )
    leaking_hosts = sorted(host_fold_counts[host_fold_counts > 1].index.tolist())
    if leaking_hosts:
        raise ValueError(
            f"Host leakage detected across folds ({len(leaking_hosts)} hosts): {leaking_hosts[:5]}"
        )

    hosts_per_fold: dict[str, int] = {}
    rows_per_fold: dict[str, int] = {}
    for f_val in sorted(expected):
        mask = folds == f_val
        rows_per_fold[str(f_val)] = int(np.sum(mask))
        hosts_per_fold[str(f_val)] = int(hosts[mask].nunique())

    return {
        "n_rows": int(len(df)),
        "n_folds": int(n_splits),
        "n_hosts": int(hosts.nunique()),
        "hosts_per_fold": hosts_per_fold,
        "rows_per_fold": rows_per_fold,
        "leaking_hosts_count": 0,
    }


def split_inner_train_val_by_host(
    hosts: Sequence[str] | np.ndarray | pd.Series,
    labels: Sequence[int] | np.ndarray | pd.Series,
    *,
    seed: int = 42,
    n_inner_splits: int = 6,
    benign_id: int = BENIGN_CLASS_ID,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic StratifiedGroupKFold inner train/val split by host within training folds."""
    host_arr = np.asarray([str(h) for h in hosts], dtype=object)
    y_arr = np.asarray(labels, dtype=np.int64)
    if host_arr.ndim != 1 or y_arr.ndim != 1 or len(host_arr) != len(y_arr):
        raise ValueError("hosts and labels must be 1-D sequences of identical length.")
    if len(y_arr) < 2:
        raise ValueError("Need at least 2 training samples for inner train/val split.")

    unique_hosts = np.unique(host_arr)
    n_unique_hosts = int(len(unique_hosts))
    if n_unique_hosts < 2:
        raise ValueError("Outer training folds must contain at least 2 distinct hosts.")

    effective_splits = min(max(2, int(n_inner_splits)), n_unique_hosts)
    expected_classes = set(int(c) for c in np.unique(y_arr))
    expected_attacks = {c for c in expected_classes if c != int(benign_id)}

    splitter = StratifiedGroupKFold(
        n_splits=effective_splits,
        shuffle=True,
        random_state=int(seed),
    )

    best_pair: Optional[tuple[np.ndarray, np.ndarray]] = None
    best_score: tuple[int, int, int, int] = (-1, -1, -1, -1)

    for tr_idx, va_idx in splitter.split(np.zeros(len(y_arr)), y=y_arr, groups=host_arr):
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue
        tr_classes = set(int(c) for c in np.unique(y_arr[tr_idx]))
        va_classes = set(int(c) for c in np.unique(y_arr[va_idx]))
        tr_has_all = int(expected_classes.issubset(tr_classes))
        va_has_benign_and_attack = int(
            (int(benign_id) in va_classes or int(benign_id) not in expected_classes)
            and (len(va_classes & expected_attacks) > 0 or not expected_attacks)
        )
        va_attack_cov = len(va_classes & expected_attacks)
        va_total_cov = len(va_classes)
        cand_score = (tr_has_all, va_has_benign_and_attack, va_attack_cov, va_total_cov)
        if cand_score > best_score:
            best_score = cand_score
            best_pair = (
                np.asarray(tr_idx, dtype=np.int64),
                np.asarray(va_idx, dtype=np.int64),
            )
            if tr_has_all == 1 and expected_classes.issubset(va_classes):
                break

    if best_pair is None:
        raise ValueError("StratifiedGroupKFold failed to produce a non-empty inner split.")

    tr_out, va_out = best_pair
    if set(host_arr[tr_out].tolist()) & set(host_arr[va_out].tolist()):
        raise AssertionError("Inner StratifiedGroupKFold leaked hosts between train and val.")
    return tr_out, va_out


def build_idx_to_fold_map(
    reference_df: pd.DataFrame,
    *,
    idx_col: Optional[str] = None,
    fold_col: str = "fold",
) -> dict[int, int]:
    """Build deterministic ``idx -> fold`` lookup dictionary from a dataset or reference OOF frame."""
    if fold_col not in reference_df.columns:
        raise ValueError(f"Reference DataFrame missing fold column '{fold_col}'.")
    if bool(reference_df[fold_col].isna().any()):
        raise ValueError(f"Reference fold column '{fold_col}' contains null/NaN values.")

    if idx_col is not None:
        if idx_col not in reference_df.columns:
            raise ValueError(f"Reference DataFrame missing idx column '{idx_col}'.")
        indices = reference_df[idx_col].to_numpy(dtype=np.int64)
    elif "idx" in reference_df.columns:
        indices = reference_df["idx"].to_numpy(dtype=np.int64)
    elif "_orig_idx" in reference_df.columns:
        indices = reference_df["_orig_idx"].to_numpy(dtype=np.int64)
    else:
        indices = np.arange(len(reference_df), dtype=np.int64)

    if len(np.unique(indices)) != len(indices):
        raise ValueError("Reference DataFrame contains duplicate idx values.")

    folds = reference_df[fold_col].to_numpy(dtype=np.int64)
    return {
        int(i_val): int(f_val)
        for i_val, f_val in zip(indices.tolist(), folds.tolist(), strict=True)
    }


def build_oof_predictions_frame(
    *,
    fold_idx: int,
    holdout_idx: Sequence[int] | np.ndarray,
    holdout_y: Sequence[int] | np.ndarray,
    logits_or_proba: np.ndarray,
    inputs_are_probs: bool = False,
) -> pd.DataFrame:
    """Build fold-aligned ``oof_predictions.parquet`` DataFrame with schema ``fold, idx, y_true, y_pred, proba``."""
    idx_arr = np.asarray(holdout_idx, dtype=np.int64)
    y_arr = np.asarray(holdout_y, dtype=np.int64)
    mat = np.asarray(logits_or_proba, dtype=np.float64)

    if idx_arr.ndim != 1 or y_arr.ndim != 1 or len(idx_arr) != len(y_arr):
        raise ValueError("holdout_idx and holdout_y must be 1-D arrays of identical length.")
    if mat.ndim != 2 or mat.shape[0] != len(idx_arr):
        raise ValueError(
            f"logits_or_proba shape {mat.shape} incompatible with n_rows={len(idx_arr)}."
        )
    if len(np.unique(idx_arr)) != len(idx_arr):
        raise ValueError("holdout_idx contains duplicate row indices.")
    if not bool(np.all(np.isfinite(mat))):
        raise ValueError("logits_or_proba contains NaN or Inf values.")

    if inputs_are_probs:
        proba = np.maximum(mat, 0.0)
        denom = np.sum(proba, axis=-1, keepdims=True)
        proba = np.divide(proba, np.maximum(denom, 1e-15))
    else:
        shifted = mat - np.max(mat, axis=-1, keepdims=True)
        exp_scores = np.exp(shifted)
        proba = np.divide(
            exp_scores,
            np.maximum(np.sum(exp_scores, axis=-1, keepdims=True), 1e-15),
        )

    y_pred = np.argmax(proba, axis=-1).astype(np.int64)
    frame = pd.DataFrame(
        {
            "fold": np.full(len(idx_arr), int(fold_idx), dtype=np.int64),
            "idx": idx_arr,
            "y_true": y_arr,
            "y_pred": y_pred,
            "proba": [row.astype(float).tolist() for row in proba],
        }
    )
    return frame.sort_values(["fold", "idx"]).reset_index(drop=True)


def verify_fold_alignment(
    oof_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    *,
    target_folds: Optional[Sequence[int]] = None,
    num_classes: int = 8,
    ref_idx_col: Optional[str] = None,
    ref_fold_col: str = "fold",
    ref_y_col: Optional[str] = None,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Verify OOF schema, exact ``idx -> fold`` & ``y_true`` alignment, and probability simplex invariants."""
    required_cols = ("fold", "idx", "y_true", "y_pred", "proba")
    missing = [c for c in required_cols if c not in oof_df.columns]
    if missing:
        raise ValueError(f"OOF DataFrame missing required column(s): {missing}")
    if len(oof_df) == 0:
        raise ValueError("OOF DataFrame is empty.")

    if ref_idx_col is not None:
        if ref_idx_col not in reference_df.columns:
            raise ValueError(f"Reference DataFrame missing idx column '{ref_idx_col}'.")
        ref_idx = reference_df[ref_idx_col].to_numpy(dtype=np.int64)
    elif "idx" in reference_df.columns:
        ref_idx = reference_df["idx"].to_numpy(dtype=np.int64)
    elif "_orig_idx" in reference_df.columns:
        ref_idx = reference_df["_orig_idx"].to_numpy(dtype=np.int64)
    else:
        ref_idx = np.arange(len(reference_df), dtype=np.int64)

    if len(np.unique(ref_idx)) != len(ref_idx):
        raise ValueError("Reference DataFrame contains duplicate idx values.")

    if ref_fold_col not in reference_df.columns:
        raise ValueError(f"Reference DataFrame missing fold column '{ref_fold_col}'.")
    ref_fold = reference_df[ref_fold_col].to_numpy(dtype=np.int64)

    resolved_y_col = ref_y_col
    if resolved_y_col is None:
        for cand in ("y_true", "label_id", "_label_id"):
            if cand in reference_df.columns:
                resolved_y_col = cand
                break
    if resolved_y_col is None or resolved_y_col not in reference_df.columns:
        raise ValueError(
            "Reference DataFrame must contain one of ('y_true', 'label_id', '_label_id') "
            "or an explicit ref_y_col."
        )
    ref_y = reference_df[resolved_y_col].to_numpy(dtype=np.int64)

    oof_idx = oof_df["idx"].to_numpy(dtype=np.int64)
    if len(np.unique(oof_idx)) != len(oof_idx):
        raise ValueError("OOF DataFrame contains duplicate idx values.")
    if bool(np.any(oof_idx < 0)):
        raise ValueError("OOF DataFrame contains negative idx values.")

    oof_folds = oof_df["fold"].to_numpy(dtype=np.int64)
    expected_folds = (
        sorted(int(f) for f in set(target_folds))
        if target_folds is not None
        else sorted(int(f) for f in np.unique(oof_folds))
    )
    observed_oof_folds = sorted(int(f) for f in np.unique(oof_folds))
    if observed_oof_folds != expected_folds:
        raise ValueError(
            f"Observed OOF folds {observed_oof_folds} do not match expected folds {expected_folds}."
        )

    ref_mask = np.isin(ref_fold, np.asarray(expected_folds, dtype=np.int64))
    sub_ref_idx = ref_idx[ref_mask]
    sub_ref_fold = ref_fold[ref_mask]
    sub_ref_y = ref_y[ref_mask]

    if len(oof_df) != len(sub_ref_idx):
        raise ValueError(
            f"OOF row count {len(oof_df)} != reference count {len(sub_ref_idx)} "
            f"for folds={expected_folds}."
        )

    ref_order = np.argsort(sub_ref_idx)
    oof_order = np.argsort(oof_idx)

    sorted_ref_idx = sub_ref_idx[ref_order]
    sorted_oof_idx = oof_idx[oof_order]
    if not np.array_equal(sorted_oof_idx, sorted_ref_idx):
        raise ValueError("OOF idx set does not match reference idx set for target folds.")

    sorted_oof_fold = oof_folds[oof_order]
    sorted_ref_fold = sub_ref_fold[ref_order]
    fold_mismatches = int(np.sum(sorted_oof_fold != sorted_ref_fold))
    if fold_mismatches > 0:
        raise ValueError(f"OOF fold mismatch on {fold_mismatches} rows.")

    sorted_oof_y = oof_df["y_true"].to_numpy(dtype=np.int64)[oof_order]
    sorted_ref_y = sub_ref_y[ref_order]
    y_mismatches = int(np.sum(sorted_oof_y != sorted_ref_y))
    if y_mismatches > 0:
        raise ValueError(f"OOF y_true mismatch on {y_mismatches} rows.")

    proba_mat = np.vstack([np.asarray(p, dtype=np.float64) for p in oof_df["proba"].to_list()])
    if proba_mat.shape != (len(oof_df), int(num_classes)):
        raise ValueError(f"OOF proba shape {proba_mat.shape} != {(len(oof_df), int(num_classes))}.")
    if not bool(np.all(np.isfinite(proba_mat))):
        raise ValueError("OOF proba contains NaN or Inf.")
    if bool(np.any(proba_mat < -float(atol))) or bool(np.any(proba_mat > 1.0 + float(atol))):
        raise ValueError("OOF proba contains values outside [0, 1].")

    row_sums = np.sum(proba_mat, axis=-1)
    max_sum_err = float(np.max(np.abs(row_sums - 1.0)))
    if max_sum_err > float(atol):
        raise ValueError(
            f"OOF proba row-sums deviate from 1.0 by max_err={max_sum_err:.3e} > atol={atol}."
        )

    expected_pred = np.argmax(proba_mat, axis=-1).astype(np.int64)
    actual_pred = oof_df["y_pred"].to_numpy(dtype=np.int64)
    if not np.array_equal(actual_pred, expected_pred):
        pred_mismatches = int(np.sum(actual_pred != expected_pred))
        raise ValueError(f"OOF y_pred != argmax(proba) on {pred_mismatches} rows.")

    return {
        "aligned": True,
        "folds": expected_folds,
        "n_rows": int(len(oof_df)),
        "fold_mismatches": 0,
        "y_true_mismatches": 0,
        "max_prob_sum_err": max_sum_err,
    }


verify_oof_fold_alignment = verify_fold_alignment


# ---------------------------------------------------------------------------
# Tau-Sweep & OOF Metrics Aggregation (R04, R06, R09)
# ---------------------------------------------------------------------------


def compute_attack_only_macro_f1(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    *,
    attack_class_ids: Sequence[int] = ATTACK_CLASS_IDS,
) -> float:
    """Compute 7-class attack-only macro-F1 excluding benign (apple-to-apple with T19/T23)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.size == 0 or len(attack_class_ids) == 0:
        return 0.0
    return float(
        f1_score(
            yt,
            yp,
            labels=[int(c) for c in attack_class_ids],
            average="macro",
            zero_division=0,
        )
    )


def apply_tau_logit_adjustment(
    logits: np.ndarray,
    priors: Sequence[float] | np.ndarray,
    tau: float,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute post-hoc logit-adjusted scores ``logits - tau * log(prior)`` (R04)."""
    logit_mat = np.asarray(logits, dtype=np.float64)
    if logit_mat.ndim != 2:
        raise ValueError(f"logits must be 2-D (N, C), got shape {logit_mat.shape}.")
    prior_arr = np.asarray(priors, dtype=np.float64)
    if prior_arr.ndim != 1 or prior_arr.shape[0] != logit_mat.shape[1]:
        raise ValueError(
            f"priors must be 1-D of length {logit_mat.shape[1]}, got shape {prior_arr.shape}."
        )
    if bool(np.any(prior_arr < 0.0)):
        raise ValueError("priors must be non-negative.")
    total = float(np.sum(prior_arr))
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("priors must have a finite positive sum.")
    if float(tau) == 0.0:
        return logit_mat.copy()
    norm_priors = prior_arr / total
    log_priors = np.log(np.clip(norm_priors, float(eps), 1.0))
    return logit_mat - float(tau) * log_priors[np.newaxis, :]


def evaluate_tau_sweep(
    scores: np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    priors: Optional[Sequence[float] | np.ndarray] = None,
    *,
    taus: Sequence[float] = DEFAULT_TAU_GRID,
    scores_are_probs: bool = False,
    attack_class_ids: Sequence[int] = ATTACK_CLASS_IDS,
    label_ids: Optional[Sequence[int]] = None,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Evaluate ``logits - tau * log(prior)`` across ``taus`` (R04, R06, R09).

    Args:
        scores: 2-D array ``(N, C)`` of raw logits (or probabilities if ``scores_are_probs=True``).
        y_true: 1-D integer array ``(N,)`` of true class IDs.
        priors: Optional 1-D array ``(C,)`` of training-fold class priors (or counts). When
            omitted, empirical priors of ``y_true`` are used.
        taus: Sequence of ``tau`` values (default ``(0.0, 0.25, 0.5, 0.75, 1.0)``).
        scores_are_probs: If True, convert ``scores`` via ``log(clip(scores, eps, 1.0))``.
        attack_class_ids: Attack class indices for 7-class attack-only macro-F1.
        label_ids: Optional explicit class label list for 8-class macro-F1.
        eps: Numerical floor for ``log``.
    """
    score_mat = np.asarray(scores, dtype=np.float64)
    if score_mat.ndim != 2:
        raise ValueError(f"scores must be 2-D (N, C), got shape {score_mat.shape}.")
    yt = np.asarray(y_true, dtype=np.int64)
    if yt.ndim != 1 or len(yt) != score_mat.shape[0]:
        raise ValueError(
            f"y_true must be 1-D of length {score_mat.shape[0]}, got shape {yt.shape}."
        )
    n_samples, n_classes = score_mat.shape
    resolved_labels = (
        [int(c) for c in label_ids] if label_ids is not None else list(range(n_classes))
    )

    if n_samples == 0:
        empty_sweep = {str(float(t)): 0.0 for t in taus}
        return {
            "best_tau": float(taus[0]) if taus else 0.0,
            "best_macro_f1": 0.0,
            "priors": [0.0] * n_classes,
            "sweep": empty_sweep,
            "attack_only_7class_sweep": dict(empty_sweep),
            "per_tau": {},
        }

    if bool(np.any(yt < 0)) or bool(np.any(yt >= n_classes)):
        raise ValueError(f"y_true contains class IDs outside [0, {n_classes - 1}].")

    if priors is None:
        norm_priors = compute_class_priors(yt, num_classes=n_classes)
    else:
        raw_p = np.asarray(priors, dtype=np.float64)
        if raw_p.ndim != 1 or raw_p.shape[0] != n_classes:
            raise ValueError(f"priors must have shape ({n_classes},), got {raw_p.shape}.")
        if bool(np.any(raw_p < 0.0)) or float(np.sum(raw_p)) <= 0.0:
            raise ValueError("priors must be non-negative with positive sum.")
        norm_priors = raw_p / float(np.sum(raw_p))

    base_logits = np.log(np.clip(score_mat, float(eps), 1.0)) if scores_are_probs else score_mat

    sweep: dict[str, float] = {}
    attack_sweep: dict[str, float] = {}
    per_tau: dict[str, dict[str, float]] = {}
    best_tau = float(taus[0]) if taus else 0.0
    best_macro_f1 = -1.0

    for tau_val in taus:
        tau_f = float(tau_val)
        key = str(tau_f)
        adj_logits = apply_tau_logit_adjustment(base_logits, norm_priors, tau_f, eps=eps)
        yp_tau = np.argmax(adj_logits, axis=-1).astype(np.int64)

        mf1 = float(f1_score(yt, yp_tau, labels=resolved_labels, average="macro", zero_division=0))
        wf1 = float(f1_score(yt, yp_tau, average="weighted", zero_division=0))
        acc = float(accuracy_score(yt, yp_tau))
        atk_mf1 = compute_attack_only_macro_f1(
            yt,
            yp_tau,
            attack_class_ids=attack_class_ids,
        )

        sweep[key] = mf1
        attack_sweep[key] = atk_mf1
        per_tau[key] = {
            "macro_f1": mf1,
            "weighted_f1": wf1,
            "accuracy": acc,
            "attack_only_7class_macro_f1": atk_mf1,
        }
        if mf1 > best_macro_f1 + 1e-12:
            best_macro_f1 = mf1
            best_tau = tau_f

    return {
        "best_tau": best_tau,
        "best_macro_f1": max(best_macro_f1, 0.0),
        "priors": [float(p) for p in norm_priors.tolist()],
        "sweep": sweep,
        "attack_only_7class_sweep": attack_sweep,
        "per_tau": per_tau,
    }


compute_tau_sweep = evaluate_tau_sweep


def compute_securebert2_oof_metrics(
    oof_df: pd.DataFrame,
    *,
    label2id: Mapping[str, int] = CANONICAL_8CLASS_LABEL2ID,
    hyperparameters: Optional[Mapping[str, Any]] = None,
    training_history: Optional[Mapping[int | str, Mapping[str, Any]]] = None,
    timings_sec: Optional[Mapping[str, Any]] = None,
    split_summary: Optional[Mapping[str, Any]] = None,
    train_priors_by_fold: Optional[Mapping[int | str, Sequence[float]]] = None,
    installed_versions: Optional[Mapping[str, str]] = None,
    fallbacks_triggered: Optional[Sequence[str]] = None,
    budget_stopped_early: bool = False,
    taus: Sequence[float] = DEFAULT_TAU_GRID,
) -> dict[str, Any]:
    """Assemble ``oof_metrics.json`` for T24 pilot fold-0 or full 3-fold OOF (R06)."""
    required_cols = ("fold", "idx", "y_true", "y_pred", "proba")
    missing = [c for c in required_cols if c not in oof_df.columns]
    if missing:
        raise ValueError(f"OOF DataFrame missing required column(s): {missing}")
    if len(oof_df) == 0:
        raise ValueError("OOF DataFrame is empty.")

    norm_label2id = {str(lbl): int(idx) for lbl, idx in label2id.items()}
    id2label = {int(idx): str(lbl) for lbl, idx in norm_label2id.items()}
    sorted_label_ids = sorted(id2label.keys())
    num_classes = len(sorted_label_ids)
    benign_id = norm_label2id.get(
        "benign",
        BENIGN_CLASS_ID if num_classes == 8 else max(sorted_label_ids),
    )
    attack_ids = [cid for cid in sorted_label_ids if cid != benign_id]

    y_true_all = oof_df["y_true"].to_numpy(dtype=np.int64)
    y_pred_all = oof_df["y_pred"].to_numpy(dtype=np.int64)
    folds_all = oof_df["fold"].to_numpy(dtype=np.int64)
    proba_mat = np.vstack([np.asarray(r, dtype=np.float64) for r in oof_df["proba"].to_list()])

    evaluated_folds = sorted(int(f) for f in np.unique(folds_all))
    per_fold_out: dict[str, dict[str, Any]] = {}
    per_fold_tau_sweeps: dict[str, dict[str, Any]] = {}

    for fold_val in evaluated_folds:
        f_str = str(fold_val)
        f_mask = folds_all == fold_val
        yt_f = y_true_all[f_mask]
        yp_f = y_pred_all[f_mask]
        proba_f = proba_mat[f_mask]

        fold_entry: dict[str, Any] = {
            "macro_f1": float(
                f1_score(yt_f, yp_f, labels=sorted_label_ids, average="macro", zero_division=0)
            ),
            "weighted_f1": float(f1_score(yt_f, yp_f, average="weighted", zero_division=0)),
            "accuracy": float(accuracy_score(yt_f, yp_f)),
            "attack_only_7class_macro_f1": compute_attack_only_macro_f1(
                yt_f,
                yp_f,
                attack_class_ids=attack_ids,
            ),
            "n": int(yt_f.shape[0]),
            "n_attack": int(np.sum(yt_f != benign_id)),
        }
        if training_history:
            f_hist = training_history.get(fold_val) or training_history.get(f_str)
            if f_hist:
                fold_entry.update(dict(f_hist))
        per_fold_out[f_str] = fold_entry

        fold_priors: Optional[Sequence[float]] = None
        if train_priors_by_fold:
            fold_priors = train_priors_by_fold.get(fold_val) or train_priors_by_fold.get(f_str)
        per_fold_tau_sweeps[f_str] = evaluate_tau_sweep(
            proba_f,
            yt_f,
            priors=fold_priors,
            taus=taus,
            scores_are_probs=True,
            attack_class_ids=attack_ids,
            label_ids=sorted_label_ids,
        )

    pooled_macro = float(
        f1_score(y_true_all, y_pred_all, labels=sorted_label_ids, average="macro", zero_division=0)
    )
    pooled_weighted = float(f1_score(y_true_all, y_pred_all, average="weighted", zero_division=0))
    pooled_acc = float(accuracy_score(y_true_all, y_pred_all))
    pooled_atk_macro = compute_attack_only_macro_f1(
        y_true_all,
        y_pred_all,
        attack_class_ids=attack_ids,
    )

    prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true_all,
        y_pred_all,
        labels=sorted_label_ids,
        average=None,
        zero_division=0,
    )
    per_class_out: dict[str, dict[str, Any]] = {}
    for pos_i, cls_id in enumerate(sorted_label_ids):
        cls_name = id2label.get(cls_id, str(cls_id))
        per_class_out[cls_name] = {
            "precision": float(prec_arr[pos_i]),
            "recall": float(rec_arr[pos_i]),
            "f1": float(f1_arr[pos_i]),
            "support": int(sup_arr[pos_i]),
        }

    # Aggregate training-fold priors across evaluated folds (exact fold-0 train prior in pilot)
    pooled_train_priors: Optional[np.ndarray] = None
    priors_source = "empirical_oof"
    if train_priors_by_fold:
        collected: list[np.ndarray] = []
        weights: list[int] = []
        for f_val in evaluated_folds:
            p_seq = train_priors_by_fold.get(f_val) or train_priors_by_fold.get(str(f_val))
            if p_seq is not None:
                p_arr = np.asarray(p_seq, dtype=np.float64)
                if p_arr.shape == (num_classes,) and float(np.sum(p_arr)) > 0.0:
                    collected.append(p_arr / float(np.sum(p_arr)))
                    weights.append(int(per_fold_out[str(f_val)]["n"]))
        if collected:
            w_arr = np.asarray(weights, dtype=np.float64)
            pooled_train_priors = np.average(np.vstack(collected), axis=0, weights=w_arr)
            priors_source = "training_folds"

    tau_sweep_summary = evaluate_tau_sweep(
        proba_mat,
        y_true_all,
        priors=pooled_train_priors,
        taus=taus,
        scores_are_probs=True,
        attack_class_ids=attack_ids,
        label_ids=sorted_label_ids,
    )
    tau_sweep_summary["priors_source"] = priors_source
    tau_sweep_summary["per_fold"] = per_fold_tau_sweeps

    resolved_hp = dict(DEFAULT_SECUREBERT2_LORA_HYPERPARAMETERS)
    if hyperparameters:
        resolved_hp.update(dict(hyperparameters))

    if evaluated_folds == [0]:
        mode = "pilot_fold0"
    elif len(evaluated_folds) == int((split_summary or {}).get("n_folds", 3)):
        mode = "all_folds"
    else:
        mode = "partial_folds"

    deltas: dict[str, float] = {
        "vs_T19_K1_pooled_macro_f1": round(
            pooled_macro - REFERENCE_METRICS["T19_K1_pooled_macro_f1"], 6
        ),
        "vs_T19_K1_attack_only_7class_macro_f1": round(
            pooled_atk_macro - REFERENCE_METRICS["T19_K1_attack_only_7class_macro_f1"], 6
        ),
        "vs_T18_v6_pooled_macro_f1": round(
            pooled_macro - REFERENCE_METRICS["T18_v6_pooled_macro_f1"], 6
        ),
        "vs_T23_concat_head_pooled_macro_f1": round(
            pooled_macro - REFERENCE_METRICS["T23_concat_head_pooled_macro_f1"], 6
        ),
        "vs_T23_control8_pooled_macro_f1": round(
            pooled_macro - REFERENCE_METRICS["T23_control8_pooled_macro_f1"], 6
        ),
    }
    if "0" in per_fold_out:
        f0_mf1 = float(per_fold_out["0"]["macro_f1"])
        deltas["fold0_vs_T19_K1_fold0_macro_f1"] = round(
            f0_mf1 - REFERENCE_METRICS["T19_K1_fold0_macro_f1"], 6
        )
        deltas["fold0_vs_T23_concat_head_fold0_macro_f1"] = round(
            f0_mf1 - REFERENCE_METRICS["T23_concat_head_fold0_macro_f1"], 6
        )
        deltas["fold0_vs_T23_control8_fold0_macro_f1"] = round(
            f0_mf1 - REFERENCE_METRICS["T23_control8_fold0_macro_f1"], 6
        )

    return {
        "task": "T24_securebert2_lora",
        "mode": mode,
        "evaluated_folds": evaluated_folds,
        "primary_metric": "pooled.macro_f1",
        "pooled": {
            "macro_f1": pooled_macro,
            "weighted_f1": pooled_weighted,
            "accuracy": pooled_acc,
            "attack_only_7class_macro_f1": pooled_atk_macro,
            "n": int(len(y_true_all)),
            "n_attack": int(np.sum(y_true_all != benign_id)),
        },
        "attack_only_7class_macro_f1": pooled_atk_macro,
        "per_fold": per_fold_out,
        "per_class": per_class_out,
        "tau_sweep": tau_sweep_summary,
        "logit_adjust": {
            "best_tau": tau_sweep_summary["best_tau"],
            "best_macro_f1": tau_sweep_summary["best_macro_f1"],
            "sweep": tau_sweep_summary["sweep"],
            "attack_only_7class_sweep": tau_sweep_summary["attack_only_7class_sweep"],
        },
        "reference_metrics": dict(REFERENCE_METRICS),
        "deltas_vs_reference": deltas,
        "hyperparameters": resolved_hp,
        "timings_sec": dict(timings_sec or {}),
        "installed_versions": dict(installed_versions or {}),
        "fallbacks_triggered": list(fallbacks_triggered or []),
        "budget_stopped_early": bool(budget_stopped_early),
        "split_summary": dict(split_summary or {}),
        "label2id": norm_label2id,
    }


def render_t24_ml_run_report(
    metrics: Mapping[str, Any],
    *,
    kernel_id: str = DEFAULT_T24_KERNEL_ID,
    dataset_path: str = "/kaggle/input/datasets/mainz24/soc-dsl-parquet/tactics_v1.parquet",
    device_summary: str = "cuda",
) -> str:
    """Render ``ML_RUN_REPORT.md`` following T19/T23 conventions (R06)."""
    pooled = dict(metrics.get("pooled") or {})
    per_fold = dict(metrics.get("per_fold") or {})
    per_class = dict(metrics.get("per_class") or {})
    tau_sweep = dict(metrics.get("tau_sweep") or {})
    refs = dict(metrics.get("reference_metrics") or REFERENCE_METRICS)
    hp = dict(metrics.get("hyperparameters") or {})
    timings = dict(metrics.get("timings_sec") or {})
    split_info = dict(metrics.get("split_summary") or {})
    versions = dict(metrics.get("installed_versions") or {})
    fallbacks = list(metrics.get("fallbacks_triggered") or [])
    eval_folds = list(metrics.get("evaluated_folds") or [])
    mode = str(metrics.get("mode") or "pilot_fold0")

    lines: list[str] = [
        "# ML Run Report: T24 SecureBERT 2.0 (ModernBERT) LoRA",
        "",
        f"- **Kernel ID:** `{kernel_id}`",
        f"- **Run Mode:** `{mode}` (`evaluated_folds={eval_folds}`)",
        f"- **Backbone:** `{hp.get('model_id', SECUREBERT2_MODEL_ID)}`",
        f"- **Dataset:** `{dataset_path}` (`n_rows={split_info.get('n_rows', 'n/a')}`, "
        f"`n_hosts={split_info.get('n_hosts', 'n/a')}`, `n_folds={split_info.get('n_folds', 3)}`)",
        f"- **Compute / Device:** `{device_summary}`",
        f"- **Budget Early Stop Triggered:** `{bool(metrics.get('budget_stopped_early', False))}`",
        f"- **Fallbacks Triggered:** `{fallbacks if fallbacks else 'none'}`",
        f"- **Total Wall Time:** `{float(timings.get('total_wall_sec', 0.0)):.2f}s`",
        "",
        "---",
        "",
        "## 1. OOF Summary vs Reference Baselines",
        "",
        "| Model / Run | Scope | Macro-F1 (8-cls) | Attack-Only Macro-F1 (7-cls) | Weighted-F1 | Accuracy | Best Tau-Sweep Macro-F1 (`tau`) |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| Reference: `T19 K=1 (Single-event)` | Pooled 3-fold | `{refs.get('T19_K1_pooled_macro_f1', 0.23461):.5f}` | "
        f"`{refs.get('T19_K1_attack_only_7class_macro_f1', 0.15932):.5f}` | `n/a` | "
        f"`{refs.get('T19_K1_pooled_accuracy', 0.46608):.5f}` | `n/a` |",
        f"| Reference: `T19 K=1 (Fold 0)` | Fold 0 | `{refs.get('T19_K1_fold0_macro_f1', 0.13688):.5f}` | `n/a` | `0.15273` | `0.21995` | `n/a` |",
        f"| Reference: `T18 v6 (SecBERT E2E)` | Pooled 3-fold | `{refs.get('T18_v6_pooled_macro_f1', 0.21480):.5f}` | `n/a` | `n/a` | `n/a` | `n/a` |",
        f"| Reference: `T23 concat_head` | Pooled 3-fold | `{refs.get('T23_concat_head_pooled_macro_f1', 0.21700):.5f}` | `0.13907` | `0.34148` | `0.38515` | `n/a` |",
        f"| Reference: `T23 control8` | Pooled 3-fold | `{refs.get('T23_control8_pooled_macro_f1', 0.21519):.5f}` | `0.13717` | `0.34060` | `0.38419` | `n/a` |",
        f"| **`T24 SecureBERT 2.0 LoRA`** | `{mode}` (`folds={eval_folds}`) | "
        f"**`{float(pooled.get('macro_f1', 0.0)):.5f}`** | "
        f"**`{float(pooled.get('attack_only_7class_macro_f1', 0.0)):.5f}`** | "
        f"`{float(pooled.get('weighted_f1', 0.0)):.5f}` | "
        f"`{float(pooled.get('accuracy', 0.0)):.5f}` | "
        f"`{float(tau_sweep.get('best_macro_f1', 0.0)):.5f}` (`tau={tau_sweep.get('best_tau', 0.0)}`) |",
        "",
        "## 2. Per-Fold Breakdown",
        "",
        "| Fold | `n` | `n_attack` | Macro-F1 | Attack-Only 7-cls Macro-F1 | Weighted-F1 | Accuracy | Best Epoch / Trained | Inner Val Macro-F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for f_key in sorted(per_fold.keys(), key=lambda x: int(x)):
        fb = dict(per_fold[f_key])
        lines.append(
            f"| {f_key} | {fb.get('n', 0)} | {fb.get('n_attack', 0)} | "
            f"`{float(fb.get('macro_f1', 0.0)):.5f}` | "
            f"`{float(fb.get('attack_only_7class_macro_f1', 0.0)):.5f}` | "
            f"`{float(fb.get('weighted_f1', 0.0)):.5f}` | "
            f"`{float(fb.get('accuracy', 0.0)):.5f}` | "
            f"{fb.get('best_epoch', '-')}/{fb.get('epochs_trained', '-')} | "
            f"`{float(fb.get('val_macro_f1_best', 0.0)):.5f}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Class Metrics",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for cls_name, cb in per_class.items():
        lines.append(
            f"| `{cls_name}` | `{float(cb.get('precision', 0.0)):.5f}` | "
            f"`{float(cb.get('recall', 0.0)):.5f}` | "
            f"`{float(cb.get('f1', 0.0)):.5f}` | {int(cb.get('support', 0))} |"
        )

    sweep_8 = dict(tau_sweep.get("sweep") or {})
    sweep_7 = dict(tau_sweep.get("attack_only_7class_sweep") or {})
    tau_keys = [str(float(t)) for t in DEFAULT_TAU_GRID]
    lines.extend(
        [
            "",
            "## 4. Balanced Softmax Post-Hoc Tau Sweep (`logits - tau * log(prior)`)",
            "",
            "| Metric | " + " | ".join(f"`tau={t}`" for t in tau_keys) + " |",
            "|---|" + "|".join("---:" for _ in tau_keys) + "|",
            "| 8-Class Macro-F1 | "
            + " | ".join(f"`{float(sweep_8.get(t, 0.0)):.5f}`" for t in tau_keys)
            + " |",
            "| 7-Class Attack-Only Macro-F1 | "
            + " | ".join(f"`{float(sweep_7.get(t, 0.0)):.5f}`" for t in tau_keys)
            + " |",
            "",
            "## 5. Hyperparameters, Versions & Phase Timings",
            "",
            "### Hyperparameters",
            "```json",
            json.dumps(hp, indent=2, sort_keys=True),
            "```",
            "",
            "### Installed Versions",
            "```json",
            json.dumps(versions, indent=2, sort_keys=True),
            "```",
            "",
            "### Timings (seconds)",
            "```json",
            json.dumps(timings, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "ATTACK_CLASS_IDS",
    "BENIGN_CLASS_ID",
    "BalancedSoftmaxLoss",
    "CANONICAL_8CLASS_ID2LABEL",
    "CANONICAL_8CLASS_LABEL2ID",
    "DEFAULT_SECUREBERT2_LORA_HYPERPARAMETERS",
    "DEFAULT_T24_KERNEL_ID",
    "DEFAULT_TAU_GRID",
    "LoraConfigSpec",
    "REFERENCE_METRICS",
    "SECUREBERT2_MODEL_ID",
    "apply_lora_to_model",
    "apply_tau_logit_adjustment",
    "assemble_lora_config",
    "balanced_softmax_loss",
    "build_idx_to_fold_map",
    "build_lora_config",
    "build_oof_predictions_frame",
    "compute_attack_only_macro_f1",
    "compute_class_priors",
    "compute_securebert2_oof_metrics",
    "compute_tau_sweep",
    "discover_classifier_modules_to_save",
    "discover_lora_target_modules",
    "discover_modernbert_lora_targets",
    "evaluate_tau_sweep",
    "lora_config_to_dict",
    "render_t24_ml_run_report",
    "seed_everything",
    "split_inner_train_val_by_host",
    "validate_host_fold_split",
    "verify_fold_alignment",
    "verify_oof_fold_alignment",
]
