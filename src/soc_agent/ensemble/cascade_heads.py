"""Soft two-stage cascade, 8-way control, and gated concatenated heads on frozen encoders (T23).

Implements:
- R03: Soft two-stage ``cascade`` variant:
  1) Binary ``GateMLPHead`` (``768 -> 256 -> 1``) with ``pos_weight`` BCE-with-logits + EMA (0.999).
  2) 7-way ``AttackMLPHead`` / ``AttackTransformerHead`` trained ONLY on attack rows of training
     folds with Balanced Softmax (Ren et al., 2020), Manifold Mixup (``alpha ~ U(0.2, 0.8)``,
     ``prob=0.3``), EMA (0.999), and ``sqrt(n_c)`` class-balanced sampling.
  3) Soft probability combination without hard thresholding:
     ``P(benign) = 1 - P_gate(attack)`` and ``P(c) = P_gate(attack) * P_attack(c)``.
- R04: ``control8`` (8-way head on 768-d SecBERT with Balanced Softmax + EMA) and
  ``concat_head`` (gated-attention MLP on ``[SecBERT_768 || MiniLM_384]`` 1152-d with
  Balanced Softmax + Manifold Mixup + EMA).
- R05: Seeded training recipe (seed=42, inner SGKF by host, patience=3, max_epochs=8,
  AdamW lr in {2e-4 MLP, 1e-4 Transformer}, weight_decay=0.01, batch_size=1024).
- R06: Fold-aligned OOF predictions schema, metrics with attack-only 7-class macro-F1 and
  logit-adjustment tau-sweep, and ``ML_RUN_REPORT.md`` generator.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import WeightedRandomSampler

from soc_agent.metrics.classification import (
    DEFAULT_LOGIT_ADJUSTMENT_TAUS,
    apply_logit_adjustment,
    evaluate_logit_adjustment,
)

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
SUPPORTED_VARIANTS: tuple[str, ...] = ("cascade", "control8", "concat_head")
MINILM_SKIPPED_REASON: str = "SKIPPED (no MiniLM assets)"

REFERENCE_METRICS: dict[str, float] = {
    "T19_K1_pooled_macro_f1": 0.23461,
    "T19_K1_pooled_accuracy": 0.46608,
    "T19_K1_attack_only_7class_macro_f1": 0.15932,
    "T19_K7_attack_only_7class_macro_f1": 0.17563,
    "T18_v6_pooled_macro_f1": 0.21480,
}

DEFAULT_CASCADE_HYPERPARAMETERS: dict[str, Any] = {
    "seed": 42,
    "max_epochs": 8,
    "patience": 3,
    "batch_size": 1024,
    "lr_mlp": 2e-4,
    "lr_transformer": 1e-4,
    "weight_decay": 0.01,
    "hidden_dim": 256,
    "dropout": 0.15,
    "ema_decay": 0.999,
    "mixup_prob": 0.3,
    "mixup_alpha_min": 0.2,
    "mixup_alpha_max": 0.8,
    "attack_head_type": "mlp",
    "inner_val_splits": 6,
    "encoder_repo_id": "Mainz24/secbert-soc-tactic",
    "encoder_max_length": 128,
    "encoder_batch_size": 256,
    "logit_adjustment_taus": list(DEFAULT_LOGIT_ADJUSTMENT_TAUS),
}


# ---------------------------------------------------------------------------
# Pure-logic Losses, Sampling, Mixup & Probability Combination (R03, R09)
# ---------------------------------------------------------------------------


def balanced_softmax_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_counts_or_priors: torch.Tensor | np.ndarray | Sequence[float],
    *,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute Balanced Softmax cross-entropy loss (Ren et al., NeurIPS 2020).

    Shifts raw logits by ``log(priors)`` computed from the training subset class
    distribution before taking log-softmax:
        ``L(z, y) = -log( exp(z_y + log(pi_y)) / sum_c exp(z_c + log(pi_c)) )``

    Supports both 1-D integer class indices ``(B,)`` and 2-D soft target probability
    distributions ``(B, C)`` (for Manifold Mixup).
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D (B, C), got shape {tuple(logits.shape)}.")
    batch_size, num_classes = logits.shape
    if batch_size == 0:
        return logits.sum() * 0.0

    priors_t = torch.as_tensor(
        class_counts_or_priors,
        dtype=torch.float64,
        device=logits.device,
    )
    if priors_t.ndim != 1 or priors_t.shape[0] != num_classes:
        raise ValueError(
            f"class_counts_or_priors must be 1-D of length {num_classes}, "
            f"got shape {tuple(priors_t.shape)}."
        )
    if bool((priors_t < 0).any()):
        raise ValueError("class_counts_or_priors must be non-negative.")
    total_mass = float(priors_t.sum().item())
    if total_mass <= 0.0:
        raise ValueError("class_counts_or_priors must have positive total sum.")

    norm_priors = priors_t / total_mass
    log_priors = torch.log(torch.clamp(norm_priors, min=float(eps))).to(dtype=logits.dtype)
    adjusted_logits = logits + log_priors.unsqueeze(0)
    log_probs = F.log_softmax(adjusted_logits, dim=-1)

    if targets.ndim == 1:
        if targets.shape[0] != batch_size:
            raise ValueError(
                f"1-D targets length {targets.shape[0]} != batch_size {batch_size}."
            )
        per_sample = F.nll_loss(log_probs, targets.to(dtype=torch.long), reduction="none")
    elif targets.ndim == 2:
        if targets.shape != (batch_size, num_classes):
            raise ValueError(
                f"2-D soft targets shape {tuple(targets.shape)} != {(batch_size, num_classes)}."
            )
        soft_t = targets.to(device=logits.device, dtype=logits.dtype)
        per_sample = -torch.sum(soft_t * log_probs, dim=-1)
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

    log_priors: torch.Tensor
    priors: torch.Tensor

    def __init__(
        self,
        class_counts_or_priors: torch.Tensor | np.ndarray | Sequence[float],
        *,
        eps: float = 1e-12,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        raw = torch.as_tensor(class_counts_or_priors, dtype=torch.float64)
        if raw.ndim != 1 or raw.numel() == 0:
            raise ValueError("class_counts_or_priors must be a non-empty 1-D sequence.")
        if bool((raw < 0).any()):
            raise ValueError("class_counts_or_priors must be non-negative.")
        total = float(raw.sum().item())
        if total <= 0.0:
            raise ValueError("class_counts_or_priors must have positive sum.")
        norm_priors = (raw / total).to(dtype=torch.float32)
        log_p = torch.log(torch.clamp(raw / total, min=float(eps))).to(dtype=torch.float32)
        self.register_buffer("priors", norm_priors)
        self.register_buffer("log_priors", log_p)
        self.eps = float(eps)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Balanced Softmax loss on ``logits`` against hard or soft ``targets``."""
        return balanced_softmax_loss(
            logits,
            targets,
            self.priors,
            eps=self.eps,
            reduction=self.reduction,
        )


def compute_sqrt_class_priors(
    labels: Sequence[int] | np.ndarray,
    num_classes: Optional[int] = None,
) -> np.ndarray:
    """Return per-class sampling probabilities proportional to ``sqrt(n_c)``."""
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("labels must be a non-empty 1-D integer array.")
    if np.any(y < 0):
        raise ValueError("labels must be non-negative integer class indices.")
    inferred_c = int(y.max()) + 1
    n_cls = int(num_classes) if num_classes is not None else inferred_c
    if n_cls < inferred_c:
        raise ValueError(f"num_classes={n_cls} is smaller than max label + 1 ({inferred_c}).")

    counts = np.bincount(y, minlength=n_cls).astype(np.float64)
    sqrt_counts = np.sqrt(counts)
    denom = float(np.sum(sqrt_counts))
    if denom <= 0.0:
        raise ValueError("Unable to compute sqrt class priors from zero total counts.")
    return sqrt_counts / denom


def compute_sqrt_sampling_weights(
    labels: Sequence[int] | np.ndarray,
    num_classes: Optional[int] = None,
) -> np.ndarray:
    """Compute normalized per-sample weights for ``sqrt(n_c)`` class-balanced sampling.

    For class ``c`` with ``n_c > 0`` training examples, each sample ``i`` in class ``c``
    receives weight proportional to ``1 / sqrt(n_c)`` so the total sampling probability
    mass of class ``c`` equals ``n_c * (1 / sqrt(n_c)) = sqrt(n_c)`` (normalized across
    all samples so ``weights.sum() == 1.0``).
    """
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("labels must be a non-empty 1-D integer array.")
    if np.any(y < 0):
        raise ValueError("labels must be non-negative integer class indices.")
    inferred_c = int(y.max()) + 1
    n_cls = int(num_classes) if num_classes is not None else inferred_c
    if n_cls < inferred_c:
        raise ValueError(f"num_classes={n_cls} is smaller than max label + 1 ({inferred_c}).")

    counts = np.bincount(y, minlength=n_cls).astype(np.float64)
    inv_sqrt_per_class = np.zeros(n_cls, dtype=np.float64)
    present = counts > 0
    inv_sqrt_per_class[present] = 1.0 / np.sqrt(counts[present])

    sample_weights = inv_sqrt_per_class[y]
    total = float(np.sum(sample_weights))
    if total <= 0.0:
        raise ValueError("Total sample weight must be positive.")
    return sample_weights / total


def compute_gate_pos_weight(
    is_attack_labels: Sequence[int] | np.ndarray,
    *,
    min_weight: float = 1e-3,
    max_weight: float = 1e3,
) -> float:
    """Compute BCE ``pos_weight = n_benign / max(n_attack, 1)`` clamped to safe bounds."""
    y = np.asarray(is_attack_labels, dtype=np.int64)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("is_attack_labels must be a non-empty 1-D binary array.")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("is_attack_labels must contain only binary values {0, 1}.")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 1.0
    raw = float(n_neg) / float(n_pos)
    return float(np.clip(raw, min_weight, max_weight))


def combine_soft_cascade_probas(
    p_gate_attack: np.ndarray | torch.Tensor,
    p_attack_classes: np.ndarray | torch.Tensor,
    *,
    benign_id: int = BENIGN_CLASS_ID,
) -> np.ndarray | torch.Tensor:
    """Combine binary gate ``P_gate(attack)`` and 7-way ``P_attack(c)`` softly (R03.3).

    Formulas (no hard threshold):
        ``P(benign) = 1 - P_gate(attack)``
        ``P(c) = P_gate(attack) * P_attack(c)``  for each attack class ``c``.

    Preserves input container type (``numpy.ndarray`` or ``torch.Tensor``).
    """
    is_tensor = torch.is_tensor(p_gate_attack) or torch.is_tensor(p_attack_classes)
    if is_tensor:
        gate_t = torch.as_tensor(p_gate_attack)
        atk_t = torch.as_tensor(p_attack_classes, device=gate_t.device)
        out_dtype = (
            atk_t.dtype
            if atk_t.is_floating_point()
            else (gate_t.dtype if gate_t.is_floating_point() else torch.float32)
        )
        gate_f = gate_t.to(dtype=torch.float64)
        atk_f = atk_t.to(dtype=torch.float64)
        if gate_f.ndim == 2 and gate_f.shape[1] == 1:
            gate_f = gate_f.squeeze(-1)
        if gate_f.ndim != 1:
            raise ValueError(
                f"p_gate_attack must have shape (N,) or (N, 1), got {tuple(gate_t.shape)}."
            )
        if atk_f.ndim != 2 or atk_f.shape[0] != gate_f.shape[0]:
            raise ValueError(
                f"p_attack_classes must have shape ({gate_f.shape[0]}, C_attack), "
                f"got {tuple(atk_t.shape)}."
            )
        n_samples, n_attack = atk_f.shape
        num_total = n_attack + 1
        if benign_id < 0 or benign_id >= num_total:
            raise ValueError(f"benign_id={benign_id} out of range [0, {num_total - 1}].")

        gate_clamped = torch.clamp(gate_f, 0.0, 1.0)
        atk_nonneg = torch.clamp(atk_f, min=0.0)
        row_sums = atk_nonneg.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(atk_nonneg, 1.0 / float(max(n_attack, 1)))
        atk_norm = torch.where(row_sums > 0.0, atk_nonneg / torch.clamp(row_sums, min=1e-15), uniform)

        combined = torch.empty((n_samples, num_total), dtype=torch.float64, device=gate_f.device)
        attack_cols = [c for c in range(num_total) if c != benign_id]
        combined[:, benign_id] = 1.0 - gate_clamped
        combined[:, attack_cols] = gate_clamped.unsqueeze(-1) * atk_norm
        return combined.to(dtype=out_dtype)

    gate_np = np.asarray(p_gate_attack, dtype=np.float64)
    atk_np = np.asarray(p_attack_classes, dtype=np.float64)
    if gate_np.ndim == 2 and gate_np.shape[1] == 1:
        gate_np = gate_np[:, 0]
    if gate_np.ndim != 1:
        raise ValueError(
            f"p_gate_attack must have shape (N,) or (N, 1), got {gate_np.shape}."
        )
    if atk_np.ndim != 2 or atk_np.shape[0] != gate_np.shape[0]:
        raise ValueError(
            f"p_attack_classes must have shape ({gate_np.shape[0]}, C_attack), got {atk_np.shape}."
        )
    n_samples, n_attack = atk_np.shape
    num_total = n_attack + 1
    if benign_id < 0 or benign_id >= num_total:
        raise ValueError(f"benign_id={benign_id} out of range [0, {num_total - 1}].")

    gate_clamped_np = np.clip(gate_np, 0.0, 1.0)
    atk_nonneg_np = np.maximum(atk_np, 0.0)
    row_sums_np = np.sum(atk_nonneg_np, axis=-1, keepdims=True)
    uniform_np = np.full_like(atk_nonneg_np, 1.0 / float(max(n_attack, 1)))
    atk_norm_np = np.where(
        row_sums_np > 0.0,
        np.divide(atk_nonneg_np, np.maximum(row_sums_np, 1e-15)),
        uniform_np,
    )

    combined_np = np.empty((n_samples, num_total), dtype=np.float64)
    attack_cols = [c for c in range(num_total) if c != benign_id]
    combined_np[:, benign_id] = 1.0 - gate_clamped_np
    combined_np[:, attack_cols] = gate_clamped_np[:, np.newaxis] * atk_norm_np
    return combined_np


def manifold_mixup_embeddings(
    features: torch.Tensor,
    targets_onehot: torch.Tensor,
    *,
    rng: np.random.Generator,
    prob: float = 0.3,
    alpha_min: float = 0.2,
    alpha_max: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Apply Manifold Mixup to an embedding/hidden batch with probability ``prob``.

    When triggered, draws ``alpha ~ Uniform(alpha_min, alpha_max)``, then
    ``lam ~ Beta(alpha, alpha)``, and linearly interpolates both ``features``
    and ``targets_onehot`` across a random batch permutation.
    """
    bsz = int(features.shape[0])
    if bsz < 2 or prob <= 0.0 or float(rng.random()) >= float(prob):
        return features, targets_onehot, False

    alpha = float(rng.uniform(float(alpha_min), float(alpha_max)))
    lam = float(rng.beta(alpha, alpha))
    perm_np = rng.permutation(bsz)
    perm_t = torch.from_numpy(perm_np).to(device=features.device, dtype=torch.long)

    mixed_feat = lam * features + (1.0 - lam) * features[perm_t]
    mixed_targets = lam * targets_onehot + (1.0 - lam) * targets_onehot[perm_t]
    return mixed_feat, mixed_targets, True


# ---------------------------------------------------------------------------
# Fold Alignment & Host-Grouped Inner Split Helpers (R02, R05, R06, R09)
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
    host_fold_counts = df.assign(_host_str=hosts, _fold_int=folds).groupby("_host_str")[
        "_fold_int"
    ].nunique()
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


def verify_fold_alignment(
    oof_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    *,
    num_classes: int = 8,
    ref_idx_col: Optional[str] = None,
    ref_fold_col: str = "fold",
    ref_y_col: Optional[str] = None,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Verify OOF schema and 1-to-1 ``(idx, fold, y_true)`` alignment per variant (R06, R09)."""
    required_cols = ("variant", "k", "fold", "idx", "y_true", "y_pred", "proba")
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

    ref_order = np.argsort(ref_idx)
    sorted_ref_idx = ref_idx[ref_order]
    sorted_ref_fold = ref_fold[ref_order]
    sorted_ref_y = ref_y[ref_order]

    variants = [str(v) for v in pd.unique(oof_df["variant"])]
    for variant_name in variants:
        sub = oof_df[oof_df["variant"] == variant_name]
        if len(sub) != len(sorted_ref_idx):
            raise ValueError(
                f"Variant '{variant_name}' row count {len(sub)} != reference count {len(sorted_ref_idx)}."
            )
        sub_idx = sub["idx"].to_numpy(dtype=np.int64)
        if len(np.unique(sub_idx)) != len(sub_idx):
            raise ValueError(f"Variant '{variant_name}' contains duplicate idx values.")

        sub_order = np.argsort(sub_idx)
        if not np.array_equal(sub_idx[sub_order], sorted_ref_idx):
            raise ValueError(f"Variant '{variant_name}' idx values do not match reference idx set.")
        if not np.array_equal(sub["fold"].to_numpy(dtype=np.int64)[sub_order], sorted_ref_fold):
            raise ValueError(f"Variant '{variant_name}' fold values mismatch reference on idx join.")
        if not np.array_equal(sub["y_true"].to_numpy(dtype=np.int64)[sub_order], sorted_ref_y):
            raise ValueError(f"Variant '{variant_name}' y_true values mismatch reference on idx join.")

        k_vals = sub["k"].to_numpy(dtype=np.int64)
        if not np.all(k_vals == 1):
            raise ValueError(f"Variant '{variant_name}' placeholder k must be 1 for all rows.")

        proba_mat = np.vstack([np.asarray(p, dtype=np.float64) for p in sub["proba"].to_list()])
        if proba_mat.shape != (len(sub), int(num_classes)):
            raise ValueError(
                f"Variant '{variant_name}' proba matrix shape {proba_mat.shape} "
                f"!= {(len(sub), int(num_classes))}."
            )
        if not np.all(np.isfinite(proba_mat)):
            raise ValueError(f"Variant '{variant_name}' proba contains NaN or Inf.")
        if np.any(proba_mat < -float(atol)) or np.any(proba_mat > 1.0 + float(atol)):
            raise ValueError(f"Variant '{variant_name}' proba values outside [0, 1].")
        row_sums = np.sum(proba_mat, axis=-1)
        if not np.allclose(row_sums, 1.0, atol=float(atol)):
            max_err = float(np.max(np.abs(row_sums - 1.0)))
            raise ValueError(
                f"Variant '{variant_name}' proba rows do not sum to 1.0 (max_err={max_err:.3e})."
            )

    return {
        "aligned": True,
        "variants": variants,
        "n_rows_per_variant": int(len(sorted_ref_idx)),
    }


def split_inner_train_val_by_host(
    hosts: Sequence[str] | np.ndarray | pd.Series,
    labels: Sequence[int] | np.ndarray | pd.Series,
    *,
    seed: int = 42,
    n_inner_splits: int = 6,
    benign_id: int = BENIGN_CLASS_ID,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic StratifiedGroupKFold inner train/val split by host within outer train folds.

    Ensures zero host overlap between ``inner_train_idx`` and ``inner_val_idx`` while
    maximizing class coverage (requiring all outer-train classes in ``inner_train`` when
    possible, and picking the candidate split with the richest class coverage in ``inner_val``).
    """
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
    expected_attacks = {c for c in expected_classes if c != benign_id}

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
            (benign_id in va_classes or benign_id not in expected_classes)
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
            if (
                tr_has_all == 1
                and expected_classes.issubset(va_classes)
            ):
                break

    if best_pair is None:
        raise ValueError("StratifiedGroupKFold failed to produce a non-empty inner split.")

    tr_out, va_out = best_pair
    if set(host_arr[tr_out].tolist()) & set(host_arr[va_out].tolist()):
        raise AssertionError("Inner StratifiedGroupKFold leaked hosts between train and val.")
    return tr_out, va_out


# ---------------------------------------------------------------------------
# PyTorch Heads & EMA (R03, R04, R05)
# ---------------------------------------------------------------------------


class ModelEMA:
    """Exponential Moving Average shadow copy of trainable ``nn.Module`` weights."""

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float = 0.999,
        use_warmup: bool = True,
    ) -> None:
        if not (0.0 < float(decay) < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}.")
        self.decay = float(decay)
        self.use_warmup = bool(use_warmup)
        self.num_updates = 0
        self.module: nn.Module = copy.deepcopy(model)
        self.module.eval()
        self.module.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA parameters from ``model`` after an optimizer step."""
        self.num_updates += 1
        eff_decay = (
            min(self.decay, (1.0 + float(self.num_updates)) / (10.0 + float(self.num_updates)))
            if self.use_warmup
            else self.decay
        )
        one_minus = 1.0 - eff_decay
        for ema_p, live_p in zip(self.module.parameters(), model.parameters(), strict=True):
            ema_p.mul_(eff_decay).add_(live_p.detach().to(dtype=ema_p.dtype), alpha=one_minus)
        for ema_b, live_b in zip(self.module.buffers(), model.buffers(), strict=True):
            ema_b.copy_(live_b.detach())

    def clone_state_dict_cpu(self) -> dict[str, torch.Tensor]:
        """Return a detached CPU copy of the EMA module ``state_dict``."""
        return {k: v.detach().cpu().clone() for k, v in self.module.state_dict().items()}


class GateMLPHead(nn.Module):
    """2-layer MLP ``in_dim -> hidden_dim -> 1`` predicting binary ``is_attack`` logit (R03.1)."""

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.norm1 = nn.LayerNorm(self.hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(self.hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return 1-D binary attack logits of shape ``(B,)``."""
        h = self.drop(self.act(self.norm1(self.fc1(x))))
        return self.fc2(h).squeeze(-1)


class _ManifoldMLPClassifier(nn.Module):
    """2-layer MLP ``in_dim -> hidden_dim -> num_outputs`` supporting Manifold Mixup."""

    def __init__(
        self,
        in_dim: int,
        num_outputs: int,
        hidden_dim: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_outputs = int(num_outputs)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.norm1 = nn.LayerNorm(self.hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(self.hidden_dim, self.num_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute output logits of shape ``(B, num_outputs)``."""
        h = self.drop(self.act(self.norm1(self.fc1(x))))
        return self.fc2(h)

    def forward_with_mixup(
        self,
        x: torch.Tensor,
        targets_onehot: torch.Tensor,
        *,
        rng: np.random.Generator,
        prob: float = 0.3,
        alpha_min: float = 0.2,
        alpha_max: float = 0.8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with Manifold Mixup randomly applied at input or hidden layer."""
        mix_layer = int(rng.integers(0, 2))
        if mix_layer == 0:
            x_mix, t_mix, _ = manifold_mixup_embeddings(
                x,
                targets_onehot,
                rng=rng,
                prob=prob,
                alpha_min=alpha_min,
                alpha_max=alpha_max,
            )
            return self.forward(x_mix), t_mix

        h = self.act(self.norm1(self.fc1(x)))
        h_mix, t_mix, _ = manifold_mixup_embeddings(
            h,
            targets_onehot,
            rng=rng,
            prob=prob,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
        )
        return self.fc2(self.drop(h_mix)), t_mix


class AttackMLPHead(_ManifoldMLPClassifier):
    """2-layer MLP ``768 -> 256 -> 7`` for attack-only classification (R03.2)."""

    def __init__(
        self,
        in_dim: int = 768,
        num_attack_classes: int = 7,
        hidden_dim: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__(
            in_dim=in_dim,
            num_outputs=num_attack_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )


class AttackTransformerHead(nn.Module):
    """Optional 2-layer Transformer head over split feature sub-tokens ``(B, T, d) -> 7`` (R03.2)."""

    def __init__(
        self,
        in_dim: int = 768,
        num_attack_classes: int = 7,
        d_model: int = 256,
        n_tokens: int = 4,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_outputs = int(num_attack_classes)
        self.d_model = int(d_model)
        self.n_tokens = int(n_tokens)
        self.token_proj = nn.Linear(self.in_dim, self.n_tokens * self.d_model)
        self.token_norm = nn.LayerNorm(self.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=self.d_model * 2,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=int(n_layers),
            norm=nn.LayerNorm(self.d_model),
            enable_nested_tensor=False,
        )
        self.drop = nn.Dropout(float(dropout))
        self.fc_out = nn.Linear(self.d_model, self.num_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute attack-class logits of shape ``(B, num_attack_classes)``."""
        bsz = x.shape[0]
        tokens = self.token_proj(x).view(bsz, self.n_tokens, self.d_model)
        tokens = self.token_norm(tokens)
        enc = self.encoder(tokens)
        pooled = enc.mean(dim=1)
        return self.fc_out(self.drop(pooled))

    def forward_with_mixup(
        self,
        x: torch.Tensor,
        targets_onehot: torch.Tensor,
        *,
        rng: np.random.Generator,
        prob: float = 0.3,
        alpha_min: float = 0.2,
        alpha_max: float = 0.8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply Manifold Mixup on input embeddings before Transformer layers."""
        x_mix, t_mix, _ = manifold_mixup_embeddings(
            x,
            targets_onehot,
            rng=rng,
            prob=prob,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
        )
        return self.forward(x_mix), t_mix


class Control8MLPHead(_ManifoldMLPClassifier):
    """8-way ablation MLP ``768 -> 256 -> 8`` on frozen SecBERT embeddings (R04)."""

    def __init__(
        self,
        in_dim: int = 768,
        num_classes: int = 8,
        hidden_dim: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__(
            in_dim=in_dim,
            num_outputs=num_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )


class GatedConcatHead(nn.Module):
    """Gated-attention MLP head over ``[SecBERT_768 || MiniLM_384]`` (1152-d -> 8 classes, R04)."""

    def __init__(
        self,
        secbert_dim: int = 768,
        minilm_dim: int = 384,
        num_classes: int = 8,
        hidden_dim: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.secbert_dim = int(secbert_dim)
        self.minilm_dim = int(minilm_dim)
        self.in_dim = self.secbert_dim + self.minilm_dim
        self.hidden_dim = int(hidden_dim)
        self.num_outputs = int(num_classes)

        self.proj_secbert = nn.Sequential(
            nn.Linear(self.secbert_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.proj_minilm = nn.Sequential(
            nn.Linear(self.minilm_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.modality_gate = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        self.joint_residual = nn.Linear(self.in_dim, self.hidden_dim)
        self.fused_norm = nn.LayerNorm(self.hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(self.hidden_dim, self.num_outputs)

    def _fuse(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.in_dim:
            raise ValueError(
                f"Expected concatenated embedding shape (B, {self.in_dim}), got {tuple(x.shape)}."
            )
        x_sec = x[:, : self.secbert_dim]
        x_mini = x[:, self.secbert_dim :]
        h_sec = self.proj_secbert(x_sec)
        h_mini = self.proj_minilm(x_mini)
        gate = torch.sigmoid(self.modality_gate(torch.cat([h_sec, h_mini], dim=-1)))
        gated = gate * h_sec + (1.0 - gate) * h_mini
        fused = self.act(self.fused_norm(gated + self.joint_residual(x)))
        return fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute 8-class logits from concatenated ``[SecBERT || MiniLM]`` embeddings."""
        return self.classifier(self.drop(self._fuse(x)))

    def forward_with_mixup(
        self,
        x: torch.Tensor,
        targets_onehot: torch.Tensor,
        *,
        rng: np.random.Generator,
        prob: float = 0.3,
        alpha_min: float = 0.2,
        alpha_max: float = 0.8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with Manifold Mixup on either input 1152-d or fused 256-d hidden vector."""
        mix_layer = int(rng.integers(0, 2))
        if mix_layer == 0:
            x_mix, t_mix, _ = manifold_mixup_embeddings(
                x,
                targets_onehot,
                rng=rng,
                prob=prob,
                alpha_min=alpha_min,
                alpha_max=alpha_max,
            )
            return self.forward(x_mix), t_mix

        fused = self._fuse(x)
        f_mix, t_mix, _ = manifold_mixup_embeddings(
            fused,
            targets_onehot,
            rng=rng,
            prob=prob,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
        )
        return self.classifier(self.drop(f_mix)), t_mix


# ---------------------------------------------------------------------------
# Head Training & Prediction Loops (R03, R04, R05)
# ---------------------------------------------------------------------------


@dataclass
class HeadTrainResult:
    """Result bundle from training a single fold head with EMA and early stopping."""

    model: nn.Module
    best_state_dict: dict[str, torch.Tensor]
    epochs_trained: int
    best_epoch: int
    val_macro_f1_best: float
    epoch_history: list[dict[str, float]]


def _set_deterministic_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


@torch.no_grad()
def predict_gate_proba(
    model: nn.Module,
    embeddings: np.ndarray,
    *,
    batch_size: int = 2048,
    device: torch.device,
) -> np.ndarray:
    """Predict ``P_gate(attack) = sigmoid(logit)`` in float64 across ``embeddings``."""
    model.eval()
    n_rows = int(embeddings.shape[0])
    probs = np.empty(n_rows, dtype=np.float64)
    for start in range(0, n_rows, int(batch_size)):
        end = min(start + int(batch_size), n_rows)
        b_x = torch.from_numpy(np.asarray(embeddings[start:end], dtype=np.float32)).to(device)
        b_logits = model(b_x).to(dtype=torch.float64)
        probs[start:end] = torch.sigmoid(b_logits).detach().cpu().numpy()
    return probs


@torch.no_grad()
def predict_multiclass_proba(
    model: nn.Module,
    embeddings: np.ndarray,
    *,
    num_outputs: int,
    batch_size: int = 2048,
    device: torch.device,
) -> np.ndarray:
    """Predict ``softmax(logits)`` in float64 across ``embeddings``."""
    model.eval()
    n_rows = int(embeddings.shape[0])
    probs = np.empty((n_rows, int(num_outputs)), dtype=np.float64)
    for start in range(0, n_rows, int(batch_size)):
        end = min(start + int(batch_size), n_rows)
        b_x = torch.from_numpy(np.asarray(embeddings[start:end], dtype=np.float32)).to(device)
        b_logits = model(b_x).to(dtype=torch.float64)
        b_prob = torch.softmax(b_logits, dim=-1)
        probs[start:end] = b_prob.detach().cpu().numpy()
    return probs


def train_gate_head(
    train_emb: np.ndarray,
    train_is_attack: np.ndarray,
    val_emb: np.ndarray,
    val_is_attack: np.ndarray,
    *,
    in_dim: int = 768,
    hidden_dim: int = 256,
    dropout: float = 0.15,
    lr: float = 2e-4,
    weight_decay: float = 0.01,
    batch_size: int = 1024,
    max_epochs: int = 8,
    patience: int = 3,
    ema_decay: float = 0.999,
    seed: int = 42,
    device: torch.device,
) -> tuple[HeadTrainResult, float]:
    """Train binary ``GateMLPHead`` with ``pos_weight`` BCE, EMA (0.999), and early stopping."""
    _set_deterministic_seed(seed)
    model = GateMLPHead(in_dim=in_dim, hidden_dim=hidden_dim, dropout=dropout).to(device)
    ema = ModelEMA(model, decay=ema_decay, use_warmup=True)

    pos_weight_val = compute_gate_pos_weight(train_is_attack)
    pos_weight_t = torch.tensor(pos_weight_val, dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    x_train_cpu = np.asarray(train_emb, dtype=np.float32)
    y_train_cpu = np.asarray(train_is_attack, dtype=np.float32)
    y_val_int = np.asarray(val_is_attack, dtype=np.int64)
    val_present = sorted(int(v) for v in np.unique(y_val_int))

    n_train = int(x_train_cpu.shape[0])
    best_val_mf1 = -1.0
    best_epoch = 1
    epochs_trained = 0
    stale_epochs = 0
    best_state = ema.clone_state_dict_cpu()
    history: list[dict[str, float]] = []

    for epoch_num in range(1, int(max_epochs) + 1):
        model.train()
        rng = np.random.default_rng(int(seed) * 1009 + epoch_num * 37)
        perm = rng.permutation(n_train)
        loss_sum = 0.0

        for start in range(0, n_train, int(batch_size)):
            idx_b = perm[start : start + int(batch_size)]
            b_x = torch.from_numpy(x_train_cpu[idx_b]).to(device)
            b_y = torch.from_numpy(y_train_cpu[idx_b]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(b_x)
            loss = criterion(logits, b_y)
            loss.backward()
            optimizer.step()
            ema.update(model)
            loss_sum += float(loss.item()) * int(len(idx_b))

        train_loss = loss_sum / float(max(1, n_train))
        val_probs = predict_gate_proba(
            ema.module,
            val_emb,
            batch_size=max(int(batch_size), 2048),
            device=device,
        )
        val_preds = (val_probs >= 0.5).astype(np.int64)
        val_mf1 = float(
            f1_score(
                y_val_int,
                val_preds,
                labels=val_present,
                average="macro",
                zero_division=0,
            )
        )
        epochs_trained = epoch_num
        history.append(
            {
                "epoch": float(epoch_num),
                "train_loss": float(train_loss),
                "val_macro_f1": float(val_mf1),
            }
        )

        if val_mf1 > best_val_mf1 + 1e-12:
            best_val_mf1 = val_mf1
            best_epoch = epoch_num
            stale_epochs = 0
            best_state = ema.clone_state_dict_cpu()
        else:
            stale_epochs += 1
            if stale_epochs >= int(patience):
                break

    model.load_state_dict(best_state)
    model.eval()
    return (
        HeadTrainResult(
            model=model,
            best_state_dict=best_state,
            epochs_trained=epochs_trained,
            best_epoch=best_epoch,
            val_macro_f1_best=max(best_val_mf1, 0.0),
            epoch_history=history,
        ),
        pos_weight_val,
    )


def train_multiclass_head(
    model: nn.Module,
    train_emb: np.ndarray,
    train_y: np.ndarray,
    val_emb: np.ndarray,
    val_y: np.ndarray,
    *,
    num_classes: int,
    lr: float = 2e-4,
    weight_decay: float = 0.01,
    batch_size: int = 1024,
    max_epochs: int = 8,
    patience: int = 3,
    ema_decay: float = 0.999,
    use_sqrt_sampler: bool = False,
    use_manifold_mixup: bool = False,
    mixup_prob: float = 0.3,
    mixup_alpha_min: float = 0.2,
    mixup_alpha_max: float = 0.8,
    seed: int = 42,
    device: torch.device,
) -> HeadTrainResult:
    """Train a multiclass frozen-embedding head with Balanced Softmax, EMA, and optional Mixup/sqrt-sampling."""
    _set_deterministic_seed(seed)
    model = model.to(device)
    ema = ModelEMA(model, decay=ema_decay, use_warmup=True)

    y_train_int = np.asarray(train_y, dtype=np.int64)
    y_val_int = np.asarray(val_y, dtype=np.int64)
    x_train_cpu = np.asarray(train_emb, dtype=np.float32)
    n_train = int(x_train_cpu.shape[0])

    # Training subset class counts for Balanced Softmax (Ren et al.)
    class_counts = np.bincount(y_train_int, minlength=int(num_classes)).astype(np.float64)
    # Guard unseen classes in tiny synthetic splits with positive floor while preserving exact ratios
    safe_counts = np.where(class_counts > 0.0, class_counts, 1e-12)
    criterion = BalancedSoftmaxLoss(safe_counts).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )

    sample_weights_t: Optional[torch.Tensor] = None
    if use_sqrt_sampler:
        sqrt_w = compute_sqrt_sampling_weights(y_train_int, num_classes=int(num_classes))
        sample_weights_t = torch.from_numpy(sqrt_w).to(dtype=torch.double)

    val_present = sorted(int(v) for v in np.unique(y_val_int)) if len(y_val_int) > 0 else list(range(int(num_classes)))

    best_val_mf1 = -1.0
    best_epoch = 1
    epochs_trained = 0
    stale_epochs = 0
    best_state = ema.clone_state_dict_cpu()
    history: list[dict[str, float]] = []

    for epoch_num in range(1, int(max_epochs) + 1):
        model.train()
        epoch_seed = int(seed) * 1009 + epoch_num * 53
        rng = np.random.default_rng(epoch_seed)

        if sample_weights_t is not None:
            gen = torch.Generator()
            gen.manual_seed(epoch_seed)
            sampler = WeightedRandomSampler(
                weights=sample_weights_t,
                num_samples=n_train,
                replacement=True,
                generator=gen,
            )
            order = np.fromiter(iter(sampler), dtype=np.int64, count=n_train)
        else:
            order = rng.permutation(n_train)

        loss_sum = 0.0
        for start in range(0, n_train, int(batch_size)):
            idx_b = order[start : start + int(batch_size)]
            b_x = torch.from_numpy(x_train_cpu[idx_b]).to(device)
            b_y = torch.from_numpy(y_train_int[idx_b]).to(device=device, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            if use_manifold_mixup and hasattr(model, "forward_with_mixup"):
                b_onehot = F.one_hot(b_y, num_classes=int(num_classes)).to(dtype=b_x.dtype)
                logits, soft_targets = model.forward_with_mixup(  # type: ignore[operator]
                    b_x,
                    b_onehot,
                    rng=rng,
                    prob=float(mixup_prob),
                    alpha_min=float(mixup_alpha_min),
                    alpha_max=float(mixup_alpha_max),
                )
                loss = criterion(logits, soft_targets)
            else:
                logits = model(b_x)
                loss = criterion(logits, b_y)

            loss.backward()
            optimizer.step()
            ema.update(model)
            loss_sum += float(loss.item()) * int(len(idx_b))

        train_loss = loss_sum / float(max(1, n_train))
        if len(y_val_int) > 0:
            val_probs = predict_multiclass_proba(
                ema.module,
                val_emb,
                num_outputs=int(num_classes),
                batch_size=max(int(batch_size), 2048),
                device=device,
            )
            val_preds = np.argmax(val_probs, axis=-1)
            val_mf1 = float(
                f1_score(
                    y_val_int,
                    val_preds,
                    labels=val_present,
                    average="macro",
                    zero_division=0,
                )
            )
        else:
            val_mf1 = 0.0

        epochs_trained = epoch_num
        history.append(
            {
                "epoch": float(epoch_num),
                "train_loss": float(train_loss),
                "val_macro_f1": float(val_mf1),
            }
        )

        if val_mf1 > best_val_mf1 + 1e-12:
            best_val_mf1 = val_mf1
            best_epoch = epoch_num
            stale_epochs = 0
            best_state = ema.clone_state_dict_cpu()
        else:
            stale_epochs += 1
            if stale_epochs >= int(patience):
                break

    model.load_state_dict(best_state)
    model.eval()
    return HeadTrainResult(
        model=model,
        best_state_dict=best_state,
        epochs_trained=epochs_trained,
        best_epoch=best_epoch,
        val_macro_f1_best=max(best_val_mf1, 0.0),
        epoch_history=history,
    )


def train_cascade_fold(
    *,
    secbert_emb: np.ndarray,
    minilm_emb: Optional[np.ndarray],
    labels: np.ndarray,
    hosts: np.ndarray,
    folds: np.ndarray,
    fold_idx: int,
    num_classes: int = 8,
    benign_id: int = BENIGN_CLASS_ID,
    hyperparams: Optional[Mapping[str, Any]] = None,
    device: Optional[torch.device] = None,
) -> dict[str, Any]:
    """Train all enabled T23 variants for a single outer fold ``fold_idx`` strictly on ``folds != fold_idx``.

    Returns holdout OOF DataFrames and per-variant training metadata/history.
    """
    hp = dict(DEFAULT_CASCADE_HYPERPARAMETERS)
    if hyperparams:
        hp.update(hyperparams)

    resolved_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(hp["seed"])
    max_epochs = int(hp["max_epochs"])
    patience = int(hp["patience"])
    batch_size = int(hp["batch_size"])
    lr_mlp = float(hp["lr_mlp"])
    lr_transformer = float(hp["lr_transformer"])
    weight_decay = float(hp["weight_decay"])
    hidden_dim = int(hp["hidden_dim"])
    dropout = float(hp["dropout"])
    ema_decay = float(hp["ema_decay"])
    mixup_prob = float(hp["mixup_prob"])
    mixup_alpha_min = float(hp["mixup_alpha_min"])
    mixup_alpha_max = float(hp["mixup_alpha_max"])
    attack_head_type = str(hp.get("attack_head_type", "mlp")).strip().lower()
    inner_val_splits = int(hp.get("inner_val_splits", 6))

    n_total = int(len(labels))
    orig_idx = np.arange(n_total, dtype=np.int64)
    train_mask = folds != int(fold_idx)
    holdout_mask = folds == int(fold_idx)
    if not np.any(train_mask) or not np.any(holdout_mask):
        raise ValueError(f"Empty outer train or holdout split for fold={fold_idx}.")

    outer_train_indices = orig_idx[train_mask]
    holdout_indices = orig_idx[holdout_mask]

    outer_train_hosts = hosts[outer_train_indices]
    outer_train_y = labels[outer_train_indices]
    holdout_y = labels[holdout_indices]

    # Verify strict outer host isolation
    if set(outer_train_hosts.tolist()) & set(hosts[holdout_indices].tolist()):
        raise ValueError(f"Outer host leakage detected between train and holdout on fold {fold_idx}.")

    inner_tr_rel, inner_va_rel = split_inner_train_val_by_host(
        outer_train_hosts,
        outer_train_y,
        seed=seed + int(fold_idx),
        n_inner_splits=inner_val_splits,
        benign_id=benign_id,
    )
    inner_tr_idx = outer_train_indices[inner_tr_rel]
    inner_va_idx = outer_train_indices[inner_va_rel]

    sec_dim = int(secbert_emb.shape[1])
    x_tr_sec = secbert_emb[inner_tr_idx]
    y_tr = labels[inner_tr_idx]
    x_va_sec = secbert_emb[inner_va_idx]
    y_va = labels[inner_va_idx]
    x_ho_sec = secbert_emb[holdout_indices]

    attack_class_ids = [c for c in range(int(num_classes)) if c != int(benign_id)]
    num_attack_classes = len(attack_class_ids)
    global_to_attack_local = np.full(int(num_classes), -1, dtype=np.int64)
    for local_i, global_c in enumerate(attack_class_ids):
        global_to_attack_local[global_c] = local_i

    oof_frames: dict[str, pd.DataFrame] = {}
    fold_history: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Variant 1: `cascade` (Gate MLP + Attack-only Head -> Soft Combine)
    # ------------------------------------------------------------------
    tr_is_attack = (y_tr != int(benign_id)).astype(np.int64)
    va_is_attack = (y_va != int(benign_id)).astype(np.int64)

    gate_res, pos_weight_val = train_gate_head(
        x_tr_sec,
        tr_is_attack,
        x_va_sec,
        va_is_attack,
        in_dim=sec_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        lr=lr_mlp,
        weight_decay=weight_decay,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        ema_decay=ema_decay,
        seed=seed,
        device=resolved_device,
    )

    tr_atk_mask = y_tr != int(benign_id)
    va_atk_mask = y_va != int(benign_id)
    if not np.any(tr_atk_mask):
        raise ValueError(f"Fold {fold_idx} inner_train contains zero attack rows.")

    x_tr_atk = x_tr_sec[tr_atk_mask]
    y_tr_atk = global_to_attack_local[y_tr[tr_atk_mask]]
    x_va_atk = x_va_sec[va_atk_mask] if np.any(va_atk_mask) else x_tr_atk[:1]
    y_va_atk = (
        global_to_attack_local[y_va[va_atk_mask]]
        if np.any(va_atk_mask)
        else y_tr_atk[:1]
    )

    _set_deterministic_seed(seed)
    if attack_head_type == "transformer":
        attack_model: nn.Module = AttackTransformerHead(
            in_dim=sec_dim,
            num_attack_classes=num_attack_classes,
            d_model=hidden_dim,
            dropout=dropout,
        )
        attack_lr = lr_transformer
    else:
        attack_model = AttackMLPHead(
            in_dim=sec_dim,
            num_attack_classes=num_attack_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        attack_lr = lr_mlp

    attack_res = train_multiclass_head(
        attack_model,
        x_tr_atk,
        y_tr_atk,
        x_va_atk,
        y_va_atk,
        num_classes=num_attack_classes,
        lr=attack_lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        ema_decay=ema_decay,
        use_sqrt_sampler=True,
        use_manifold_mixup=True,
        mixup_prob=mixup_prob,
        mixup_alpha_min=mixup_alpha_min,
        mixup_alpha_max=mixup_alpha_max,
        seed=seed,
        device=resolved_device,
    )

    # Evaluate soft-combined cascade on inner_val and holdout
    va_gate_p = predict_gate_proba(gate_res.model, x_va_sec, device=resolved_device)
    va_atk_p = predict_multiclass_proba(
        attack_res.model,
        x_va_sec,
        num_outputs=num_attack_classes,
        device=resolved_device,
    )
    va_cascade_proba = np.asarray(
        combine_soft_cascade_probas(va_gate_p, va_atk_p, benign_id=benign_id),
        dtype=np.float64,
    )
    va_present = sorted(int(v) for v in np.unique(y_va))
    va_cascade_mf1 = float(
        f1_score(
            y_va,
            np.argmax(va_cascade_proba, axis=-1),
            labels=va_present,
            average="macro",
            zero_division=0,
        )
    )

    ho_gate_p = predict_gate_proba(gate_res.model, x_ho_sec, device=resolved_device)
    ho_atk_p = predict_multiclass_proba(
        attack_res.model,
        x_ho_sec,
        num_outputs=num_attack_classes,
        device=resolved_device,
    )
    ho_cascade_proba = np.asarray(
        combine_soft_cascade_probas(ho_gate_p, ho_atk_p, benign_id=benign_id),
        dtype=np.float64,
    )
    oof_frames["cascade"] = _build_variant_oof_frame(
        variant="cascade",
        fold_idx=fold_idx,
        holdout_idx=holdout_indices,
        holdout_y=holdout_y,
        proba_matrix=ho_cascade_proba,
    )
    fold_history["cascade"] = {
        "epochs_trained": int(max(gate_res.epochs_trained, attack_res.epochs_trained)),
        "best_epoch": int(attack_res.best_epoch),
        "val_macro_f1_best": float(va_cascade_mf1),
        "gate_epochs_trained": int(gate_res.epochs_trained),
        "gate_best_epoch": int(gate_res.best_epoch),
        "gate_val_macro_f1_best": float(gate_res.val_macro_f1_best),
        "gate_pos_weight": float(pos_weight_val),
        "attack_epochs_trained": int(attack_res.epochs_trained),
        "attack_best_epoch": int(attack_res.best_epoch),
        "attack_val_macro_f1_best": float(attack_res.val_macro_f1_best),
        "n_inner_train": int(len(inner_tr_idx)),
        "n_inner_train_attack": int(len(x_tr_atk)),
        "n_inner_val": int(len(inner_va_idx)),
    }

    # ------------------------------------------------------------------
    # Variant 2: `control8` (8-way head on 768-d, Balanced Softmax + EMA)
    # ------------------------------------------------------------------
    _set_deterministic_seed(seed)
    control_model = Control8MLPHead(
        in_dim=sec_dim,
        num_classes=int(num_classes),
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
    control_res = train_multiclass_head(
        control_model,
        x_tr_sec,
        y_tr,
        x_va_sec,
        y_va,
        num_classes=int(num_classes),
        lr=lr_mlp,
        weight_decay=weight_decay,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        ema_decay=ema_decay,
        use_sqrt_sampler=False,
        use_manifold_mixup=False,
        seed=seed,
        device=resolved_device,
    )
    ho_control_proba = predict_multiclass_proba(
        control_res.model,
        x_ho_sec,
        num_outputs=int(num_classes),
        device=resolved_device,
    )
    oof_frames["control8"] = _build_variant_oof_frame(
        variant="control8",
        fold_idx=fold_idx,
        holdout_idx=holdout_indices,
        holdout_y=holdout_y,
        proba_matrix=ho_control_proba,
    )
    fold_history["control8"] = {
        "epochs_trained": int(control_res.epochs_trained),
        "best_epoch": int(control_res.best_epoch),
        "val_macro_f1_best": float(control_res.val_macro_f1_best),
        "n_inner_train": int(len(inner_tr_idx)),
        "n_inner_val": int(len(inner_va_idx)),
    }

    # ------------------------------------------------------------------
    # Variant 3: `concat_head` ([SecBERT_768 || MiniLM_384], when available)
    # ------------------------------------------------------------------
    if minilm_emb is not None:
        mini_dim = int(minilm_emb.shape[1])
        x_tr_cat = np.concatenate([x_tr_sec, minilm_emb[inner_tr_idx]], axis=1)
        x_va_cat = np.concatenate([x_va_sec, minilm_emb[inner_va_idx]], axis=1)
        x_ho_cat = np.concatenate([x_ho_sec, minilm_emb[holdout_indices]], axis=1)

        _set_deterministic_seed(seed)
        concat_model = GatedConcatHead(
            secbert_dim=sec_dim,
            minilm_dim=mini_dim,
            num_classes=int(num_classes),
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        concat_res = train_multiclass_head(
            concat_model,
            x_tr_cat,
            y_tr,
            x_va_cat,
            y_va,
            num_classes=int(num_classes),
            lr=lr_mlp,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            ema_decay=ema_decay,
            use_sqrt_sampler=False,
            use_manifold_mixup=True,
            mixup_prob=mixup_prob,
            mixup_alpha_min=mixup_alpha_min,
            mixup_alpha_max=mixup_alpha_max,
            seed=seed,
            device=resolved_device,
        )
        ho_concat_proba = predict_multiclass_proba(
            concat_res.model,
            x_ho_cat,
            num_outputs=int(num_classes),
            device=resolved_device,
        )
        oof_frames["concat_head"] = _build_variant_oof_frame(
            variant="concat_head",
            fold_idx=fold_idx,
            holdout_idx=holdout_indices,
            holdout_y=holdout_y,
            proba_matrix=ho_concat_proba,
        )
        fold_history["concat_head"] = {
            "epochs_trained": int(concat_res.epochs_trained),
            "best_epoch": int(concat_res.best_epoch),
            "val_macro_f1_best": float(concat_res.val_macro_f1_best),
            "n_inner_train": int(len(inner_tr_idx)),
            "n_inner_val": int(len(inner_va_idx)),
        }

    return {
        "oof_frames": oof_frames,
        "fold_history": fold_history,
    }


def _build_variant_oof_frame(
    *,
    variant: str,
    fold_idx: int,
    holdout_idx: np.ndarray,
    holdout_y: np.ndarray,
    proba_matrix: np.ndarray,
) -> pd.DataFrame:
    proba_f64 = np.asarray(proba_matrix, dtype=np.float64)
    proba_f64 = np.maximum(proba_f64, 0.0)
    denom = np.sum(proba_f64, axis=-1, keepdims=True)
    proba_norm = np.divide(proba_f64, np.maximum(denom, 1e-15))
    y_pred = np.argmax(proba_norm, axis=-1).astype(np.int64)
    n_rows = int(len(holdout_y))
    return pd.DataFrame(
        {
            "variant": [str(variant)] * n_rows,
            "k": np.ones(n_rows, dtype=np.int64),
            "fold": np.full(n_rows, int(fold_idx), dtype=np.int64),
            "idx": holdout_idx.astype(np.int64),
            "y_true": holdout_y.astype(np.int64),
            "y_pred": y_pred,
            "proba": [row.astype(np.float64).tolist() for row in proba_norm],
        }
    )


# ---------------------------------------------------------------------------
# Metrics & ML_RUN_REPORT.md Aggregation (R06)
# ---------------------------------------------------------------------------


def compute_attack_only_macro_f1(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    *,
    attack_class_ids: Sequence[int] = ATTACK_CLASS_IDS,
) -> float:
    """Compute 7-class attack-only macro-F1 excluding the benign class (apple-to-apple with T19)."""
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


def compute_cascade_oof_metrics(
    oof_df: pd.DataFrame,
    *,
    label2id: Mapping[str, int],
    hyperparameters: Optional[Mapping[str, Any]] = None,
    training_history: Optional[Mapping[str, Mapping[int | str, Mapping[str, Any]]]] = None,
    timings_sec: Optional[Mapping[str, Any]] = None,
    split_summary: Optional[Mapping[str, Any]] = None,
    minilm_available: bool = False,
    taus: Sequence[float] = DEFAULT_LOGIT_ADJUSTMENT_TAUS,
) -> dict[str, Any]:
    """Assemble ``oof_metrics.json`` across executed and skipped T23 variants (R06)."""
    required_cols = ("variant", "k", "fold", "idx", "y_true", "y_pred", "proba")
    missing = [c for c in required_cols if c not in oof_df.columns]
    if missing:
        raise ValueError(f"Cascade OOF DataFrame missing required column(s): {missing}")

    norm_label2id = {str(lbl): int(idx) for lbl, idx in label2id.items()}
    id2label = {int(idx): str(lbl) for lbl, idx in norm_label2id.items()}
    sorted_label_ids = sorted(id2label.keys())
    benign_id = norm_label2id.get("benign", max(sorted_label_ids) if sorted_label_ids else BENIGN_CLASS_ID)
    attack_ids = [cid for cid in sorted_label_ids if cid != benign_id]

    observed_variants = [str(v) for v in pd.unique(oof_df["variant"])] if len(oof_df) > 0 else []
    variant_status: dict[str, str] = {}
    for v_name in SUPPORTED_VARIANTS:
        if v_name in observed_variants:
            variant_status[v_name] = "COMPLETED"
        elif v_name == "concat_head" and not minilm_available:
            variant_status[v_name] = MINILM_SKIPPED_REASON
        else:
            variant_status[v_name] = "SKIPPED"
    for extra_v in observed_variants:
        variant_status.setdefault(extra_v, "COMPLETED")

    variants_out: dict[str, Any] = {}
    for v_name in observed_variants:
        sub = oof_df[oof_df["variant"] == v_name]
        y_true_all = sub["y_true"].to_numpy(dtype=np.int64)
        y_pred_all = sub["y_pred"].to_numpy(dtype=np.int64)
        folds_all = sub["fold"].to_numpy(dtype=np.int64)
        proba_mat = np.vstack([np.asarray(r, dtype=np.float64) for r in sub["proba"].to_list()])

        v_hist = dict((training_history or {}).get(v_name) or {})
        per_fold_out: dict[str, dict[str, Any]] = {}
        for fold_val in sorted(int(f) for f in np.unique(folds_all)):
            f_str = str(fold_val)
            f_mask = folds_all == fold_val
            yt_f = y_true_all[f_mask]
            yp_f = y_pred_all[f_mask]
            present_all = sorted(int(c) for c in np.unique(yt_f))
            present_atk = [c for c in present_all if c != benign_id]
            fold_entry: dict[str, Any] = {
                "macro_f1": float(
                    f1_score(yt_f, yp_f, labels=present_all, average="macro", zero_division=0)
                ),
                "weighted_f1": float(f1_score(yt_f, yp_f, average="weighted", zero_division=0)),
                "accuracy": float(accuracy_score(yt_f, yp_f)),
                "attack_only_7class_macro_f1": (
                    compute_attack_only_macro_f1(yt_f, yp_f, attack_class_ids=present_atk)
                    if present_atk
                    else 0.0
                ),
                "n": int(yt_f.shape[0]),
                "n_attack": int(np.sum(yt_f != benign_id)),
            }
            f_hist = dict(v_hist.get(fold_val) or v_hist.get(f_str) or {})
            if f_hist:
                fold_entry.update(f_hist)
            per_fold_out[f_str] = fold_entry

        pooled_macro = float(
            f1_score(y_true_all, y_pred_all, labels=sorted_label_ids, average="macro", zero_division=0)
        )
        pooled_weighted = float(
            f1_score(y_true_all, y_pred_all, average="weighted", zero_division=0)
        )
        pooled_acc = float(accuracy_score(y_true_all, y_pred_all))
        pooled_atk_macro = compute_attack_only_macro_f1(
            y_true_all,
            y_pred_all,
            attack_class_ids=attack_ids,
        )

        # Conditional attack-subset 7-way argmax diagnostic on true attack events
        true_atk_mask = y_true_all != benign_id
        if np.any(true_atk_mask) and attack_ids:
            atk_probs_only = proba_mat[true_atk_mask][:, attack_ids]
            cond_pred_ids = np.asarray(attack_ids, dtype=np.int64)[np.argmax(atk_probs_only, axis=-1)]
            cond_atk_mf1 = compute_attack_only_macro_f1(
                y_true_all[true_atk_mask],
                cond_pred_ids,
                attack_class_ids=attack_ids,
            )
        else:
            cond_atk_mf1 = 0.0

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

        la_raw = evaluate_logit_adjustment(
            y_true_all,
            proba_mat,
            taus=taus,
            scores_are_probs=True,
        )
        # Also record attack-only 7-class macro-F1 across the tau sweep
        n_cls = proba_mat.shape[1]
        counts = np.bincount(y_true_all, minlength=n_cls).astype(np.float64)
        priors = counts / float(max(1, len(y_true_all)))
        base_log_probs = np.log(np.clip(proba_mat, 1e-12, 1.0))
        attack_tau_sweep: dict[str, float] = {}
        for tau_val in taus:
            tau_f = float(tau_val)
            adj_scores = apply_logit_adjustment(base_log_probs, priors, tau_f)
            yp_tau = np.argmax(adj_scores, axis=-1)
            attack_tau_sweep[str(tau_f)] = compute_attack_only_macro_f1(
                y_true_all,
                yp_tau,
                attack_class_ids=attack_ids,
            )

        variants_out[v_name] = {
            "status": "COMPLETED",
            "pooled": {
                "macro_f1": pooled_macro,
                "weighted_f1": pooled_weighted,
                "accuracy": pooled_acc,
                "attack_only_7class_macro_f1": pooled_atk_macro,
                "conditional_attack_subset_7class_macro_f1": cond_atk_mf1,
                "n": int(len(y_true_all)),
                "n_attack": int(np.sum(true_atk_mask)),
            },
            "attack_only_7class_macro_f1": pooled_atk_macro,
            "per_fold": per_fold_out,
            "per_class": per_class_out,
            "logit_adjust": {
                "best_tau": float(la_raw["best_tau"]),
                "best_macro_f1": float(la_raw["best_macro_f1"]),
                "sweep": {str(k_t): float(v_f) for k_t, v_f in la_raw["per_tau"].items()},
                "attack_only_7class_sweep": attack_tau_sweep,
            },
            "deltas_vs_reference": {
                "vs_T19_K1_pooled_macro_f1": round(
                    pooled_macro - REFERENCE_METRICS["T19_K1_pooled_macro_f1"], 6
                ),
                "vs_T19_K1_attack_only_7class_macro_f1": round(
                    pooled_atk_macro - REFERENCE_METRICS["T19_K1_attack_only_7class_macro_f1"], 6
                ),
                "vs_T19_K7_attack_only_7class_macro_f1": round(
                    pooled_atk_macro - REFERENCE_METRICS["T19_K7_attack_only_7class_macro_f1"], 6
                ),
                "vs_T18_v6_pooled_macro_f1": round(
                    pooled_macro - REFERENCE_METRICS["T18_v6_pooled_macro_f1"], 6
                ),
            },
        }

    if "concat_head" not in variants_out:
        variants_out["concat_head"] = {
            "status": variant_status["concat_head"],
        }

    resolved_hp = dict(DEFAULT_CASCADE_HYPERPARAMETERS)
    if hyperparameters:
        resolved_hp.update(hyperparameters)

    return {
        "task": "T23_cascade_secbert",
        "primary_variant": "cascade",
        "primary_metric": "pooled.macro_f1",
        "variant_status": variant_status,
        "variants": variants_out,
        "reference_metrics": dict(REFERENCE_METRICS),
        "hyperparameters": resolved_hp,
        "timings_sec": dict(timings_sec or {}),
        "split_summary": dict(split_summary or {}),
        "minilm_assets_mounted": bool(minilm_available),
        "label2id": norm_label2id,
    }


def render_t23_ml_run_report(
    metrics: Mapping[str, Any],
    *,
    kernel_id: str = "mainz24/soc-agent-cascade-secbert-all-folds",
    dataset_path: str = "/kaggle/input/soc-dsl-parquet/tactics_v1.parquet",
    device_summary: str = "cuda",
) -> str:
    """Render ``ML_RUN_REPORT.md`` following T19 conventions (R06)."""
    variant_status = dict(metrics.get("variant_status") or {})
    variants = dict(metrics.get("variants") or {})
    refs = dict(metrics.get("reference_metrics") or REFERENCE_METRICS)
    hp = dict(metrics.get("hyperparameters") or {})
    timings = dict(metrics.get("timings_sec") or {})
    split_info = dict(metrics.get("split_summary") or {})

    lines: list[str] = [
        "# ML Run Report: T23 Soft Two-Stage Cascade + Frozen-Embedding Heads",
        "",
        f"- **Kernel ID:** `{kernel_id}`",
        f"- **Dataset:** `{dataset_path}` (`n_rows={split_info.get('n_rows', 'n/a')}`, "
        f"`n_hosts={split_info.get('n_hosts', 'n/a')}`, `n_folds={split_info.get('n_folds', 3)}`)",
        f"- **Compute / Device:** `{device_summary}`",
        f"- **Frozen Fold Encoder:** `{hp.get('encoder_repo_id', 'Mainz24/secbert-soc-tactic')}@fold-{{0,1,2}}`",
        f"- **MiniLM Assets Mounted:** `{bool(metrics.get('minilm_assets_mounted', False))}`",
        f"- **`concat_head` Status:** `{variant_status.get('concat_head', MINILM_SKIPPED_REASON)}`",
        f"- **Total Wall Time:** `{float(timings.get('total_wall_sec', 0.0)):.2f}s`",
        "",
        "---",
        "",
        "## 1. Pooled OOF Summary vs Reference Baselines",
        "",
        "| Model / Variant | Pooled Macro-F1 (8-cls) | Attack-Only Macro-F1 (7-cls) | Weighted-F1 | Accuracy | Best Logit-Adj Macro-F1 (`tau`) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Reference: `T18 v6 (SecBERT E2E)` | `{refs.get('T18_v6_pooled_macro_f1', 0.21480):.5f}` | `n/a` | `n/a` | `n/a` | `n/a` |",
        f"| Reference: `T19 K=1 (Single-event)` | `{refs.get('T19_K1_pooled_macro_f1', 0.23461):.5f}` | "
        f"`{refs.get('T19_K1_attack_only_7class_macro_f1', 0.15932):.5f}` | `n/a` | "
        f"`{refs.get('T19_K1_pooled_accuracy', 0.46608):.5f}` | `n/a` |",
        f"| Reference: `T19 K=7 (Window-7)` | `n/a` | `{refs.get('T19_K7_attack_only_7class_macro_f1', 0.17563):.5f}` | `n/a` | `n/a` | `n/a` |",
    ]

    for v_name in SUPPORTED_VARIANTS:
        v_body = dict(variants.get(v_name) or {})
        if v_body.get("status") != "COMPLETED":
            status_txt = str(v_body.get("status") or variant_status.get(v_name) or "SKIPPED")
            lines.append(f"| **`{v_name}`** | `{status_txt}` | `-` | `-` | `-` | `-` |")
            continue
        pooled = dict(v_body.get("pooled") or {})
        la = dict(v_body.get("logit_adjust") or {})
        lines.append(
            f"| **`{v_name}`** | **`{float(pooled.get('macro_f1', 0.0)):.5f}`** | "
            f"**`{float(pooled.get('attack_only_7class_macro_f1', 0.0)):.5f}`** | "
            f"`{float(pooled.get('weighted_f1', 0.0)):.5f}` | "
            f"`{float(pooled.get('accuracy', 0.0)):.5f}` | "
            f"`{float(la.get('best_macro_f1', 0.0)):.5f}` (`tau={la.get('best_tau', 0.0)}`) |"
        )

    lines.extend(["", "## 2. Per-Fold Breakdown", ""])
    for v_name in SUPPORTED_VARIANTS:
        v_body = dict(variants.get(v_name) or {})
        lines.append(f"### Variant: `{v_name}`")
        if v_body.get("status") != "COMPLETED":
            lines.append(f"- `{v_name}: {v_body.get('status', MINILM_SKIPPED_REASON)}`")
            lines.append("")
            continue
        lines.extend(
            [
                "| Fold | `n` | `n_attack` | Macro-F1 | Attack-Only 7-cls Macro-F1 | Weighted-F1 | Accuracy | Best Epoch / Trained | Inner Val Macro-F1 |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        per_fold = dict(v_body.get("per_fold") or {})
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
        lines.append("")

    lines.extend(["## 3. Per-Class Pooled Metrics", ""])
    for v_name in SUPPORTED_VARIANTS:
        v_body = dict(variants.get(v_name) or {})
        if v_body.get("status") != "COMPLETED":
            continue
        lines.extend(
            [
                f"### Variant: `{v_name}`",
                "| Class | Precision | Recall | F1 | Support |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        per_cls = dict(v_body.get("per_class") or {})
        for cls_name, cb in per_cls.items():
            lines.append(
                f"| `{cls_name}` | `{float(cb.get('precision', 0.0)):.5f}` | "
                f"`{float(cb.get('recall', 0.0)):.5f}` | "
                f"`{float(cb.get('f1', 0.0)):.5f}` | {int(cb.get('support', 0))} |"
            )
        lines.append("")

    lines.extend(["## 4. Logit-Adjustment Tau Sweep", ""])
    lines.append("| Variant | " + " | ".join(f"`tau={t}`" for t in DEFAULT_LOGIT_ADJUSTMENT_TAUS) + " |")
    lines.append("|---|" + "|".join("---:" for _ in DEFAULT_LOGIT_ADJUSTMENT_TAUS) + "|")
    for v_name in SUPPORTED_VARIANTS:
        v_body = dict(variants.get(v_name) or {})
        if v_body.get("status") != "COMPLETED":
            continue
        sweep = dict((v_body.get("logit_adjust") or {}).get("sweep") or {})
        cells = [f"`{float(sweep.get(str(float(t)), 0.0)):.5f}`" for t in DEFAULT_LOGIT_ADJUSTMENT_TAUS]
        lines.append(f"| `{v_name}` (8-cls) | " + " | ".join(cells) + " |")
        atk_sweep = dict((v_body.get("logit_adjust") or {}).get("attack_only_7class_sweep") or {})
        atk_cells = [f"`{float(atk_sweep.get(str(float(t)), 0.0)):.5f}`" for t in DEFAULT_LOGIT_ADJUSTMENT_TAUS]
        lines.append(f"| `{v_name}` (7-cls atk) | " + " | ".join(atk_cells) + " |")

    lines.extend(
        [
            "",
            "## 5. Hyperparameters & Phase Timings",
            "",
            "### Hyperparameters",
            "```json",
            pd.Series(hp).to_json(indent=2) if False else _pretty_json(hp),
            "```",
            "",
            "### Timings (seconds)",
            "```json",
            _pretty_json(timings),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _pretty_json(obj: Mapping[str, Any]) -> str:
    import json

    return json.dumps(dict(obj), indent=2, sort_keys=True)
