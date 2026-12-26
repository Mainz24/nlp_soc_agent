"""Unit tests for T24 SecureBERT 2.0 (ModernBERT) LoRA kernel & pure-logic module (R01-R10).

Zero-network: no HF downloads, no Kaggle pushes, no Vertex calls, no GPU required.
"""

from __future__ import annotations

import importlib.util
import json
import math
import py_compile
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from soc_agent.modeling import (
    CANONICAL_8CLASS_LABEL2ID,
    DEFAULT_SECUREBERT2_LORA_HYPERPARAMETERS,
    DEFAULT_TAU_GRID,
    BalancedSoftmaxLoss,
    apply_tau_logit_adjustment,
    assemble_lora_config,
    balanced_softmax_loss,
    build_idx_to_fold_map,
    build_oof_predictions_frame,
    compute_attack_only_macro_f1,
    compute_class_priors,
    compute_securebert2_oof_metrics,
    discover_classifier_modules_to_save,
    discover_lora_target_modules,
    evaluate_tau_sweep,
    lora_config_to_dict,
    render_t24_ml_run_report,
    split_inner_train_val_by_host,
    validate_host_fold_split,
    verify_fold_alignment,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNEL_DIR = REPO_ROOT / "outputs" / "kaggle" / "securebert2-lora-all-folds"
KERNEL_MAIN = KERNEL_DIR / "main.py"
KERNEL_META = KERNEL_DIR / "kernel-metadata.json"
IMPL_REPORT = REPO_ROOT / "T24_IMPL_REPORT.md"


def _load_kernel_module() -> Any:
    spec = importlib.util.spec_from_file_location("t24_kernel_main_under_test", KERNEL_MAIN)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_modernbert_classifier(num_labels: int = 8) -> nn.Module:
    from transformers import ModernBertConfig, ModernBertForSequenceClassification

    cfg = ModernBertConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=48,
        num_labels=num_labels,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        cls_token_id=1,
        sep_token_id=2,
        reference_compile=False,
    )
    return ModernBertForSequenceClassification(cfg)


def _make_synthetic_dataset_df(
    n_hosts_per_fold: int = 4,
    rows_per_host: int = 16,
    num_classes: int = 8,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    base_ts = pd.Timestamp("2026-01-01T00:00:00Z")
    idx = 0
    for fold in range(3):
        for h_i in range(n_hosts_per_fold):
            host = f"f{fold}_host{h_i:02d}"
            for r_i in range(rows_per_host):
                rows.append(
                    {
                        "text": f"host={host} event={r_i}",
                        "label_id": (fold + h_i + r_i) % num_classes,
                        "host": host,
                        "ts": base_ts + pd.Timedelta(seconds=idx),
                        "fold": fold,
                    }
                )
                idx += 1
    df = pd.DataFrame(rows)
    df["_orig_idx"] = np.arange(len(df), dtype=np.int64)
    return df


# ---------------------------------------------------------------------------
# R02 / R09 — LoRA Target Discovery & Config Assembly
# ---------------------------------------------------------------------------


class TestLoraConfigAssembly:
    def test_discover_and_assemble_modernbert_lora_config(self) -> None:
        model = _make_tiny_modernbert_classifier(num_labels=8)
        targets = discover_lora_target_modules(model)
        assert sorted(targets) == ["attn.Wo", "attn.Wqkv", "mlp.Wi", "mlp.Wo"]

        save_mods = discover_classifier_modules_to_save(model, num_labels=8)
        assert save_mods == ["classifier"]

        cfg = assemble_lora_config(model, require_peft=False)
        cfg_dict = lora_config_to_dict(cfg)
        assert cfg_dict == {
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "target_modules": ["attn.Wo", "attn.Wqkv", "mlp.Wi", "mlp.Wo"],
            "modules_to_save": ["classifier"],
            "bias": "none",
            "task_type": "SEQ_CLS",
        }

    def test_assemble_lora_config_explicit_and_validation(self) -> None:
        cfg = assemble_lora_config(
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["attn.Wqkv", "attn.Wo"],
            modules_to_save=["classifier"],
            require_peft=False,
        )
        d = lora_config_to_dict(cfg)
        assert d["r"] == 8
        assert d["lora_alpha"] == 16
        assert d["lora_dropout"] == pytest.approx(0.1)
        assert d["target_modules"] == ["attn.Wo", "attn.Wqkv"]
        assert d["modules_to_save"] == ["classifier"]

        with pytest.raises(ValueError, match="rank r"):
            assemble_lora_config(r=0, target_modules=["attn.Wqkv"])
        with pytest.raises(ValueError, match="lora_alpha"):
            assemble_lora_config(lora_alpha=-1, target_modules=["attn.Wqkv"])
        with pytest.raises(ValueError, match="lora_dropout"):
            assemble_lora_config(lora_dropout=1.0, target_modules=["attn.Wqkv"])
        with pytest.raises(ValueError, match="disjoint"):
            assemble_lora_config(
                target_modules=["classifier"],
                modules_to_save=["classifier"],
            )
        with pytest.raises(ValueError, match="Either model or explicit target_modules"):
            assemble_lora_config()

    def test_default_hyperparameters_match_spec(self) -> None:
        hp = DEFAULT_SECUREBERT2_LORA_HYPERPARAMETERS
        assert hp["model_id"] == "cisco-ai/SecureBERT2.0-base"
        assert hp["num_labels"] == 8
        assert hp["problem_type"] == "single_label_classification"
        assert hp["max_length"] == 128
        assert hp["lora_r"] == 16
        assert hp["lora_alpha"] == 32
        assert hp["lora_dropout"] == 0.05
        assert hp["seed"] == 42
        assert hp["lr"] == 1e-4
        assert hp["weight_decay"] == 0.01
        assert hp["warmup_ratio"] == 0.10
        assert hp["max_epochs"] == 3
        assert hp["patience"] == 1
        assert hp["max_wall_hours"] == 1.5
        assert hp["tau_grid"] == [0.0, 0.25, 0.5, 0.75, 1.0]
        assert CANONICAL_8CLASS_LABEL2ID == {
            "execution": 0,
            "persistence": 1,
            "privilege-escalation": 2,
            "defense-evasion": 3,
            "credential-access": 4,
            "discovery": 5,
            "lateral-movement": 6,
            "benign": 7,
        }


# ---------------------------------------------------------------------------
# R04 / R09 — Balanced Softmax Loss vs Hand-Computed Case
# ---------------------------------------------------------------------------


class TestBalancedSoftmaxLoss:
    def test_compute_class_priors_exact(self) -> None:
        priors = compute_class_priors([0, 0, 1, 2, 2, 2, 2, 2], num_classes=4)
        np.testing.assert_allclose(priors, [0.25, 0.125, 0.625, 0.0], atol=1e-12)
        with pytest.raises(ValueError, match="non-empty"):
            compute_class_priors([], num_classes=4)
        with pytest.raises(ValueError, match="lie in"):
            compute_class_priors([0, 4], num_classes=4)

    def test_balanced_softmax_matches_hand_computation(self) -> None:
        # 2 samples, 3 classes with imbalanced priors pi = [0.1, 0.3, 0.6]
        logits_list = [[1.0, 0.5, -0.5], [0.0, 2.0, 1.0]]
        priors_list = [0.1, 0.3, 0.6]
        targets_list = [0, 2]

        # Hand calculation: L_i = -log( exp(z_{i,y_i} + log pi_{y_i}) / sum_c exp(z_{i,c} + log pi_c) )
        expected_per_sample: list[float] = []
        for z_row, y_i in zip(logits_list, targets_list, strict=True):
            adj = [z + math.log(p) for z, p in zip(z_row, priors_list, strict=True)]
            m = max(adj)
            denom = sum(math.exp(a - m) for a in adj)
            expected_per_sample.append(-(adj[y_i] - m - math.log(denom)))
        expected_mean = sum(expected_per_sample) / len(expected_per_sample)
        expected_sum = sum(expected_per_sample)

        logits = torch.tensor(logits_list, dtype=torch.float64)
        targets = torch.tensor(targets_list, dtype=torch.long)

        loss_none = balanced_softmax_loss(logits, targets, priors_list, reduction="none")
        loss_mean = balanced_softmax_loss(logits, targets, priors_list, reduction="mean")
        loss_sum = balanced_softmax_loss(logits, targets, priors_list, reduction="sum")

        np.testing.assert_allclose(loss_none.numpy(), expected_per_sample, atol=1e-12)
        assert float(loss_mean.item()) == pytest.approx(expected_mean, abs=1e-12)
        assert float(loss_sum.item()) == pytest.approx(expected_sum, abs=1e-12)

        # Raw unnormalized counts must yield identical loss to normalized priors
        raw_counts = [100.0, 300.0, 600.0]
        loss_counts = balanced_softmax_loss(logits, targets, raw_counts, reduction="mean")
        assert float(loss_counts.item()) == pytest.approx(expected_mean, abs=1e-12)

        # nn.Module wrapper must agree (FP32 internal buffers)
        module = BalancedSoftmaxLoss(priors_list)
        mod_loss = module(logits.float(), targets)
        assert float(mod_loss.item()) == pytest.approx(expected_mean, abs=1e-6)

        # 2-D one-hot soft targets must agree with 1-D class IDs
        soft = torch.nn.functional.one_hot(targets, num_classes=3).to(torch.float64)
        loss_soft = balanced_softmax_loss(logits, soft, priors_list, reduction="mean")
        assert float(loss_soft.item()) == pytest.approx(expected_mean, abs=1e-12)

    def test_balanced_softmax_validation_and_empty_batch(self) -> None:
        empty_logits = torch.empty((0, 3), dtype=torch.float32)
        empty_targets = torch.empty((0,), dtype=torch.long)
        assert float(balanced_softmax_loss(empty_logits, empty_targets, [0.2, 0.3, 0.5]).item()) == 0.0

        logits = torch.randn((2, 3))
        targets = torch.tensor([0, 1])
        with pytest.raises(ValueError, match="non-negative"):
            balanced_softmax_loss(logits, targets, [-0.1, 0.5, 0.6])
        with pytest.raises(ValueError, match="positive sum"):
            balanced_softmax_loss(logits, targets, [0.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="length 3"):
            balanced_softmax_loss(logits, targets, [0.5, 0.5])


# ---------------------------------------------------------------------------
# R05 / R06 / R09 — Fold Validation, Inner Split & Fold-Alignment Helper
# ---------------------------------------------------------------------------


class TestFoldValidationAndAlignment:
    def test_validate_host_fold_split_and_leakage_detection(self) -> None:
        df = _make_synthetic_dataset_df(n_hosts_per_fold=4, rows_per_host=10)
        summary = validate_host_fold_split(df, n_splits=3)
        assert summary["n_rows"] == 120
        assert summary["n_folds"] == 3
        assert summary["n_hosts"] == 12
        assert summary["leaking_hosts_count"] == 0
        assert summary["hosts_per_fold"] == {"0": 4, "1": 4, "2": 4}

        leaking = df.copy()
        leaking.loc[0, "fold"] = 1  # move one row of f0_host00 into fold 1
        with pytest.raises(ValueError, match="Host leakage"):
            validate_host_fold_split(leaking, n_splits=3)

    def test_inner_host_split_has_zero_host_leakage_and_is_deterministic(self) -> None:
        df = _make_synthetic_dataset_df(n_hosts_per_fold=6, rows_per_host=16)
        outer_train = df[df["fold"] != 0].reset_index(drop=True)

        tr1, va1 = split_inner_train_val_by_host(
            outer_train["host"], outer_train["label_id"], seed=42, n_inner_splits=6
        )
        tr2, va2 = split_inner_train_val_by_host(
            outer_train["host"], outer_train["label_id"], seed=42, n_inner_splits=6
        )
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(va1, va2)

        tr_hosts = set(outer_train.iloc[tr1]["host"].tolist())
        va_hosts = set(outer_train.iloc[va1]["host"].tolist())
        assert tr_hosts.isdisjoint(va_hosts)
        assert len(tr1) + len(va1) == len(outer_train)

    def test_idx_to_fold_map_and_verify_fold_alignment(self) -> None:
        df = _make_synthetic_dataset_df(n_hosts_per_fold=4, rows_per_host=8)
        idx_map = build_idx_to_fold_map(df, idx_col="_orig_idx", fold_col="fold")
        assert len(idx_map) == len(df)
        for orig_idx, fold_val in zip(df["_orig_idx"].tolist(), df["fold"].tolist(), strict=True):
            assert idx_map[int(orig_idx)] == int(fold_val)

        # Pilot fold-0 only OOF alignment check
        holdout = df[df["fold"] == 0]
        rng = np.random.default_rng(42)
        logits = rng.normal(size=(len(holdout), 8))
        oof_f0 = build_oof_predictions_frame(
            fold_idx=0,
            holdout_idx=holdout["_orig_idx"].to_numpy(),
            holdout_y=holdout["label_id"].to_numpy(),
            logits_or_proba=logits,
        )
        assert list(oof_f0.columns) == ["fold", "idx", "y_true", "y_pred", "proba"]
        align = verify_fold_alignment(
            oof_f0, df, target_folds=[0], ref_idx_col="_orig_idx", ref_y_col="label_id"
        )
        assert align["aligned"] is True
        assert align["folds"] == [0]
        assert align["n_rows"] == len(holdout)

        # Corrupt fold assignment -> must raise
        bad_fold = oof_f0.copy()
        bad_fold.loc[0, "fold"] = 1
        with pytest.raises(ValueError, match="Observed OOF folds|fold mismatch"):
            verify_fold_alignment(
                bad_fold, df, target_folds=[0], ref_idx_col="_orig_idx", ref_y_col="label_id"
            )

        # Corrupt y_true -> must raise
        bad_y = oof_f0.copy()
        bad_y.loc[0, "y_true"] = (int(bad_y.loc[0, "y_true"]) + 1) % 8
        with pytest.raises(ValueError, match="y_true mismatch"):
            verify_fold_alignment(
                bad_y, df, target_folds=[0], ref_idx_col="_orig_idx", ref_y_col="label_id"
            )

        # Corrupt y_pred != argmax(proba) -> must raise
        bad_pred = oof_f0.copy()
        bad_pred.loc[0, "y_pred"] = (int(bad_pred.loc[0, "y_pred"]) + 1) % 8
        with pytest.raises(ValueError, match="argmax"):
            verify_fold_alignment(
                bad_pred, df, target_folds=[0], ref_idx_col="_orig_idx", ref_y_col="label_id"
            )

        # Corrupt probability row sum -> must raise
        bad_prob = oof_f0.copy()
        bad_vec = list(bad_prob.loc[0, "proba"])
        bad_vec[0] += 0.5
        bad_prob.at[0, "proba"] = bad_vec
        with pytest.raises(ValueError, match="row-sums"):
            verify_fold_alignment(
                bad_prob, df, target_folds=[0], ref_idx_col="_orig_idx", ref_y_col="label_id"
            )


# ---------------------------------------------------------------------------
# R04 / R06 / R09 — Tau-Sweep Metric Function, OOF Metrics & Report Renderer
# ---------------------------------------------------------------------------


class TestTauSweepAndMetrics:
    def test_apply_tau_logit_adjustment_exact(self) -> None:
        logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float64)
        priors = np.array([0.1, 0.2, 0.7], dtype=np.float64)

        adj0 = apply_tau_logit_adjustment(logits, priors, 0.0)
        np.testing.assert_allclose(adj0, logits, atol=1e-12)

        adj_half = apply_tau_logit_adjustment(logits, priors, 0.5)
        expected = logits - 0.5 * np.log(priors)[np.newaxis, :]
        np.testing.assert_allclose(adj_half, expected, atol=1e-12)

    def test_evaluate_tau_sweep_hand_computed_improvement(self) -> None:
        # Minority class 0 has prior 0.1; majority class 1 has prior 0.9.
        # On minority sample (row 0), raw logits slightly favor class 1 (0.0 vs 0.5).
        # At tau=0.0, both rows predict class 1 (macro-F1 = 0.33333).
        # At tau=1.0, subtracting log([0.1, 0.9]) = [-2.3026, -0.1054] boosts class 0 by +2.1972,
        # flipping row 0 to class 0 -> perfect accuracy (macro-F1 = 1.0).
        logits = np.array(
            [
                [0.0, 0.5],
                [0.0, 3.0],
            ],
            dtype=np.float64,
        )
        y_true = np.array([0, 1], dtype=np.int64)
        priors = np.array([0.1, 0.9], dtype=np.float64)

        res = evaluate_tau_sweep(
            logits,
            y_true,
            priors=priors,
            taus=DEFAULT_TAU_GRID,
            scores_are_probs=False,
            attack_class_ids=(0,),
            label_ids=(0, 1),
        )
        assert list(res["sweep"].keys()) == ["0.0", "0.25", "0.5", "0.75", "1.0"]
        assert res["sweep"]["0.0"] == pytest.approx(1.0 / 3.0, abs=1e-12)
        assert res["sweep"]["1.0"] == pytest.approx(1.0, abs=1e-12)
        assert res["best_macro_f1"] == pytest.approx(1.0, abs=1e-12)
        assert res["best_tau"] >= 0.25
        assert res["attack_only_7class_sweep"]["0.0"] == pytest.approx(0.0, abs=1e-12)
        assert res["attack_only_7class_sweep"]["1.0"] == pytest.approx(1.0, abs=1e-12)

    def test_attack_only_macro_f1_excludes_benign(self) -> None:
        # Class 7 (benign) is perfect, class 0 is perfect, classes 1..6 are wrong/absent -> 1/7
        y_true = np.array([0, 7, 7, 7], dtype=np.int64)
        y_pred = np.array([0, 7, 7, 7], dtype=np.int64)
        assert compute_attack_only_macro_f1(y_true, y_pred) == pytest.approx(1.0 / 7.0, abs=1e-12)

    def test_compute_metrics_and_render_report(self) -> None:
        df = _make_synthetic_dataset_df(n_hosts_per_fold=4, rows_per_host=8)
        holdout = df[df["fold"] == 0]
        rng = np.random.default_rng(7)
        logits = rng.normal(size=(len(holdout), 8))
        oof_f0 = build_oof_predictions_frame(
            fold_idx=0,
            holdout_idx=holdout["_orig_idx"].to_numpy(),
            holdout_y=holdout["label_id"].to_numpy(),
            logits_or_proba=logits,
        )
        split_summary = validate_host_fold_split(df, n_splits=3)
        outer_train_y = df[df["fold"] != 0]["label_id"].to_numpy()
        train_priors = compute_class_priors(outer_train_y, num_classes=8).tolist()

        metrics = compute_securebert2_oof_metrics(
            oof_f0,
            split_summary=split_summary,
            train_priors_by_fold={0: train_priors},
            timings_sec={"total_wall_sec": 12.5},
            installed_versions={"torch": torch.__version__},
        )
        assert metrics["mode"] == "pilot_fold0"
        assert metrics["evaluated_folds"] == [0]
        assert "macro_f1" in metrics["pooled"]
        assert "weighted_f1" in metrics["pooled"]
        assert "accuracy" in metrics["pooled"]
        assert "attack_only_7class_macro_f1" in metrics["pooled"]
        assert set(metrics["per_class"].keys()) == set(CANONICAL_8CLASS_LABEL2ID.keys())
        assert metrics["tau_sweep"]["priors_source"] == "training_folds"
        assert "0.0" in metrics["tau_sweep"]["sweep"]
        assert "1.0" in metrics["tau_sweep"]["sweep"]

        md = render_t24_ml_run_report(metrics)
        assert "# ML Run Report: T24 SecureBERT 2.0 (ModernBERT) LoRA" in md
        assert "T19 K=1" in md
        assert "Balanced Softmax Post-Hoc Tau Sweep" in md
        assert "pilot_fold0" in md
