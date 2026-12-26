"""Tests for Remediation D1-D5 (R01-R05):
- R01: Host-grouped n_splits=3 defaults + scripts/reassign_folds.py
- R02: Group-stratified inner validation (StratifiedGroupKFold, no GroupShuffleSplit)
- R03: Unweighted ERM in kernel template + post-hoc logit adjustment
- R04: Pooled OOF macro-F1 primary metrics + oof_metrics.json + class-count-agnostic docstring
- R05: Host-token masking in text (deterministic, idempotent, preserves host column)
"""

from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import accuracy_score, f1_score

from scripts.reassign_folds import (
    DEFAULT_PARQUET_PATH,
    EXPECTED_FOLD_SIZES_DESC,
    reassign_folds_in_parquet,
    verify_fold_assignment,
)
from soc_agent.dispatch import KernelBuilder
from soc_agent.metrics import (
    DEFAULT_LOGIT_ADJUSTMENT_TAUS,
    apply_logit_adjustment,
    compute_pooled_oof_metrics,
    evaluate_logit_adjustment,
    macro_f1,
)
from soc_agent.serialization import EventV1, mask_host_tokens, serialize_event
from soc_agent.splitting.splitter import GroupKFoldSplitter, assign_folds
from soc_agent.training import HFTrainerWrapper
from soc_agent.utils.config_schema import DataConfig, SplitConfig

REPO_ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# R01: Host-grouped n_splits=3 defaults & reassign_folds.py
# =============================================================================


def test_r01_config_and_splitter_defaults_are_three() -> None:
    for rel_path, key_path in (
        ("configs/split.yaml", ("split", "n_splits")),
        ("configs/data/mordor_tactics.yaml", ("n_splits",)),
        ("configs/data/beth_tactics.yaml", ("n_splits",)),
        ("configs/data/normaliser.yaml", ("n_splits",)),
    ):
        raw = yaml.safe_load((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        val: Any = raw
        for k in key_path:
            val = val[k]
        assert val == 3, f"Expected n_splits=3 in {rel_path}, got {val}"

    assert SplitConfig().n_splits == 3
    assert DataConfig(dataset_name="mordor_tactics", source_format="evtx").n_splits == 3
    assert GroupKFoldSplitter().n_splits == 3


def test_r01_assign_folds_host_grouped_deterministic() -> None:
    rows = []
    classes = ["execution", "discovery", "persistence", "benign"]
    for h_idx in range(18):
        host = f"host-{h_idx:02d}.theshire.local"
        for c_idx, cls in enumerate(classes):
            for r in range(2):
                rows.append(
                    {
                        "host": host,
                        "label_tactic": cls,
                        "text": f"[<TS>] host={host} image=cmd.exe cmdline=echo {c_idx}_{r}",
                    }
                )
    df = pd.DataFrame(rows)

    f1 = assign_folds(df, n_splits=3, group_by="host", target_col="label_tactic", seed=42)
    f2 = assign_folds(df, n_splits=3, group_by="host", target_col="label_tactic", seed=42)
    assert f1["fold"].tolist() == f2["fold"].tolist()
    assert sorted(f1["fold"].unique().tolist()) == [0, 1, 2]
    assert f1.attrs["effective_group_by"] == "host"

    summary = verify_fold_assignment(f1, n_splits=3, group_by="host", target_col="label_tactic")
    assert summary["zero_host_leakage"] is True
    assert summary["all_classes_present_in_every_fold"] is True
    assert summary["total_groups"] == 18


def test_r01_reassign_folds_script_synthetic_and_real_parquet(tmp_path: Path) -> None:
    # Synthetic parquet round-trip
    rows = []
    for h_idx in range(9):
        host = f"pedro{h_idx:02d}"
        for cls in ("execution", "discovery", "benign"):
            rows.append({"host": host, "label_tactic": cls, "text": f"host={host}", "fold": 0})
    synth_path = tmp_path / "synth.parquet"
    pd.DataFrame(rows).to_parquet(synth_path, index=False)

    synth_summary = reassign_folds_in_parquet(
        input_path=synth_path,
        n_splits=3,
        group_by="host",
        target_col="label_tactic",
        seed=42,
        expected_fold_sizes=None,
        write_output=True,
    )
    assert synth_summary["zero_host_leakage"] is True
    assert synth_summary["all_classes_present_in_every_fold"] is True

    # Real staging parquet verification (read-only) when present
    real_parquet = REPO_ROOT / DEFAULT_PARQUET_PATH
    if real_parquet.is_file():
        real_df = pd.read_parquet(real_parquet, columns=["host", "label_tactic", "fold"])
        real_summary = verify_fold_assignment(
            real_df,
            n_splits=3,
            group_by="host",
            target_col="label_tactic",
            expected_fold_sizes=EXPECTED_FOLD_SIZES_DESC,
        )
        assert real_summary["exact_size_match"] is True
        assert real_summary["sorted_fold_sizes_desc"] == [194606, 188464, 149642]
        assert real_summary["zero_host_leakage"] is True
        assert real_summary["all_classes_present_in_every_fold"] is True


# =============================================================================
# R02: Group-stratified inner validation (StratifiedGroupKFold)
# =============================================================================


def test_r02_kernel_template_uses_stratified_group_kfold_not_gss(tmp_path: Path) -> None:
    builder = KernelBuilder(output_dir=tmp_path / "build")
    build_res = builder.build(model_or_task="minilm", fold=0)
    script_path = build_res["script_path"]
    script_code = script_path.read_text(encoding="utf-8")

    # Compiles cleanly, uses StratifiedGroupKFold, no GroupShuffleSplit
    compile(script_code, str(script_path), "exec")
    assert "StratifiedGroupKFold" in script_code
    assert "GroupShuffleSplit" not in script_code

    spec = importlib.util.spec_from_file_location("gen_main_r02", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rows = []
    for h_idx in range(18):
        host = f"workstation{h_idx}.theshire.local"
        for lbl in (0, 1, 2):
            rows.append({"text": f"host={host}", "host": host, "_label_id": lbl})
    outer_train_df = pd.DataFrame(rows)

    tr_a, va_a = mod._split_inner_train_val(outer_train_df, seed=42, val_fraction=0.12)
    tr_b, va_b = mod._split_inner_train_val(outer_train_df, seed=42, val_fraction=0.12)

    # Disjoint hosts, deterministic, all classes in inner_train and inner_val
    assert set(tr_a["host"]).isdisjoint(set(va_a["host"]))
    assert tr_a["host"].tolist() == tr_b["host"].tolist()
    assert va_a["host"].tolist() == va_b["host"].tolist()
    assert set(tr_a["_label_id"].unique()) == {0, 1, 2}
    assert set(va_a["_label_id"].unique()) == {0, 1, 2}


# =============================================================================
# R03: Unweighted ERM in kernel template + post-hoc logit adjustment
# =============================================================================


def test_r03_kernel_template_uses_unweighted_erm(tmp_path: Path) -> None:
    builder = KernelBuilder(output_dir=tmp_path / "build")
    script_code = builder.build_script(model_name="minilm", fold=0)
    assert "compute_fold_class_weights" not in script_code
    assert "class_weights = None" in script_code
    assert "WeightedTrainer" in script_code


def test_r03_logit_adjustment_tau_zero_equals_baseline_and_helps_minority() -> None:
    # Imbalanced 3-class synthetic dataset: class 0 (80%), class 1 (15%), class 2 (5%)
    y_true = np.array([0] * 16 + [1] * 3 + [2] * 1, dtype=np.int64)
    # Logits systematically biased toward majority class 0
    logits = np.zeros((20, 3), dtype=np.float64)
    logits[:16, 0] = 3.0
    logits[16:19, 0] = 1.1
    logits[16:19, 1] = 0.8  # slightly below class 0 before prior adjustment
    logits[19, 0] = 1.2
    logits[19, 2] = 0.5  # slightly below class 0 before prior adjustment

    baseline_pred = np.argmax(logits, axis=1)
    baseline_macro_f1 = float(f1_score(y_true, baseline_pred, average="macro", zero_division=0))

    priors = np.bincount(y_true, minlength=3) / float(len(y_true))
    adj_zero = apply_logit_adjustment(logits, priors, tau=0.0)
    np.testing.assert_allclose(adj_zero, logits)

    res = evaluate_logit_adjustment(y_true, logits, taus=DEFAULT_LOGIT_ADJUSTMENT_TAUS)
    assert set(res["per_tau"].keys()) == {"0.0", "0.25", "0.5", "0.75", "1.0"}
    assert res["per_tau"]["0.0"] == pytest.approx(baseline_macro_f1)
    assert res["best_macro_f1"] > baseline_macro_f1


# =============================================================================
# R04: Pooled OOF metrics & class-count-agnostic docstring
# =============================================================================


def test_r04_macro_f1_docstring_is_class_count_agnostic() -> None:
    doc = macro_f1.__doc__ or ""
    assert "14 ATT&CK" not in doc


def test_r04_compute_pooled_oof_metrics_matches_sklearn_and_excludes_absent_labels() -> None:
    # Fold 0 has only classes 0 and 1 (class 2 is absent from fold 0 y_true, though predicted once!)
    # Fold 1 has classes 0, 1, and 2.
    oof_df = pd.DataFrame(
        {
            "fold": [0, 0, 0, 0, 1, 1, 1, 1],
            "y_true": [0, 0, 1, 1, 0, 1, 2, 2],
            "y_pred": [0, 2, 1, 1, 0, 0, 2, 2],
            "proba": [
                [0.9, 0.05, 0.05],
                [0.2, 0.1, 0.7],
                [0.1, 0.8, 0.1],
                [0.05, 0.9, 0.05],
                [0.85, 0.1, 0.05],
                [0.6, 0.35, 0.05],
                [0.05, 0.05, 0.9],
                [0.1, 0.1, 0.8],
            ],
        }
    )
    id2label = {0: "benign", 1: "execution", 2: "discovery"}
    metrics = compute_pooled_oof_metrics(oof_df, id2label=id2label)

    expected_pooled_macro = float(
        f1_score(oof_df["y_true"], oof_df["y_pred"], average="macro", zero_division=0)
    )
    expected_pooled_weighted = float(
        f1_score(oof_df["y_true"], oof_df["y_pred"], average="weighted", zero_division=0)
    )
    expected_acc = float(accuracy_score(oof_df["y_true"], oof_df["y_pred"]))

    assert metrics["primary_metric"] == "pooled_macro_f1"
    assert metrics["pooled_macro_f1"] == pytest.approx(expected_pooled_macro)
    assert metrics["pooled_weighted_f1"] == pytest.approx(expected_pooled_weighted)
    assert metrics["pooled_accuracy"] == pytest.approx(expected_acc)
    assert set(metrics["per_class"]["f1"].keys()) == {"benign", "execution", "discovery"}

    # Fold 0 present labels are {0, 1} ONLY (class 2 excluded even though predicted once)
    f0 = oof_df[oof_df["fold"] == 0]
    expected_fold0 = float(
        f1_score(f0["y_true"], f0["y_pred"], labels=[0, 1], average="macro", zero_division=0)
    )
    f1 = oof_df[oof_df["fold"] == 1]
    expected_fold1 = float(
        f1_score(f1["y_true"], f1["y_pred"], labels=[0, 1, 2], average="macro", zero_division=0)
    )
    assert metrics["per_fold_present_macro_f1"]["0"] == pytest.approx(expected_fold0)
    assert metrics["per_fold_present_macro_f1"]["1"] == pytest.approx(expected_fold1)
    assert metrics["worst_fold_macro_f1"] == pytest.approx(min(expected_fold0, expected_fold1))

    # Logit adjustment computed over pooled OOF proba; tau=0.0 matches pooled_macro_f1
    la = metrics["logit_adjustment"]
    assert la is not None
    assert set(la["per_tau"].keys()) == {"0.0", "0.25", "0.5", "0.75", "1.0"}
    assert la["per_tau"]["0.0"] == pytest.approx(expected_pooled_macro)


# =============================================================================
# R05: Host-token masking in text
# =============================================================================


def test_r05_mask_host_tokens_removes_hostnames_deterministic_and_idempotent() -> None:
    samples = [
        (
            "[<TS>] host=workstation5.theshire.local image=c:/windows/system32/cmd.exe "
            "cmdline=net use \\\\workstation5.theshire.local\\ipc$ parent=explorer.exe "
            "session=workstation5.theshire.local_0x1a2b",
            "workstation5.theshire.local",
        ),
        (
            "[<TS>] host=pedro01 image=/usr/bin/bash cmdline=ssh pedro01 "
            "parent=/usr/bin/sshd session=pedro01_12345",
            "pedro01",
        ),
    ]
    for raw_text, host in samples:
        masked_once = mask_host_tokens(raw_text, host=host)
        masked_again = mask_host_tokens(masked_once, host=host)
        masked_repeat = mask_host_tokens(raw_text, host=host)

        # Deterministic & idempotent
        assert masked_once == masked_repeat
        assert masked_once == masked_again

        # Host normalized and no literal hostname remains
        assert "host=<HOST>" in masked_once
        assert "session=<HOST>" in masked_once
        assert host.lower() not in masked_once.lower()
        short = host.split(".")[0]
        assert short.lower() not in masked_once.lower()


def test_r05_prepare_dataset_masks_text_and_preserves_host_column() -> None:
    df = pd.DataFrame(
        {
            "host": ["workstation5.theshire.local", "pedro01"],
            "text": [
                "[<TS>] host=workstation5.theshire.local image=cmd.exe cmdline=whoami session=workstation5.theshire.local_1",
                "[<TS>] host=pedro01 image=/bin/sh cmdline=id session=pedro01_99",
            ],
            "label_tactic": [0, 1],
        }
    )
    captured_texts: list[str] = []

    def fake_tokenizer(texts: list[str], **kwargs: Any) -> dict[str, Any]:
        captured_texts.extend(texts)
        return {
            "input_ids": [[1, 2]] * len(texts),
            "attention_mask": [[1, 1]] * len(texts),
        }

    mock_tok = MagicMock(side_effect=fake_tokenizer)
    HFTrainerWrapper.prepare_dataset(df, mock_tok)

    assert len(captured_texts) == 2
    assert "workstation5.theshire.local" not in captured_texts[0].lower()
    assert "pedro01" not in captured_texts[1].lower()
    assert "host=<HOST>" in captured_texts[0]
    assert "host=<HOST>" in captured_texts[1]
    # Original host column untouched
    assert df["host"].tolist() == ["workstation5.theshire.local", "pedro01"]


def test_r05_serialize_event_optional_mask_host() -> None:
    ev = EventV1(
        event_id="e1",
        ts=datetime(2026, 10, 14, 12, 0, 0, tzinfo=timezone.utc),
        host="workstation5.theshire.local",
        image="c:/windows/system32/cmd.exe",
        cmdline="cmd.exe /c whoami",
        parent_image="c:/windows/explorer.exe",
        session_id="workstation5.theshire.local_session_1",
    )
    masked = serialize_event(ev, mask_timestamp=True, include_labels=False, mask_host=True)
    assert "host=<HOST>" in masked
    assert "session=<HOST>_session_1" in masked
    assert "workstation5" not in masked.lower()
