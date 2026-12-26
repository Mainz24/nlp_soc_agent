"""Tests for R16.5/R16.6: HFTrainerWrapper smoke dry-run on CPU."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from transformers import TrainingArguments

from soc_agent.training import HFTrainerWrapper, setup_tokenizer_and_model
from tests.conftest import build_tiny_bert_model_path

SOC_AGENT = [sys.executable, "-m", "soc_agent.cli"]


def _make_fold_parquet(path: Path, n_per_class: int = 8, n_folds: int = 3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in range(n_folds):
        for label in range(3):
            for i in range(n_per_class):
                rows.append(
                    {
                        "text": f"Class {label} sample {i} fold {fold}",
                        "label_tactic": label,
                        "fold": fold,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return path


def test_prepare_dataset_returns_hf_dataset(tiny_bert_path: Path):
    tokenizer, _ = setup_tokenizer_and_model(str(tiny_bert_path), num_labels=3)
    df = pd.DataFrame(
        {
            "text": ["hello world", "attack detected"],
            "label_tactic": [0, 1],
        }
    )

    dataset = HFTrainerWrapper.prepare_dataset(df, tokenizer, max_length=16)
    assert set(dataset.column_names) >= {"input_ids", "attention_mask", "labels"}
    assert len(dataset) == 2
    assert len(dataset[0]["input_ids"]) <= 16


def test_create_trainer_runs_cpu_dry_run(tiny_bert_path: Path, tmp_path: Path):
    tokenizer, model = setup_tokenizer_and_model(str(tiny_bert_path), num_labels=3)
    df = pd.DataFrame(
        {
            "text": [f"Class {label} sample {i}" for label in range(3) for i in range(8)],
            "label_tactic": [label for label in range(3) for _ in range(8)],
        }
    )

    train_dataset = HFTrainerWrapper.prepare_dataset(df, tokenizer)
    eval_dataset = HFTrainerWrapper.prepare_dataset(df, tokenizer)

    training_args = TrainingArguments(
        output_dir=str(tmp_path / "trainer_out"),
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        max_steps=2,
        eval_strategy="steps",
        eval_steps=1,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )

    trainer = HFTrainerWrapper.create_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        training_args=training_args,
    )

    result = trainer.train()
    assert result is not None
    assert result.global_step >= 2

    eval_result = trainer.evaluate()
    assert "eval_accuracy" in eval_result
    assert "eval_macro_f1" in eval_result


def test_cli_train_transformer_dry_run(tmp_path: Path):
    parquet = _make_fold_parquet(tmp_path / "events.parquet")
    model_path = build_tiny_bert_model_path(tmp_path / "model", num_labels=3)

    result = subprocess.run(
        SOC_AGENT
        + [
            "train-transformer",
            "--input-parquet",
            str(parquet),
            "--model-name",
            str(model_path),
            "--fold",
            "0",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--dry-run",
            "--tracker-dir",
            str(tmp_path / "outputs"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr

    tracker_dir = tmp_path / "outputs" / "mitre_tactic_triage"
    assert tracker_dir.exists()
    run_dirs = list(tracker_dir.iterdir())
    assert len(run_dirs) == 1
    metrics_file = run_dirs[0] / "metrics.json"
    assert metrics_file.exists()
    with open(metrics_file, encoding="utf-8") as f:
        metrics = json.load(f)
    assert any("accuracy" in entry or "eval_accuracy" in entry for entry in metrics)


def test_cli_train_transformer_missing_fold_column(tmp_path: Path):
    parquet = tmp_path / "no_fold.parquet"
    pd.DataFrame({"text": ["x"], "label_tactic": [0]}).to_parquet(parquet, index=False)
    model_path = build_tiny_bert_model_path(tmp_path / "model", num_labels=3)

    result = subprocess.run(
        SOC_AGENT
        + [
            "train-transformer",
            "--input-parquet",
            str(parquet),
            "--model-name",
            str(model_path),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "fold" in result.stderr
