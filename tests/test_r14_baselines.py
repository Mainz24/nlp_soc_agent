"""Tests for R14: classical TF-IDF baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sklearn
from click.testing import CliRunner
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from soc_agent.baselines import (
    build_classifier,
    build_tfidf_vectorizer,
    run_and_log_baselines,
    run_kfold_cv,
)
from soc_agent.baselines.classical import RANDOM_STATE
from soc_agent.cli import run_baselines
from soc_agent.tracking import LocalJsonExperimentTracker


def _synthetic_data(
    n_samples: int = 30,
    n_classes: int = 3,
    n_groups: int = 5,
    seed: int = 7,
) -> tuple[list[str], list[str], list[str]]:
    rng = np.random.default_rng(seed)
    classes = [f"T{i:02d}" for i in range(n_classes)]
    groups = [f"host{i % n_groups}" for i in range(n_samples)]
    labels = [classes[i % n_classes] for i in range(n_samples)]
    vocab = ["login", "process", "file", "network", "registry", "dns", "http"]
    texts = [
        " ".join(rng.choice(vocab, size=rng.integers(5, 15)).tolist())
        for _ in range(n_samples)
    ]
    return texts, labels, groups


# ---------------------------------------------------------------------------
# R01: TF-IDF vectorizer wrapper
# ---------------------------------------------------------------------------


def test_r14_tfidf_defaults() -> None:
    vec = build_tfidf_vectorizer()
    assert isinstance(vec, TfidfVectorizer)
    assert vec.max_features == 50000
    assert vec.sublinear_tf is True
    assert vec.ngram_range == (1, 2)
    assert vec.min_df == 2
    assert vec.max_df == 0.95
    assert vec.dtype == np.float32


def test_r14_tfidf_custom_params() -> None:
    vec = build_tfidf_vectorizer(
        max_features=1000,
        ngram_range=(1, 3),
        min_df=5,
        sublinear_tf=False,
    )
    assert vec.max_features == 1000
    assert vec.ngram_range == (1, 3)
    assert vec.min_df == 5
    assert vec.sublinear_tf is False
    # Defaults not overridden remain intact
    assert vec.max_df == 0.95


# ---------------------------------------------------------------------------
# R02: Model factory
# ---------------------------------------------------------------------------


def test_r14_build_logreg() -> None:
    clf = build_classifier("logreg")
    assert isinstance(clf, LogisticRegression)
    assert clf.max_iter == 1000
    assert clf.C == 1.0
    assert clf.solver == "lbfgs"
    _sk_major, _sk_minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    if (_sk_major, _sk_minor) < (1, 9):
        assert clf.multi_class == "multinomial"
    assert clf.class_weight == "balanced"
    assert clf.random_state == RANDOM_STATE


def test_r14_build_linearsvc() -> None:
    clf = build_classifier("linearsvc")
    # Calibrated wrapper around LinearSVC
    assert isinstance(clf, BaseEstimator)
    assert hasattr(clf, "predict_proba")
    base = clf.estimator
    assert isinstance(base, LinearSVC)
    assert base.max_iter == 10000
    assert base.C == 1.0
    assert base.class_weight == "balanced"
    assert base.dual == "auto"
    assert base.random_state == RANDOM_STATE


def test_r14_build_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown classifier name"):
        build_classifier("randomforest")


# ---------------------------------------------------------------------------
# R03 / R04: K-Fold runner and metrics integration
# ---------------------------------------------------------------------------


def test_r14_kfold_returns_per_fold_metrics() -> None:
    texts, labels, groups = _synthetic_data(n_samples=30, n_classes=3, n_groups=5)
    results = run_kfold_cv(
        vectorizer=build_tfidf_vectorizer(),
        classifier_factory=lambda: build_classifier("logreg"),
        texts=texts,
        labels=labels,
        groups=groups,
        n_splits=3,
    )

    assert len(results) == 3
    for _fold, metrics in results.items():
        assert set(metrics.keys()) >= {
            "macro_f1",
            "weighted_f1",
            "top1_acc",
            "top5_acc",
            "fit_time_sec",
            "predict_time_sec",
            "classification_report",
        }
        assert 0.0 <= metrics["macro_f1"] <= 1.0
        assert 0.0 <= metrics["top1_acc"] <= 1.0
        assert 0.0 <= metrics["top5_acc"] <= 1.0
        assert metrics["fit_time_sec"] >= 0.0
        assert metrics["predict_time_sec"] >= 0.0


def test_r14_metrics_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    texts, labels, groups = _synthetic_data(n_samples=30, n_classes=3, n_groups=5)

    calls: dict[str, int] = {}

    import soc_agent.baselines.classical as classical

    _orig_macro = classical.macro_f1
    _orig_weighted = classical.weighted_f1
    _orig_topk = classical.top_k_accuracy

    def counting_macro(y_true: Any, y_pred: Any) -> float:
        calls["macro_f1"] = calls.get("macro_f1", 0) + 1
        return _orig_macro(y_true, y_pred)

    def counting_weighted(y_true: Any, y_pred: Any) -> float:
        calls["weighted_f1"] = calls.get("weighted_f1", 0) + 1
        return _orig_weighted(y_true, y_pred)

    def counting_topk(
        y_true_labels: Any, y_pred_probs: np.ndarray, k: int = 5, *, class_names: Any = None
    ) -> float:
        calls[f"top{k}_acc"] = calls.get(f"top{k}_acc", 0) + 1
        return _orig_topk(
            y_true_labels, y_pred_probs, k=k, class_names=class_names
        )

    monkeypatch.setattr(classical, "macro_f1", counting_macro)
    monkeypatch.setattr(classical, "weighted_f1", counting_weighted)
    monkeypatch.setattr(classical, "top_k_accuracy", counting_topk)

    run_kfold_cv(
        vectorizer=build_tfidf_vectorizer(),
        classifier_factory=lambda: build_classifier("logreg"),
        texts=texts,
        labels=labels,
        groups=groups,
        n_splits=3,
    )

    assert calls.get("macro_f1", 0) == 3
    assert calls.get("weighted_f1", 0) == 3
    assert calls.get("top1_acc", 0) == 3
    assert calls.get("top5_acc", 0) == 3


# ---------------------------------------------------------------------------
# R05: Experiment tracker integration
# ---------------------------------------------------------------------------


def test_r14_tracker_logging(tmp_path: Path) -> None:
    texts, labels, groups = _synthetic_data(n_samples=30, n_classes=3, n_groups=5)
    tracker = LocalJsonExperimentTracker(
        experiment_name="mitre_tactic_triage",
        output_dir=str(tmp_path),
    )

    run_and_log_baselines(
        texts=texts,
        labels=labels,
        groups=groups,
        tracker=tracker,
        n_splits=3,
        models=["logreg"],
    )

    exp_dir = tmp_path / "mitre_tactic_triage"
    assert exp_dir.exists()
    run_dirs = sorted(d for d in exp_dir.iterdir() if d.is_dir())
    # 3 fold runs + 1 aggregate run
    assert len(run_dirs) == 4

    for run_dir in run_dirs:
        params_file = run_dir / "params.json"
        metrics_file = run_dir / "metrics.json"
        assert params_file.exists(), f"{run_dir} missing params.json"
        assert metrics_file.exists(), f"{run_dir} missing metrics.json"

        with open(params_file, "r", encoding="utf-8") as f:
            params = json.load(f)
        assert params["model"] == "logreg"
        assert params["vectorizer"] == "tfidf"
        assert params["n_splits"] == 3


# ---------------------------------------------------------------------------
# R06: CLI entry point
# ---------------------------------------------------------------------------


def test_r14_cli_baselines(tmp_path: Path) -> None:
    texts, labels, groups = _synthetic_data(n_samples=24, n_classes=3, n_groups=3)
    df = pd.DataFrame({"text": texts, "tactic": labels, "host": groups})
    pq_path = tmp_path / "input.parquet"
    df.to_parquet(pq_path)

    tracker_dir = tmp_path / "outputs"
    runner = CliRunner()
    result = runner.invoke(
        run_baselines,
        [
            "--input-parquet",
            str(pq_path),
            "--n-splits",
            "3",
            "--tracker-dir",
            str(tracker_dir),
            "--model",
            "logreg",
        ],
    )

    assert result.exit_code == 0, result.output + (
        str(result.exception) if result.exception else ""
    )

    exp_dir = tracker_dir / "mitre_tactic_triage"
    assert exp_dir.exists()
    run_dirs = sorted(d for d in exp_dir.iterdir() if d.is_dir())
    assert len(run_dirs) == 4  # 3 folds + aggregate

    for run_dir in run_dirs:
        assert (run_dir / "params.json").exists()
        assert (run_dir / "metrics.json").exists()
        assert (run_dir / "metrics.csv").exists()


def test_r14_cli_baselines_help() -> None:
    runner = CliRunner()
    result = runner.invoke(run_baselines, ["--help"])
    assert result.exit_code == 0
    assert "--input-parquet" in result.output
    assert "--n-splits" in result.output
    assert "--tracker-dir" in result.output
    assert "--model" in result.output


# ---------------------------------------------------------------------------
# R07: Determinism
# ---------------------------------------------------------------------------


def test_r14_deterministic() -> None:
    texts, labels, groups = _synthetic_data(n_samples=40, n_classes=3, n_groups=6)

    def run() -> dict[str, float]:
        return run_kfold_cv(
            vectorizer=build_tfidf_vectorizer(),
            classifier_factory=lambda: build_classifier("logreg"),
            texts=texts,
            labels=labels,
            groups=groups,
            n_splits=3,
        )

    a = run()
    b = run()

    for fold in a:
        assert a[fold]["macro_f1"] == pytest.approx(b[fold]["macro_f1"], abs=1e-9)
        assert a[fold]["weighted_f1"] == pytest.approx(b[fold]["weighted_f1"], abs=1e-9)
        assert a[fold]["top1_acc"] == pytest.approx(b[fold]["top1_acc"], abs=1e-9)
        assert a[fold]["top5_acc"] == pytest.approx(b[fold]["top5_acc"], abs=1e-9)


# ---------------------------------------------------------------------------
# R08: Error handling
# ---------------------------------------------------------------------------


def test_r14_error_handling_single_class() -> None:
    texts = ["a", "b", "c"]
    labels = ["X", "X", "X"]
    groups = ["h1", "h1", "h2"]
    with pytest.raises(ValueError, match="Need at least 2 classes"):
        run_kfold_cv(
            vectorizer=build_tfidf_vectorizer(),
            classifier_factory=lambda: build_classifier("logreg"),
            texts=texts,
            labels=labels,
            groups=groups,
            n_splits=2,
        )


def test_r14_error_handling_length_mismatch() -> None:
    texts, labels, groups = _synthetic_data()
    with pytest.raises(ValueError, match="same length"):
        run_kfold_cv(
            vectorizer=build_tfidf_vectorizer(),
            classifier_factory=lambda: build_classifier("logreg"),
            texts=texts[:-1],
            labels=labels,
            groups=groups,
            n_splits=3,
        )


def test_r14_error_handling_empty_dataset() -> None:
    with pytest.raises(ValueError, match="Empty dataset"):
        run_kfold_cv(
            vectorizer=build_tfidf_vectorizer(),
            classifier_factory=lambda: build_classifier("logreg"),
            texts=[],
            labels=[],
            groups=[],
            n_splits=3,
        )


def test_r14_run_and_log_validation() -> None:
    tracker = LocalJsonExperimentTracker(
        experiment_name="test", output_dir="/tmp/invalid_for_validation"
    )
    with pytest.raises(ValueError, match="Need at least 2 classes"):
        run_and_log_baselines(
            texts=["a", "b"],
            labels=["X", "X"],
            groups=["h1", "h2"],
            tracker=tracker,
            n_splits=2,
        )
