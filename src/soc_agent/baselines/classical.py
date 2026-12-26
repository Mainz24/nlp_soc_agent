"""Classical ML baselines: TF-IDF + LogisticRegression / LinearSVC (R14)."""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.svm import LinearSVC

from soc_agent.metrics.classification import macro_f1, top_k_accuracy, weighted_f1
from soc_agent.splitting import GroupKFoldSplitter
from soc_agent.tracking import BaseExperimentTracker
from soc_agent.utils.tracker import build_run_name

RANDOM_STATE = 42


def _sklearn_version() -> tuple[int, int, int]:
    """Return sklearn version as a comparable tuple."""
    parts = sklearn.__version__.split(".")[:3]
    out: list[int] = []
    for part in parts:
        # Strip any suffix like "1.9.1.post2" -> 1
        numeric = part.split("a")[0].split("b")[0].split("rc")[0].split("post")[0]
        try:
            out.append(int(numeric))
        except ValueError:
            out.append(0)
    return tuple(out)  # type: ignore[return-value]

DEFAULT_TFIDF_PARAMS: dict[str, Any] = {
    "max_features": 50000,
    "sublinear_tf": True,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "dtype": np.float32,
}


def build_tfidf_vectorizer(**kwargs: Any) -> TfidfVectorizer:
    """Return a configured ``TfidfVectorizer`` instance.

    Default parameters follow the R14 specification and can be overridden by
    any keyword argument passed by the caller.
    """
    params = {**DEFAULT_TFIDF_PARAMS, **kwargs}
    return TfidfVectorizer(**params)


def build_classifier(name: str, **kwargs: Any) -> BaseEstimator:
    """Factory for classical linear classifiers.

    Supports:
      * ``logreg``  -> ``LogisticRegression``
      * ``linearsvc`` -> ``LinearSVC`` wrapped in ``CalibratedClassifierCV``
        to expose ``predict_proba`` (required for Top-K accuracy).

    Raises:
        ValueError: If ``name`` is not one of the supported classifiers.
    """
    if name == "logreg":
        params: dict[str, Any] = {
            "max_iter": 1000,
            "C": 1.0,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            **kwargs,
        }
        # ``multi_class`` was removed in scikit-learn 1.9; ``lbfgs`` defaults to
        # multinomial behaviour for multiclass data in newer versions.
        if _sklearn_version() < (1, 9, 0):
            params["multi_class"] = "multinomial"
        return LogisticRegression(**params)

    if name == "linearsvc":
        params = {
            "max_iter": 10000,
            "C": 1.0,
            "class_weight": "balanced",
            "dual": "auto",
            "random_state": RANDOM_STATE,
            **kwargs,
        }
        base = LinearSVC(**params)
        return CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)

    raise ValueError(
        f"Unknown classifier name: {name!r}. Supported: 'logreg', 'linearsvc'."
    )


def _validate_inputs(texts: list[str], labels: list[str], groups: list[str]) -> None:
    """Validate dataset dimensions and class count."""
    if len(texts) == 0:
        raise ValueError("Empty dataset")
    if not (len(texts) == len(labels) == len(groups)):
        raise ValueError("texts, labels, and groups must have the same length")
    if len(set(labels)) < 2:
        raise ValueError("Need at least 2 classes")


def run_kfold_cv(
    vectorizer: TfidfVectorizer,
    classifier_factory: Callable[[], BaseEstimator],
    texts: list[str],
    labels: list[str],
    groups: list[str],
    n_splits: int = 5,
) -> dict[str, dict[str, Any]]:
    """Run stratified group K-Fold CV for a TF-IDF + classifier pipeline.

    The vectorizer is fit on each training fold and used to transform both the
    training and validation folds. The classifier factory is invoked fresh for
    every fold to avoid leakage of fitted parameters.

    Returns:
        Mapping ``{fold_index: metrics_dict}`` where ``metrics_dict`` contains
        macro-F1, weighted-F1, Top-1/Top-5 accuracy, fit/predict wall-clock
        times and the sklearn ``classification_report`` dictionary.
    """
    _validate_inputs(texts, labels, groups)

    df = pd.DataFrame(
        {"text": texts, "label_tactic": labels, "host": groups}
    )
    splitter = GroupKFoldSplitter(
        n_splits=n_splits,
        group_by="host",
        target_col="label_tactic",
        shuffle=False,
        seed=RANDOM_STATE,
    )

    texts_arr = np.asarray(texts)
    labels_arr = np.asarray(labels)

    results: dict[str, dict[str, Any]] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(df)):
            train_idx = np.asarray(train_idx)
            val_idx = np.asarray(val_idx)

            X_train_texts = texts_arr[train_idx]
            X_val_texts = texts_arr[val_idx]
            y_train = labels_arr[train_idx]
            y_val = labels_arr[val_idx]

            t0 = time.perf_counter()
            X_train = vectorizer.fit_transform(X_train_texts.tolist())
            X_val = vectorizer.transform(X_val_texts.tolist())

            classifier = classifier_factory()
            classifier.fit(X_train, y_train)
            fit_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_pred = classifier.predict(X_val)
            y_proba = classifier.predict_proba(X_val)
            predict_time = time.perf_counter() - t1

            class_names = [str(cls) for cls in classifier.classes_]

            results[str(fold_idx)] = {
                "macro_f1": macro_f1(y_val, y_pred),
                "weighted_f1": weighted_f1(y_val, y_pred),
                "top1_acc": top_k_accuracy(y_val, y_proba, k=1, class_names=class_names),
                "top5_acc": top_k_accuracy(y_val, y_proba, k=5, class_names=class_names),
                "fit_time_sec": fit_time,
                "predict_time_sec": predict_time,
                "classification_report": classification_report(
                    y_val, y_pred, output_dict=True, zero_division=0
                ),
            }

    return results


def run_and_log_baselines(
    texts: list[str],
    labels: list[str],
    groups: list[str],
    tracker: BaseExperimentTracker,
    experiment_name: str = "mitre_tactic_triage",
    n_splits: int = 5,
    models: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Train classical baselines, evaluate via group K-Fold and log to tracker.

    For each requested model a per-fold run is created (named via
    ``build_run_name``), hyperparameters and metrics are logged, and a
    per-classification report is persisted. After all folds an aggregate run
    with mean±std metrics is logged.

    Args:
        texts: DSL event texts.
        labels: Tactic labels.
        groups: Grouping identifiers (hostnames / session IDs) used to prevent
            data leakage between folds.
        tracker: Experiment tracker implementing ``BaseExperimentTracker``.
        experiment_name: Experiment name forwarded to the tracker context.
        n_splits: Number of stratified group folds.
        models: List of model names to run. Defaults to ``["logreg", "linearsvc"]``.

    Returns:
        Nested results mapping ``{model_name: {fold_index: metrics_dict}}``.
    """
    _validate_inputs(texts, labels, groups)
    models = models or ["logreg", "linearsvc"]

    metric_keys = [
        "macro_f1",
        "weighted_f1",
        "top1_acc",
        "top5_acc",
        "fit_time_sec",
        "predict_time_sec",
    ]

    all_results: dict[str, dict[str, Any]] = {}

    for name in models:
        vectorizer = build_tfidf_vectorizer()
        def _make_clf(model_name: str = name) -> Any:
            return build_classifier(model_name)

        per_fold = run_kfold_cv(
            vectorizer=vectorizer,
            classifier_factory=_make_clf,
            texts=texts,
            labels=labels,
            groups=groups,
            n_splits=n_splits,
        )
        all_results[name] = per_fold

        for fold, metrics in per_fold.items():
            run_name = build_run_name(name, fold)
            tracker.start_run(run_name=run_name)
            tracker.log_params(
                {
                    "model": name,
                    "vectorizer": "tfidf",
                    "n_splits": n_splits,
                    "fold": fold,
                    "random_state": RANDOM_STATE,
                    "experiment_name": experiment_name,
                }
            )
            tracker.log_metrics({k: metrics[k] for k in metric_keys})
            tracker.log_classification_report(metrics["classification_report"])
            tracker.end_run()

        # Aggregate run: mean ± std across folds
        aggregate_metrics: dict[str, float] = {}
        for key in metric_keys:
            values = np.asarray([m[key] for m in per_fold.values()], dtype=float)
            aggregate_metrics[f"{key}_mean"] = float(np.mean(values))
            aggregate_metrics[f"{key}_std"] = float(np.std(values))

        agg_run_name = build_run_name(name, "agg")
        tracker.start_run(run_name=agg_run_name)
        tracker.log_params(
            {
                "model": name,
                "vectorizer": "tfidf",
                "n_splits": n_splits,
                "fold": "agg",
                "random_state": RANDOM_STATE,
                "experiment_name": experiment_name,
            }
        )
        tracker.log_metrics(aggregate_metrics)
        tracker.end_run()

    return all_results
