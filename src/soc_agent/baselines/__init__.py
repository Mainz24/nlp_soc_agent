"""Classical ML baselines for SOC-Agent tactic triage (R14)."""

from __future__ import annotations

from soc_agent.baselines.classical import (
    build_classifier,
    build_tfidf_vectorizer,
    run_and_log_baselines,
    run_kfold_cv,
)

__all__ = [
    "build_tfidf_vectorizer",
    "build_classifier",
    "run_kfold_cv",
    "run_and_log_baselines",
]
