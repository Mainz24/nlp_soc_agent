#!/usr/bin/env python3
"""CLI entrypoint for T22 Stage 1 zero-training logit ensemble evaluation."""

from __future__ import annotations

import argparse
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from soc_agent.ensemble.logit_ensemble import run_stage1_ensemble  # noqa: E402

DEFAULT_INPUT_DIR = Path("outputs/ensemble_stage1_inputs")
DEFAULT_MINILM_PATH = DEFAULT_INPUT_DIR / "minilm_v2_oof_predictions.parquet"
DEFAULT_SECBERT_PATH = DEFAULT_INPUT_DIR / "secbert_t18_v6_oof_predictions.parquet"
DEFAULT_T19_PATH = DEFAULT_INPUT_DIR / "t19_hierarchical_oof_predictions.parquet"
DEFAULT_OUT_DIR = Path("outputs/ensemble_stage1")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Stage 1 zero-training logit ensembles of fold-aligned OOF "
            "predictions under strict leave-one-fold-out meta-CV (CPU only)."
        )
    )
    parser.add_argument(
        "--minilm",
        type=Path,
        default=DEFAULT_MINILM_PATH,
        help=f"MiniLM V2 OOF predictions Parquet path (default: {DEFAULT_MINILM_PATH})",
    )
    parser.add_argument(
        "--secbert",
        type=Path,
        default=DEFAULT_SECBERT_PATH,
        help=f"SecBERT T18 v6 OOF predictions Parquet path (default: {DEFAULT_SECBERT_PATH})",
    )
    parser.add_argument(
        "--t19",
        type=Path,
        default=DEFAULT_T19_PATH,
        help=f"T19 hierarchical OOF predictions Parquet path (default: {DEFAULT_T19_PATH})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for metrics JSON and Markdown report (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Number of paired row-level bootstrap resamples (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for meta-learners and paired bootstrap (default: 42)",
    )
    parser.add_argument(
        "--no-verify-reference",
        action="store_true",
        default=False,
        help="Skip |recomputed - reference| <= 2e-4 full-row assertion (for custom/synthetic inputs)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    args = _build_parser().parse_args(raw_args)

    cmd_tokens = ["python", "scripts/run_ensemble_stage1.py", *raw_args]
    command_str = " ".join(shlex.quote(tok) for tok in cmd_tokens)

    metrics = run_stage1_ensemble(
        minilm_path=args.minilm,
        secbert_path=args.secbert,
        t19_path=args.t19,
        out_dir=args.out_dir,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        verify_reference=not args.no_verify_reference,
        command_str=command_str,
    )

    n_common = metrics["n_common"]
    best = metrics["best_combiner"]
    boot = metrics["significance_vs_t19_k1"]["paired_bootstrap"]
    mcn = metrics["significance_vs_t19_k1"]["mcnemar"]
    print(
        f"Stage 1 ensemble complete in {metrics['wall_time_seconds']:.2f}s "
        f"(n_common={n_common:,}, seed={metrics['seed']}, n_bootstrap={metrics['n_bootstrap']})"
    )
    print(
        f"  t19_k1 baseline (common): macro-F1={best['t19_k1_common_macro_f1']:.5f} "
        f"(full={best['t19_k1_full_macro_f1']:.5f})"
    )
    for cid in ("C1", "C2", "C3", "C4"):
        pl = metrics["combiners"][cid]["pooled"]
        print(
            f"  {cid}: pooled macro-F1={pl['macro_f1']:.5f} "
            f"(delta={pl['delta_macro_f1_vs_t19_k1_common']:+.5f}), "
            f"weighted-F1={pl['weighted_f1']:.5f}, acc={pl['accuracy']:.5f}"
        )
    print(
        f"  Best combiner: {best['id']} (macro-F1={best['pooled_macro_f1']:.5f}, "
        f"delta={best['delta_macro_f1_vs_t19_k1_common']:+.5f}, "
        f"95% CI=[{boot['ci_95_low']:+.5f}, {boot['ci_95_high']:+.5f}], "
        f"McNemar n10={mcn['n_candidate_only_correct']:,} vs n01={mcn['n_reference_only_correct']:,})"
    )
    print(f"  Metrics JSON: {Path(args.out_dir) / 'ensemble_stage1_metrics.json'}")
    print(f"  Report MD:    {Path(args.out_dir) / 'ENSEMBLE_STAGE1_RESULTS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
