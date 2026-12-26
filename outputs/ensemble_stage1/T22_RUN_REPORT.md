# T22 Stage-1 Zero-Train Logit Ensemble — Kaggle CPU Run Report

- **Kernel:** `mainz24/soc-agent-t22-ensemble-cpu` (CPU only, `enable_gpu: false`, `enable_internet: false`)
- **Dataset:** `mainz24/soc-agent-t22-ensemble-assets` (created this run, status `ready`, 3 parquets + README = 44,652,340 B ≈ 42.58 MiB)
- **Kernel version pushed:** 1 (single push; never re-pushed)
- **Status line (verbatim, terminal):** `mainz24/soc-agent-t22-ensemble-cpu has status "KernelWorkerStatus.COMPLETE"`

## Timestamps (UTC)

| Event | Time |
|---|---|
| Dataset created (`kaggle datasets create`) | 2026-12-23T17:13:43Z |
| Dataset status `ready` | 2026-12-23T17:13:5xZ |
| Kernel push (version 1) | 2026-12-23T17:14:0xZ |
| First poll (`RUNNING`) | 2026-12-23T17:14:58Z |
| Terminal poll (`COMPLETE`) | 2026-12-23T17:2xZ (between ~17:25–17:30Z) |
| Harvest completed (file mtimes) | 2026-12-23T17:31:13Z |

Push → harvest wall clock (host): ≈ 17.5 min. Polling: 15 status polls, ≥45 s apart, each `sleep 45; kaggle kernels status …`.

## Kernel-log wall time (`v1_kernel.log`)

- Script total: **961.28 s** (log line: `Stage 1 ensemble complete in 961.28s (n_common=532,507, seed=42, n_bootstrap=1000)`)
- Phase timings (log line): `input_resolution=0.30s, load_and_validate_members=9.42s, compute_baseline_table=1.37s, evaluate_all_combiners=950.33s, compute_significance_vs_reference=0.13s, render_stage1_report_markdown=0.00s, total_kernel_wall_seconds=961.60s`
- Log stream spans `time=5.47s` → `time=975.68s` (incl. nbconvert export)
- `ensemble_stage1_metrics.json` → `wall_time_seconds = 961.2823527569999`

## Harvested files (`run_output_v1/`)

| File | Size (B) |
|---|---:|
| `ensemble_stage1_metrics.json` | 55,387 |
| `ENSEMBLE_STAGE1_RESULTS.md` | 7,093 |
| `soc-agent-t22-ensemble-cpu.log` (kernel log, also saved as `../v1_kernel.log`) | 6,711 |

Copied to canonical paths: `outputs/ensemble_stage1/ensemble_stage1_metrics.json`, `outputs/ensemble_stage1/ENSEMBLE_STAGE1_RESULTS.md` (this report copied there as well).

## Baseline reproduction (script-asserted, tolerance ±2e-4)

| Member | Full rows | Macro-F1 (full) | Ref macro-F1 | \|Δ\| | Acc (full) | Ref acc | \|Δ\| | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| `minilm` | 532,712 | 0.21015 | 0.21015 | 3.83e-06 | 0.42971 | 0.42971 | 3.14e-06 | ✅ |
| `secbert` | 532,712 | 0.21480 | 0.21480 | 2.56e-06 | 0.42494 | 0.42494 | 2.56e-06 | ✅ |
| `t19_k1` | 532,712 | 0.23461 | 0.23461 | 1.46e-07 | 0.46608 | 0.46608 | 7.68e-07 | ✅ |
| `t19_k5` | 532,571 | 0.23043 | 0.23043 | 3.69e-06 | 0.42508 | 0.42508 | 5.27e-07 | ✅ |
| `t19_k7` | 532,507 | 0.22918 | 0.22918 | 7.62e-07 | 0.41347 | 0.41347 | 4.38e-06 | ✅ |

All `reference_check.passed = true` in metrics JSON.

## Combiner results (nested leave-one-fold-out meta-CV)

`n_common` = **532,507**. Fold sizes: F0=194,539 / F1=188,392 / F2=149,576.

| Combiner | F0 macro-F1 | F1 macro-F1 | F2 macro-F1 | Pooled macro-F1 | Pooled w-F1 | Pooled acc | Δ vs `t19_k1` full (0.23461) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `t19_k1` (ref, common) | 0.13654 | 0.24898 | 0.28319 | 0.23448 | 0.37735 | 0.46604 | 0.00000 (common) |
| C1 | 0.13444 | 0.20415 | 0.29940 | 0.22745 | 0.36798 | 0.43552 | −0.00716 |
| **C2 (best)** | 0.12646 | 0.24898 | 0.28319 | **0.23079** | 0.37945 | 0.46758 | **−0.00382** |
| C3 | 0.10794 | 0.19306 | 0.19038 | 0.16959 | 0.21425 | 0.21717 | −0.06502 |
| C4 | 0.12401 | 0.24785 | 0.22551 | 0.21827 | 0.36170 | 0.43643 | −0.01634 |

Per-fold weighted-F1 / acc (C1–C4, per metrics JSON `per_fold`):
- C1: F0 0.16617/0.22896, F1 0.57961/0.56777, F2 0.46870/0.53761
- C2: F0 0.15672/0.22402, F1 0.65195/0.66775, F2 0.45618/0.53224
- C3: F0 0.12761/0.10636, F1 0.27134/0.26796, F2 0.28013/0.29733
- C4: F0 0.15243/0.22182, F1 0.65174/0.66681, F2 0.36911/0.42540

C2 descriptions: "Temperature-scaled weighted logit average (joint NLL on meta-train)". On held-out folds 1 and 2 the C2 optimizer collapsed all weight onto `t19_k1` (w=1.0); on fold 0 weights split minilm 0.4298 / t19_k1 0.2792 / t19_k7 0.2910.

## Significance: C2 vs `t19_k1` (common rows)

- **Paired bootstrap** (1,000 resamples, seed=42): observed Δ macro-F1 = **−0.003695** (vs common 0.23448); bootstrap mean −0.003692 (SD 0.000429); **95% CI [−0.004571, −0.002887]**; p(two-sided)=0.0, P(Δ>0)=0.0
- **McNemar:** n_both_correct=246,526, **n10 (C2-only correct)=2,465**, **n01 (ref-only correct)=1,643**, n_both_wrong=281,873, n_discordant=4,108, net correct gain=+822; exact binomial p=8.34e-38, χ²(cc)=164.08 (p=1.45e-37)
- **Independence caveat (from metrics JSON):** row-level bootstrap/McNemar assume row independence; events are temporally correlated within 36 hosts → CIs/p-values anticonservative.

## Verification (R05)

- ✅ Keys present for C1–C4: `pooled` + `per_fold` macro-F1 / weighted-F1 / accuracy (and per-class + fitted meta-params); `best_combiner`, `significance_vs_t19_k1` (paired_bootstrap + mcnemar) present.
- ✅ Baseline reproduction 0.21015 / 0.21480 / 0.23461 within ±2e-4 (see table; script asserts it).
- ⚠️ **`n_common` = 532,507, NOT 532,712** as the manifest expected. 532,712 is the *full* row count of `minilm`/`secbert`/`t19_k1` (`integrity.t19_total_rows` refers to the raw t19 parquet's 1,597,790 rows before fold extraction). The common inner-join across all 5 members loses 205 fold/recording-boundary rows missing in `t19_k7` and 141 missing in `t19_k5` (`integrity.members.*.excluded_from_common`, `common_idx_min=12`, `common_idx_max=532711`). Reported verbatim from kernel output; the expectation of 532,712 in the manifest does not match real outputs.
- ✅ No NaN/inf anywhere in `ensemble_stage1_metrics.json` (recursive scan: 0 hits).
- ✅ Recomputed pooled macro-F1 of best combiner from pooled per-class counters: mean of 8 per-class F1 = **0.2307883156467332**, exactly equals reported `combiners.C2.pooled.macro_f1` (abs diff 0.0); per-class supports sum to 532,507 = `n_samples`. (No confusion-matrix object is emitted by the script; recomputation used per-class P/R/F1/support.)

## Honest verdict: NEGATIVE (null→negative)

No zero-train combiner beats `t19_k1`. Best combiner **C2 = 0.23079** pooled macro-F1 vs `t19_k1` 0.23448 (common) / 0.23461 (full): **Δ = −0.00369 (common) / −0.00382 (full)**, bootstrap 95% CI [−0.00457, −0.0029] excludes 0. McNemar shows C2 nets +822 correct rows overall (n10=2,465 > n01=1,643) — accuracy/weighted-F1 slightly up (acc 0.46758 vs 0.46604, w-F1 0.37945 vs 0.37735) but minority-class F1 drops (e.g. discovery 0.068→0.037, privilege-escalation 0.045→0.032), so macro-F1 is worse. C3 (logistic stacker) collapses badly (0.16959). Consistent with the results-MD diagnosis: shared frozen SecBERT encoder across t19 members + host-tactic confounding + 10× prior shift between folds under 3-fold host-isolated CV.

## Fallbacks / warnings fired

1. **t19_k5/t19_k7 boundary-row drop → inner-join common set** (532,507 of 532,712): automatic fallback in the pipeline, reported in metrics `integrity` block.
2. **sklearn `ConvergenceWarning` (lbfgs hit max_iter)** twice during `evaluate_all_combiners` (kernel log t=306.7s and t=905.9s; C3/C4 stacker fits). Non-fatal; results produced. Same warning also present in pre-existing local `outputs/ensemble_stage1/run_stdout*.log` artifacts (created 19:46 +0300 by a prior local attempt — **not** created or modified by this run).
3. **No confusion matrix in metrics** → R05 recomputation done from pooled per-class F1/support instead.
4. Host-side operational notes (no code/manifest edits made): Kaggle CLI lives at `.venv/bin/kaggle` (v2.2.4); auth requires sourcing `.env` (`KAGGLE_API_TOKEN`) per run; kernel slug did not exist before push (status query returned "Cannot access kernel", satisfying "not QUEUED/RUNNING").

## Constraint compliance (R07)

- No changes to `main.py`, `kernel-metadata.json`, `gpu_budget.json`, manifests, or tests. GPU ledger untouched (CPU-only kernel).
- No dataset overwrite: `mainz24/soc-agent-t22-ensemble-assets` was newly created this run (search returned none beforehand).
- Commands used: `kaggle datasets create/status/files`, `kaggle kernels push/status/output`, `python -m py_compile`, one inline `python3` verification script (read-only over the harvested JSON).
