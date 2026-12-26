# T32 Run Report — `mainz24/soc-agent-t32-schema-aware`

**Status: COMPLETE** — `KernelWorkerStatus.COMPLETE` (`kaggle kernels status mainz24/soc-agent-t32-schema-aware`).
Both tracks (A text-only, B text+schema) ran for K∈{1,7} + K1xK7 factorization with 5 seeds on the
honest T31 protocol. **G2 verdict: FAIL** — schema metadata did not add a statistically reliable gain.

## Run facts

| Field | Value |
|---|---|
| Kernel | `mainz24/soc-agent-t32-schema-aware` (T4×2) |
| Dataset | `mainz24/soc-dsl-parquet` (`n_rows` = 532,712; 36 hosts; 8 tactics) |
| Wall time | 7009.75 s = **1.9472 h** (recorded in `gpu_budget.json` ledger; kernel-log last record 7071.79 s = 1.9644 h; queue excluded) |
| 2×T4 GPU-hours (info) | 3.8943 (`run_manifest.gpu_hours`, 2×T4 × wall) — note M5: ledger uses wall hours, manifest uses `2×wall` GPU-hours |
| Per-fold wall | fold0 1970.0 s / fold1 2037.9 s / fold2 2221.2 s |
| Seeds | 5: `[42, 1337, 2026, 7, 123]` |
| K grid | 2 values: `{1, 7}` + factorization `K1xK7` |
| Tracks | A = frozen SecBERT+MiniLM (1152-d), B = A + 64-d schema-metadata embedding (1216-d) |
| Primary metric | pooled OOF macro-F1; CI = host-cluster bootstrap (B=2000, 36 hosts, seed 42) |
| Epoch selection | inner_val only (inner_val macro-F1 in kernel log); outer fold read once |

## Macro-F1 table A vs B (pooled OOF, mean±std over 5 seeds, host-bootstrap CI)

| track.variant | macro-F1 | mean±std (5 seeds) | CI 95% | fold0 | fold1 | fold2 | attack-only | acc | bal-acc |
|---|---|---|---|---|---|---|---|---|---|
| A.K=1 | 0.2333 | 0.2324±0.0017 | [0.1533, 0.3045] | 0.1222 | 0.2482 | 0.2966 | 0.1582 | 0.4787 | 0.2730 |
| A.K=7 | 0.2427 | 0.2408±0.0048 | [0.1608, 0.3100] | 0.1272 | 0.2493 | 0.3033 | 0.1693 | 0.4768 | 0.2761 |
| A.K1xK7 | 0.2428 | 0.2435±0.0027 | [0.1608, 0.3105] | 0.1272 | 0.2493 | 0.3043 | 0.1692 | 0.4779 | 0.2767 |
| B.K=1 | 0.2346 | 0.2331±0.0028 | [0.1559, 0.3055] | 0.1263 | 0.2521 | 0.2952 | 0.1605 | 0.4799 | 0.2739 |
| B.K=7 | 0.2364 | 0.2357±0.0025 | [0.1554, 0.3031] | 0.1363 | 0.2361 | 0.2901 | 0.1740 | 0.4488 | 0.2604 |
| B.K1xK7 | 0.2481 | 0.2459±0.0024 | [0.1663, 0.3167] | 0.1359 | 0.2673 | 0.3015 | 0.1757 | 0.4798 | 0.2810 |

Best cell: `B.K1xK7` pooled 0.2481 (attack-only 0.1757) — but the paired B−A gain is small and CI-straddling.

### Comparison vs T31 SecBERT-only & stability caveats (M3, M7, M8)
- **M8 (`T32 A.K=1 = 0.2333` vs `T31 K=1 = 0.2372`):** these are **different configurations**, not a rerun. T31 uses **SecBERT-only (768-d)**, whereas T32 Track A concatenates **SecBERT+MiniLM (1152-d)** with different initialization. Seed means: `0.2363±0.0029` (T31) vs `0.2324±0.0017` (T32 A) — a `−0.0039` (~2.6σ) drop, suggesting MiniLM concatenation slightly hurts and makes the `K1xK7` delta inside T32 look larger (`+0.0095` vs `+0.0064` in T31). An explicit `A-1152 vs T31-768` ablation note should appear in the paper.
- **M7 (stability):** `A.K=7` has higher seed variance (`seed_std=0.0048`) than T31 `K=7` (`0.0019`); `B.K=7` also degrades on folds 1 and 2 (`0.2361` / `0.2901`, acc `0.4488`).
- **M3 (encoder overlap & mask shift):** fold encoders `Mainz24/secbert-soc-tactic@fold-k` were trained on all train hosts of each fold (including T32 `inner_val` hosts) and without `mask_lab_markers` (active at inference). Outer fold remains strictly held out.

## G2 verdict — Track B − Track A (paired delta)

Criterion (preregistered, `manifests/T25_preregistration.md` §3): B−A ≥ +0.01 on every fold
OR lower 95% CI bound > 0 (primary variant `K=7`).

| pair | Δ pooled | CI 95% of Δ | fold deltas (f0/f1/f2) | foldwise (all ≥ +0.01) | ci_pass (low > 0) |
|---|---|---|---|---|---|
| K=1 | +0.0013 | [-0.0023, +0.0086] | +0.0041 / +0.0040 / -0.0014 | no | no |
| K=7 (primary) | -0.0063 | [-0.0411, +0.0198] | +0.0090 / -0.0133 / -0.0132 | no | no |
| K1xK7 | +0.0053 | [-0.0050, +0.0273] | +0.0087 / +0.0179 / -0.0028 | no | no |

**G2 verdict: FAIL** (`foldwise_pass=False`, `ci_pass=False`). Per the preregistered gate action:
E4 (E2E+prefix) is cancelled and E5 runs on **Track A** (schema features go to negative results).

## Verification of `t32_metrics.json` (downloaded artifacts)

- Tracks A **and** B present for every variant `K=1`, `K=7`, `K1xK7` (6 cells) — PASS
- `n_seeds=5`, seeds `[42, 1337, 2026, 7, 123]`; `seed_mean_macro_f1`/`seed_std_macro_f1` per cell — PASS
- `bootstrap_ci` per cell: `n_boot=2000`, `n_hosts=36`, point/low/high — PASS
- `g2_verdict`: per-fold Δ + CI per variant, criterion string, `verdict=FAIL` — PASS
- `n_rows=532712`; `metadata_missing_by_fold` empty for folds 0/1/2 — PASS
- `run_manifest.json` matches: 5 seeds, `k_grid=[1,7]`, `tracks=[A,B]`, wall 7009.75 s — PASS

## GPU ledger

- Appended one entry to `gpu_budget.json` (kept in sync with `outputs/gpu_budget.json`):
  `task_name: T32_schema_aware`, `kernel_id: mainz24/soc-agent-t32-schema-aware`,
  `status: "completed"`, `actual_hours`/`hours_spent: 1.9472`
  (= wall 7009.7544754929995 s / 3600; `gpu_hours` 3.8943 = 2×T4 × wall, informational).
- Totals after entry: `used_hours` = 29.2305, `remaining_hours` = 15.7695, `runs_count` = 24
  (`total_budget_hours` = 45.0, `manifests/T25_preregistration.md`).

## Artifacts

| File | Location |
|---|---|
| `t32_metrics.json` | `outputs/t32/t32_metrics.json` |
| `T32_RESULTS.md` | `outputs/t32/T32_RESULTS.md` |
| `run_manifest.json` | `outputs/t32/run_manifest.json` |
| `t32_oof_probabilities.npz` (51 MB, >20 MB → left in run_output) | `outputs/kaggle/t32-schema-aware/run_output/outputs/t32/t32_oof_probabilities.npz` |
| kernel log | `outputs/kaggle/t32-schema-aware/run_output/soc-agent-t32-schema-aware.log` |

Commands executed (all under `timeout 120`): `kaggle kernels status mainz24/soc-agent-t32-schema-aware`
→ `KernelWorkerStatus.COMPLETE`; `kaggle kernels output mainz24/soc-agent-t32-schema-aware
-p outputs/kaggle/t32-schema-aware/run_output` (24 files + log); artifact copy + JSON verification;
`git add -N -f outputs/` + `git add gpu_budget.json outputs/gpu_budget.json` (no commit).
