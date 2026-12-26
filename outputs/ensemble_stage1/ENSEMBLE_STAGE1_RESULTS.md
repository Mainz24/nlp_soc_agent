# T22 Stage 1 — Zero-Training Logit Ensemble Results

## 1. Protocol & Data Integrity
- **Split & Isolation:** 3-fold host-grouped CV (`SGKF host-3`, 36 hosts, strict 0% host leakage). Fold-$f$ base predictions come solely from fold-$f$ models that never saw fold-$f$ hosts.
- **Meta-CV Protocol:** Strict **leave-one-fold-out meta-CV**. For each held-out fold $f \in \{0, 1, 2\}$, all temperatures, weights, stacker coefficients, additive biases, and inner hyperparameters (`C`, `class_weight`, `λ`) are fit **exclusively on the other two folds** (with inner 2-fold LOO for C3 and C4). No in-sample refit is used.
- **Integrity Verified:** 5 members (`minilm`, `secbert`, `t19_k1`, `t19_k5`, `t19_k7`); unique `idx` in `[0, 532711]`; identical `y_true` and `fold` on inner join; finite `n×8` probabilities summing to `1 ± 1e-5`; `argmax(proba) == y_pred` on 100% of rows.
- **Common Evaluation Set (`n_common`):** **532,507** rows (205 fold/recording boundary rows absent in `t19_k7`, 141 in `t19_k5`). Fold sizes on common set: Fold 0 = 194,539, Fold 1 = 188,392, Fold 2 = 149,576.

## 2. Baseline Reproduction (Full Rows vs Common Rows)
| Member | Full Rows | Full Macro-F1 | Ref Macro-F1 (|Δ|) | Full Weighted-F1 | Full Acc | Ref Acc (|Δ|) | Common Macro-F1 | Common Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `minilm` | 532,712 | 0.21015 | 0.21015 (3.8e-06) | 0.35332 | 0.42971 | 0.42971 (3.1e-06) | 0.21013 | 0.42970 |
| `secbert` | 532,712 | 0.21480 | 0.21480 (2.6e-06) | 0.35258 | 0.42494 | 0.42494 (2.6e-06) | 0.21466 | 0.42490 |
| `t19_k1` | 532,712 | 0.23461 | 0.23461 (1.5e-07) | 0.37742 | 0.46608 | 0.46608 (7.7e-07) | 0.23448 | 0.46604 |
| `t19_k5` | 532,571 | 0.23043 | 0.23043 (3.7e-06) | 0.36486 | 0.42508 | 0.42508 (5.3e-07) | 0.23038 | 0.42506 |
| `t19_k7` | 532,507 | 0.22918 | 0.22918 (7.6e-07) | 0.36286 | 0.41347 | 0.41347 (4.4e-06) | 0.22918 | 0.41347 |

## 3. Nested Leave-One-Fold-Out Combiner Comparison (`n_common` = 532,507)
| Model / Combiner | Fold 0 Macro-F1 | Fold 1 Macro-F1 | Fold 2 Macro-F1 | Pooled Macro-F1 | Δ vs `t19_k1` | Pooled Weighted-F1 | Pooled Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `t19_k1` (best single) | 0.13654 | 0.24898 | 0.28319 | 0.23448 | +0.00000 | 0.37735 | 0.46604 |
| `C1` | 0.13444 | 0.20415 | 0.29940 | **0.22745** | -0.00704 | 0.36798 | 0.43552 |
| `C2` **(best)** | 0.12646 | 0.24898 | 0.28319 | **0.23079** | -0.00369 | 0.37945 | 0.46758 |
| `C3` | 0.10794 | 0.19306 | 0.19038 | **0.16959** | -0.06490 | 0.21425 | 0.21717 |
| `C4` | 0.12401 | 0.24785 | 0.22551 | **0.21827** | -0.01621 | 0.36170 | 0.43643 |

## 4. Fitted Meta-Parameters per Held-Out Fold (Fit on Other 2 Folds Only)
### R04 Individual Member Temperatures $T_m$ & C2 Joint Weights $w_m$ / Temperatures $T_m$
| Held-Out Fold | Param Set | `minilm` | `secbert` | `t19_k1` | `t19_k5` | `t19_k7` |
|---|---|---:|---:|---:|---:|---:|
| Fold 0 | R04 $T_m$ (ind.) | 1.9094 | 2.1778 | 2.1288 | 2.4451 | 2.6402 |
| Fold 0 | C2 $w_m$ (joint) | 0.4298 | 0.0000 | 0.2792 | 0.0000 | 0.2910 |
| Fold 0 | C2 $T_m$ (joint) | 1.6774 | 2.1252 | 1.9803 | 2.4016 | 2.5364 |
| Fold 1 | R04 $T_m$ (ind.) | 5.2791 | 4.9935 | 3.9427 | 4.6948 | 5.1609 |
| Fold 1 | C2 $w_m$ (joint) | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| Fold 1 | C2 $T_m$ (joint) | 5.2891 | 4.9985 | 3.9427 | 4.6941 | 5.1611 |
| Fold 2 | R04 $T_m$ (ind.) | 4.3001 | 4.1730 | 3.4250 | 3.7975 | 4.3068 |
| Fold 2 | C2 $w_m$ (joint) | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| Fold 2 | C2 $T_m$ (joint) | 4.3113 | 4.1774 | 3.4250 | 3.7897 | 4.3015 |

### C3 & C4 Nested Hyperparameters & C4 Additive Class Biases
| Held-Out Fold | C3 Chosen `C` | C3 `class_weight` | C3 Block Norms (`minilm`/`secbert`/`k1`/`k5`/`k7`) | C4 Chosen `λ` | C4 Train Macro-F1 |
|---|---:|---|---|---:|---:|
| Fold 0 | 0.01 | `balanced` | `4.32/5.27/3.48/3.86/3.70` | 0.05 | 0.28843 |
| Fold 1 | 0.01 | `balanced` | `7.64/6.94/5.72/5.67/4.17` | 0.2 | 0.21952 |
| Fold 2 | 0.1 | `balanced` | `10.85/7.62/5.85/6.00/6.63` | 0.05 | 0.23431 |

| Held-Out Fold | `execution` | `persistence` | `privilege-escalation` | `defense-evasion` | `credential-access` | `discovery` | `lateral-movement` | `benign` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fold 0 C4 $b_c$ | +0.1093 | -0.0776 | -0.0020 | -0.0708 | -0.0554 | -0.0542 | +0.0885 | +0.0622 |
| Fold 1 C4 $b_c$ | +0.0443 | -0.0130 | +0.0148 | -0.0166 | -0.0185 | -0.0492 | +0.0415 | -0.0034 |
| Fold 2 C4 $b_c$ | -0.3415 | +0.0772 | +0.0758 | -0.0628 | +0.0963 | +0.0188 | +0.1065 | +0.0297 |

## 5. Per-Class Pooled OOF Comparison (`C2` vs `t19_k1`, `n_common` = 532,507)
| ID | Tactic Class | Support | `t19_k1` F1 | `C2` F1 | ΔF1 | `C2` Prec | `C2` Rec |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `execution` | 51,015 | 0.04079 | 0.05037 | +0.00958 | 0.06145 | 0.04267 |
| 1 | `persistence` | 119,721 | 0.07125 | 0.08011 | +0.00886 | 0.21819 | 0.04906 |
| 2 | `privilege-escalation` | 12,753 | 0.04482 | 0.03152 | -0.01330 | 0.02959 | 0.03372 |
| 3 | `defense-evasion` | 157,378 | 0.65854 | 0.66141 | +0.00287 | 0.53024 | 0.87880 |
| 4 | `credential-access` | 38,474 | 0.13458 | 0.13501 | +0.00043 | 0.20974 | 0.09955 |
| 5 | `discovery` | 5,242 | 0.06809 | 0.03652 | -0.03157 | 0.10890 | 0.02194 |
| 6 | `lateral-movement` | 48,196 | 0.09625 | 0.09484 | -0.00141 | 0.14047 | 0.07158 |
| 7 | `benign` | 99,728 | 0.76154 | 0.75652 | -0.00502 | 0.62821 | 0.95070 |

## 6. Statistical Significance (`C2` vs `t19_k1` on Common Rows)
- **Paired Row-Level Bootstrap (1,000 resamples, `seed=42`):** observed Δmacro-F1 = **-0.00369**, bootstrap mean = `-0.00369` (SD `0.00043`), 95% percentile CI = **`[-0.00457, -0.00289]`**, two-sided $p = 0$.
- **McNemar Discordant Counts:** both correct = `246,526`, `C2`-only correct ($n_{10}$) = **`2,465`**, `t19_k1`-only correct ($n_{01}$) = **`1,643`**, both wrong = `281,873` (net correct Δ = `+822`, exact binomial $p = 8.341e-38$, continuity-corrected $\chi^2 = 164.08$).
- **Independence Caveat:** Paired row-level bootstrap CIs and McNemar p-values assume row independence; because telemetry events are temporally correlated within 36 hosts, effective sample size is much smaller than n_common and CIs/p-values are anticonservative.

## 7. Verdict
- **NEGATIVE RESULT (NO IMPROVEMENT OVER `t19_k1`; BELOW +0.015..+0.035 PROJECTION):** Every nested combiner underperforms `t19_k1` (`0.23448` common / `0.23461` full); the best combiner `C2` scores **0.23079** (**Δ = -0.00369** on common rows).
- **Diagnosis:** The research projection (`+0.015..+0.035` macro-F1) reflects benchmarks with i.i.d. or balanced domain splits. Under 3-fold host-isolated CV across 36 skewed lab hosts (severe host-tactic confounding and 10× prior shift between folds), three of the five members (`t19_k1`, `t19_k5`, `t19_k7`) share the same frozen fold-specific SecBERT encoder, and meta-weights/class biases learned on 2 folds face sharp target-prior shift on the held-out fold.

## 8. Execution Evidence
- **Command:** `python main.py`
- **Wall Time:** `961.28 s` (pure CPU, seed `42`, `1000` bootstrap resamples)
