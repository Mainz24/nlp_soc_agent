# T31 `T19-Clean` Results — honest host-disjoint protocol + K1xK factorization

primary: pooled OOF macro-F1 (ensemble probability mean over 5 seeds). For single-model comparison (e.g., vs T11 LinearSVC), use `mean±std (5 seeds)` (`0.2363±0.0029` for `K=1`). CI = host-cluster bootstrap (B=2000, seed 42, 36 hosts).

> **Headline (preregistered, T25 §4):** **`K1xK7`** (`0.2436`, ≈ `K=7` `0.2438`).
> **`K1xK15`** (`0.2524`) is explicitly marked **`exploratory`** (selected from an 8-variant grid; `K=15` degrades on fold 1 to `0.2187`, acc `0.4475`).

| variant | macro-F1 | mean±std (5 seeds) | CI 95% | fold0 | fold1 | fold2 | attack-only | acc | bal-acc |
|---|---|---|---|---|---|---|---|---|---|
| K=1 (baseline) | 0.2372 | 0.2363±0.0029 | [0.1589, 0.3051] | 0.1284 | 0.2490 | 0.2964 | 0.1629 | 0.4792 | 0.2751 |
| K=3 | 0.2391 | 0.2394±0.0019 | [0.1586, 0.3095] | 0.1260 | 0.2561 | 0.3002 | 0.1649 | 0.4790 | 0.2759 |
| K=5 | 0.2418 | 0.2430±0.0020 | [0.1613, 0.3073] | 0.1313 | 0.2484 | 0.2997 | 0.1681 | 0.4777 | 0.2762 |
| K=7 | 0.2438 | 0.2453±0.0019 | [0.1627, 0.3095] | 0.1323 | 0.2490 | 0.3023 | 0.1703 | 0.4769 | 0.2766 |
| K=15 *(exploratory)* | 0.2406 | 0.2402±0.0034 | [0.1565, 0.3051] | 0.1371 | 0.2187 | 0.3078 | 0.1786 | 0.4475 | 0.2624 |
| K1xK5 | 0.2418 | 0.2429±0.0020 | [0.1612, 0.3079] | 0.1311 | 0.2486 | 0.3004 | 0.1680 | 0.4788 | 0.2768 |
| **K1xK7 (primary)** | **0.2436** | **0.2450±0.0023** | [0.1623, 0.3101] | 0.1318 | 0.2490 | 0.3032 | 0.1701 | 0.4781 | 0.2772 |
| K1xK15 *(exploratory)* | 0.2524 | 0.2521±0.0029 | [0.1695, 0.3177] | 0.1364 | 0.2590 | 0.3095 | 0.1801 | 0.4783 | 0.2829 |

## Paired delta vs K=1 baseline (host-cluster bootstrap + Bonferroni, M1)
Exact numbers saved in `outputs/t31/remediation_m1_m4_paired_bootstrap.json`.

| comparison | status | Δ | CI 95% (raw) | Bonferroni m=3 (98.33% CI) | Bonferroni m=8 (99.38% CI) | p (two-sided) |
|---|---|---:|---|---|---|---|
| K1xK5 − K=1 | planned | +0.0045 | [−0.0008, +0.0061] | [−0.0015, +0.0064] | [−0.0027, +0.0068] | 0.1020 |
| **K1xK7 − K=1** | **preregistered primary** | +0.0064 | [+0.0001, +0.0087] | [−0.0010, +0.0091] | [−0.0028, +0.0096] | 0.0440 |
| K1xK15 − K=1 | *exploratory* | +0.0152 | [+0.0049, +0.0199] | [+0.0024, +0.0236] | [−0.0002, +0.0268] | 0.0080 |

Note: At `K=7`, `K1xK7` (0.2436) ≈ `K=7` (0.2438) — the gain over `K=1` comes from `K` (windowing), not factorization. Factorization only helps at `K=15` (0.2406 → 0.2524), which is an exploratory variant.

## Paired delta vs T11 LinearSVC baseline (host-cluster bootstrap, M4)
Exact `idx`/`y_true`/`fold` alignment verified (`n_rows=532,712`, `n_hosts=36`, `B=2000`, `seed=42`). Note: T11 ran **before G0** (without `mask_lab_markers`) and is a **single model** (not a 5-seed ensemble).

| comparison | T11 point | T31 pooled | Δ (T31 − T11) | CI 95% | p (two-sided) |
|---|---:|---:|---:|---|---:|
| T31.K=1 − T11.A.SVC | 0.2361 | 0.2372 | +0.0012 | [−0.0761, +0.0800] | 0.8450 |
| T31.K=1 − T11.B.SVC | 0.2366 | 0.2372 | +0.0007 | [−0.0749, +0.0805] | 0.8430 |
| T31.K1xK7 − T11.A.SVC | 0.2361 | 0.2436 | +0.0075 | [−0.0693, +0.0825] | 0.7490 |
| T31.K1xK7 − T11.B.SVC | 0.2366 | 0.2436 | +0.0070 | [−0.0682, +0.0829] | 0.7500 |
| T31.K1xK15 − T11.A.SVC | 0.2361 | 0.2524 | +0.0164 | [−0.0591, +0.0897] | 0.6280 |
| T31.K1xK15 − T11.B.SVC | 0.2366 | 0.2524 | +0.0159 | [−0.0582, +0.0890] | 0.6270 |

**Takeaway (M4):** Due to divergent per-fold profiles across the 36 hosts (T11 `0.12/0.18/0.34` vs T31 `0.13/0.25/0.30`), none of the T31 variants achieve a statistically significant paired host-cluster gain over TF-IDF + LinearSVC.
