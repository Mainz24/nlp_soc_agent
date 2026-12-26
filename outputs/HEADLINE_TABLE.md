# Frozen Headline Results Summary (`HEADLINE_TABLE.md`)

**Freeze Metadata:** Commit `975f7ed` | Branch `feat/stage0-stage1-remediation` | Preregistration: `manifests/T25_preregistration.md` (frozen 2026-12-24) | Dataset: `tactics_v1.parquet` (`532,712` rows, `36` hosts, `8` MITRE ATT&CK tactics, host-grouped 3-fold `SGKF host-3`: `194,606 / 188,464 / 149,642`).

> **Key Finding:** Under strict host-disjoint evaluation (`0/36` hosts crossing folds) and data audit `A1–A8`, `99.22%` empty `cmdline`, `44.17%` blind DSL events, `90.22%` multi-class masked-text collisions, and `27.05%` MITRE multi-tactic technique ambiguity impose an in-sample Bayes oracle ceiling of **`0.4467`** macro-F1 (cross-fold lookup **`0.1950`** @ `0.9113` coverage). Against the classical `TF-IDF + LinearSVC` baseline (**`0.2361`** Track A / **`0.2366`** Track B), our preregistered primary neural model **`T31 K1xK7`** reaches **`0.2436`** pooled macro-F1 (`Δ = +0.0064` vs honest `T31 K=1` `0.2372`, raw 95% host-bootstrap CI `[+0.0001, +0.0087]`, `p = 0.044`, crossing `0` under Bonferroni `m=3` `[-0.0010, +0.0091]`), while the exploratory **`T31 K1xK15`** reaches **`0.2524`** (`Δ = +0.0152`, raw CI `[+0.0049, +0.0199]`, `p = 0.008`, Bonferroni `m=3` `[+0.0024, +0.0236]`, `m=8` `[-0.0002, +0.0268]`). Across all 36 hosts, paired host-cluster differences vs `T11 LinearSVC` are **not statistically significant** (`CI95 ≈ ±0.075`, `p ≥ 0.627`).

---

## 1. Master Classification & Protocol Headline Table

Primary metric: **pooled OOF macro-F1** across all `532,712` events (`3` host-disjoint folds). Confidence intervals (`CI 95%`) use host-cluster bootstrap (`B = 2000`, `36` hosts resampled within folds, `seed = 42`).

| ID / Model | Track & Representation | Seeds / Eval Mode | G0 Lab Mask | Pooled Macro-F1 | Seed Mean ± Std | Host-Cluster CI 95% | Fold 0 / Fold 1 / Fold 2 | Attack-7 Macro-F1 | Acc / Bal-Acc | Status / Gate Verdict |
|---|---|---:|:---:|---:|---:|---|---|---:|---|---|
| **Oracle (A2)** | In-sample majority vote per `mtext` | det. | pre-G0 | **0.4467** | — | — | — | — | 0.6151 / — | Bayes upper bound (`H(Y\|mtext)=1.4588` bits) |
| **Lookup (A2)** | Cross-fold exact `mtext` lookup | det. | pre-G0 | **0.1950** | — | — | — | — | *(cov 0.9113)* | Memorization floor across unseen hosts |
| **T11 A.LR** | Track A: TF-IDF + LogisticRegression | 1 (single) | no | **0.0723** | — | `[0.0065, 0.1729]` | `0.0049 / 0.0425 / 0.0822` | 0.0565 | `0.0828 / 0.0979` | Classical linear baseline (CPU) |
| **T11 B.LR** | Track B: TF-IDF (+schema) + LogisticRegression | 1 (single) | no | **0.1352** | — | `[0.0518, 0.1996]` | `0.0901 / 0.0173 / 0.1450` | 0.1020 | `0.2037 / 0.1427` | Classical linear baseline (CPU) |
| **T11 A.SVC** | Track A: TF-IDF + LinearSVC | 1 (single) | no | **0.2361** | — | `[0.1398, 0.3372]` | `0.1225 / 0.1790 / 0.3408` | 0.1627 | `0.3269 / 0.2665` | Strong classical baseline (`68,424` uniq train) |
| **T11 B.SVC** | Track B: TF-IDF (+schema) + LinearSVC | 1 (single) | no | **0.2366** | — | `[0.1426, 0.3374]` | `0.1228 / 0.1757 / 0.3399` | 0.1634 | `0.3269 / 0.2642` | Strong classical baseline (`70,138` uniq train) |
| **T17 MiniLM V2** | Track A: MiniLM-L6 E2E fine-tune | 1 (single) | no | **0.2102** | — | — | `0.1056 / 0.1793 / 0.2959` | — | `0.4297` / — | D1–D5 `SGKF host-3` E2E baseline |
| **T18 SecBERT v6** | Track A: `jackaduma/SecBERT` E2E | 1 (single) | no | **0.2148** | — | — | `0.1323 / 0.1800 / 0.2806` | 0.1551 | `0.4249` / — | Fold-specific frozen backbone source (`6.65h`) |
| **T19 K=1**† | Track A: Frozen SecBERT (768d) + Agg (`K=1`) | 1 (single) | no | *0.2346*† | — | — | `0.1369 / 0.2491 / 0.2832` | 0.1593 | `0.4661` / — | †*Legacy: epoch selected on outer fold (P1)* |
| **T31 K=1** | Track A: Frozen SecBERT (768d) + Agg (`K=1`) | 5 (ens / mean) | **yes** | **0.2372** | `0.2363±0.0029` | `[0.1589, 0.3051]` | `0.1284 / 0.2490 / 0.2964` | 0.1629 | `0.4792 / 0.2751` | **Honest neural baseline** (`T19-Clean`) |
| **T31 K=7** | Track A: Frozen SecBERT (768d) + Agg (`K=7`) | 5 (ens / mean) | **yes** | **0.2438** | `0.2453±0.0019` | `[0.1627, 0.3095]` | `0.1323 / 0.2490 / 0.3023` | 0.1703 | `0.4769 / 0.2766` | Unfactorized 7-event left-padded window |
| **T31 K1xK7** | Track A: 0-param factorized `P_K1(benign) × P_K7(c\|att)` | 5 (ens / mean) | **yes** | **0.2436** | `0.2450±0.0023` | `[0.1623, 0.3101]` | `0.1318 / 0.2490 / 0.3032` | 0.1701 | `0.4781 / 0.2772` | **Preregistered primary** (G1 raw PASS, Bonf `m=3` NS) |
| **T31 K1xK15** | Track A: 0-param factorized `P_K1(benign) × P_K15(c\|att)` | 5 (ens / mean) | **yes** | **0.2524** | `0.2521±0.0029` | `[0.1695, 0.3177]` | `0.1364 / 0.2590 / 0.3095` | 0.1801 | `0.4783 / 0.2829` | **Exploratory** best (8-variant grid; `K=15` alone `0.2406`) |
| **T32 A.K=1** | Track A: Frozen `SecBERT+MiniLM` (1152d), `K=1` | 5 (ens / mean) | **yes** | **0.2333** | `0.2324±0.0017` | `[0.1533, 0.3045]` | `0.1222 / 0.2482 / 0.2966` | 0.1582 | `0.4787 / 0.2730` | Control for G2 (M8: `-0.0039` seed mean vs `T31 K=1`) |
| **T32 A.K=7** | Track A: Frozen `SecBERT+MiniLM` (1152d), `K=7` | 5 (ens / mean) | **yes** | **0.2427** | `0.2408±0.0048` | `[0.1608, 0.3100]` | `0.1272 / 0.2493 / 0.3033` | 0.1693 | `0.4768 / 0.2761` | Primary G2 control (`K=7`) |
| **T32 B.K=7** | Track B: `1152d + 64d` schema metadata emb, `K=7` | 5 (ens / mean) | **yes** | **0.2364** | `0.2357±0.0025` | `[0.1554, 0.3031]` | `0.1363 / 0.2361 / 0.2901` | 0.1740 | `0.4488 / 0.2604` | **G2 FAIL** (`Δ = -0.0063` vs `A.K=7`; E4 cancelled) |
| **T32 B.K1xK7** | Track B: `1152d + 64d` schema emb, `K1xK7` | 5 (ens / mean) | **yes** | **0.2481** | `0.2459±0.0024` | `[0.1663, 0.3167]` | `0.1359 / 0.2673 / 0.3015` | 0.1757 | `0.4798 / 0.2810` | Secondary G2 cell (`Δ = +0.0053`, CI `[-0.0050, +0.0273]`) |

**Methodological notes (M3, M6, M8):**
- **M6 (Ensemble vs single-model):** `T31` and `T32` primary pooled numbers evaluate the 5-seed probability average (`seeds = [42, 1337, 2026, 7, 123]`). For single-seed apples-to-apples comparison against `T11 LinearSVC` (`0.2361 / 0.2366`), use `Seed Mean ± Std` (`T31 K=1`: `0.2363 ± 0.0029`).
- **M8 (`T32 A.K=1 = 0.2333` vs `T31 K=1 = 0.2372`):** Not a rerun discrepancy — `T31` uses `SecBERT-only` (`768-d`), whereas `T32` Track A concatenates `SecBERT + MiniLM` (`1152-d`). Comparing 5-seed means (`0.2363 ± 0.0029` vs `0.2324 ± 0.0017`, `−0.0039`, `~2.6 SE` over 5 seeds) shows that adding unadapted `MiniLM` features slightly degrades `K=1` and inflates the apparent intra-`T32` `K1xK7` jump (`+0.0095` in `T32 A` vs `+0.0064` in `T31`).
- **M3 (Encoder overlap & mask shift):** Frozen fold encoders `Mainz24/secbert-soc-tactic@fold-k` (`T18`) were trained on all outer-train hosts of fold `k` (including hosts later assigned to `inner_val` in `T31`/`T32`) and prior to G0 `mask_lab_markers`. Outer test folds remain strictly unseen (`0` host overlap).

---

## 2. Paired Bootstrap Comparisons (`T31` Factorization, `T31` vs `T11`, and `T32` G2 Gate)

Source: `outputs/t31/remediation_m1_m4_paired_bootstrap.json` and `outputs/t32/t32_metrics.json` (`B = 2000`, `36` hosts, `seed = 42`). Note: `outputs/t31/t31_metrics.json` (`delta_vs_k1`) differs in the 4th decimal for two resampled values (`K1×K5−K1 = +0.0046`, `K1×K15` raw `ci_low = +0.0048`) due to separate bootstrap resampling; this table consistently uses `remediation_m1_m4_paired_bootstrap.json`.

| Comparison | Regime / Gate | Point A | Point B | Paired Δ (`B − A`) | Raw CI 95% | Bonferroni `m=3` (98.33%) | Bonferroni `m=8` (99.38%) | Two-Sided `p` | Interpretation |
|---|---|---:|---:|---:|---|---|---|---:|---|
| `T31 K1xK5 − T31 K=1` | Planned (`G1`) | 0.2372 | 0.2418 | **+0.0045** | `[-0.0008, +0.0061]` | `[-0.0015, +0.0064]` | `[-0.0027, +0.0068]` | 0.1020 | Not significant (`K=5` alone is `0.2418`) |
| **`T31 K1xK7 − T31 K=1`** | **Preregistered primary (`G1`)** | 0.2372 | 0.2436 | **+0.0064** | **`[+0.0001, +0.0087]`** | **`[-0.0010, +0.0091]`** | `[-0.0028, +0.0096]` | **0.0440** | Raw CI > 0 (`3/3` folds +), **crosses 0 at Bonf `m=3`**; gain is from `K=7` (`0.2438`) |
| **`T31 K1xK15 − T31 K=1`** | **Exploratory (`M1`)** | 0.2372 | 0.2524 | **+0.0152** | **`[+0.0049, +0.0199]`** | **`[+0.0024, +0.0236]`** | `[-0.0002, +0.0268]` | **0.0080** | Survives Bonf `m=3`, touches `0` at `m=8`; fixes `K=15` Fold-1 drop (`0.2187 → 0.2590`) |
| `T31 K=1 − T11 A.SVC` | Baseline check (`M4`) | 0.2361 | 0.2372 | **+0.0012** | `[-0.0761, +0.0800]` | `[-0.0852, +0.0878]` | `[-0.0883, +0.0922]` | 0.8450 | NS (divergent fold profiles: `0.12/0.18/0.34` vs `0.13/0.25/0.30`) |
| `T31 K=1 − T11 B.SVC` | Baseline check (`M4`) | 0.2366 | 0.2372 | **+0.0007** | `[-0.0749, +0.0805]` | `[-0.0838, +0.0883]` | `[-0.0873, +0.0916]` | 0.8430 | NS |
| `T31 K1xK7 − T11 A.SVC` | Primary vs classical (`M4`) | 0.2361 | 0.2436 | **+0.0075** | `[-0.0693, +0.0825]` | `[-0.0768, +0.0908]` | `[-0.0820, +0.0952]` | 0.7490 | NS across 36 host clusters |
| `T31 K1xK7 − T11 B.SVC` | Primary vs classical (`M4`) | 0.2366 | 0.2436 | **+0.0070** | `[-0.0682, +0.0829]` | `[-0.0764, +0.0906]` | `[-0.0799, +0.0960]` | 0.7500 | NS across 36 host clusters |
| `T31 K1xK15 − T11 A.SVC` | Exploratory vs classical (`M4`) | 0.2361 | 0.2524 | **+0.0164** | `[-0.0591, +0.0897]` | `[-0.0671, +0.0969]` | `[-0.0731, +0.1015]` | 0.6280 | NS across 36 host clusters |
| `T31 K1xK15 − T11 B.SVC` | Exploratory vs classical (`M4`) | 0.2366 | 0.2524 | **+0.0159** | `[-0.0582, +0.0890]` | `[-0.0660, +0.0971]` | `[-0.0713, +0.1015]` | 0.6270 | NS across 36 host clusters |
| `T32 B.K=1 − T32 A.K=1` | Schema A/B (`G2`) | 0.2333 | 0.2346 | **+0.0013** | `[-0.0023, +0.0086]` | — | — | — | Fold Δ: `+0.0041 / +0.0040 / -0.0014` (FAIL) |
| **`T32 B.K=7 − T32 A.K=7`** | **Primary Schema Gate (`G2`)** | 0.2427 | 0.2364 | **−0.0063** | **`[-0.0411, +0.0198]`** | — | — | — | Fold Δ: `+0.0090 / -0.0133 / -0.0132` (**G2 FAIL**, E4 cancelled) |
| `T32 B.K1xK7 − T32 A.K1xK7` | Schema A/B (`G2`) | 0.2428 | 0.2481 | **+0.0053** | `[-0.0050, +0.0273]` | — | — | — | Fold Δ: `+0.0087 / +0.0179 / -0.0028` (FAIL) |

---

## 3. Dataset & Data Audit Summary (`A1–A8`)

Source: `outputs/audit/data_audit_a1_a8.json` and `T26_T28_RUN_REPORT.md` (`n_rows = 532,712`, `36` hosts, `8` tactics).

| Audit ID | Dimension | Verified Metric | Implications / Gate Action |
|---|---|---|---|
| **A1** | Empty telemetry fields | `cmdline` empty **`99.22%`** (`0.992238`); `image` empty **`44.17%`** (`0.441681`); all-3 empty **`44.17%`** (Sysmon EID `10` = `232,320` rows, `100%` empty) | Almost zero command-line lexical signal; nearly half of rows carry no process path/cmdline |
| **A2** | Masked-text (`mtext`) collisions & ceiling | `20,713` unique `mtext`; **`90.22%`** rows in multi-class collision buckets (top-2 buckets **`63.43%`**); `H(Y\|mtext) = 1.4588` bits; Bayes oracle **`0.4467`** (acc `0.6151`); cross-fold lookup **`0.1950`** @ **`0.9113`** coverage | Irreducible single-event label ambiguity caps any memoryless `mtext` classifier at `0.4467` |
| **A3** | MITRE ATT&CK multi-tactic ambiguity | `57` techniques, `15` map to `≥2` tactics; **`27.05%`** conflicting rows (`T1021.003` `9.73%`, `T1053.005` `6.85%`, `T1047` `3.00%`) | Single-label tactic projection inherits ontology overlap (`execution` / `lateral-movement` / `persistence`) |
| **A4** | Recording-level benign overlap | `301` attack recordings (`1.43` mean tactics, median `1.0`); **`26.01%`** of attack-recording rows match top-50 benign `mtext` | Background OS noise inside attack recordings shares identical templates with benign hosts |
| **A5** | Host concentration & prior skew | Top-1 host (`workstation5.theshire.local`, `190,402` rows) **`35.74%`**; top-3 hosts **`72.01%`**; max/min host prior ratio **`525.0×`** (`benign`) | Severe domain shift across hosts; motivates host-tempered weights `w ∝ N_host^(-0.5)` and unweighted ERM |
| **A6** | Blind DSL share by class | Overall **`44.17%`** blind (`benign` `0.00%`, `defense-evasion` `78.46%`, `discovery` `72.72%`, `credential-access` `65.15%`) | Structural correlation between empty fields and specific attack recordings |
| **A7** | Host-grouped 3-fold split (`SGKF host-3`) | Fold 0: **`194,606`** (`12` hosts, ratio `42.4×`); Fold 1: **`188,464`** (`12` hosts, `186.0×`); Fold 2: **`149,642`** (`12` hosts, `21.9×`) | `0/36` host leakage (vs `recording_id` 5-fold split leaking `20/36` hosts = `94.12%` val rows) |
| **A8** | Residual lab-environment markers | **`0.7407%`** of rows (`3,946` rows; `defense-evasion` `2.50%`; `pedro` `3,963` matches, `workstation6` `16` matches) | **G0 TRIGGERED** (`> 0.5%` threshold): in-memory `mask_lab_markers` enabled in `T31` and `T32` |

---

## 4. Downstream NLG Incident Brief Evaluation (`R22` / `R23`)

Source: `outputs/nlg/r23_auto_metrics.json` and `outputs/t31/remediation_m1_m4_paired_bootstrap.json` (`n = 30` stratified `T19 K=1` Fold-0 OOF samples; generator `google/gemini-3.5-flash-lite`; `14,309` total tokens, `477.0` mean tokens/brief).

| Metric | Count / Value | Share / Scalar | Wilson 95% CI | Assessment |
|---|---:|---:|---|---|
| **Schema validity** (`IncidentBrief` JSON) | `30 / 30` | `1.000` | `[0.8865, 1.0000]` | 100% structurally valid (`28/30` attempt 1, `2/30` attempt 2) |
| **Tactic assertion consistency** (`brief.tactic == y_pred`) | `30 / 30` | `1.000` | `[0.8865, 1.0000]` | Enforced by validator (`R03` constructive check) |
| **Briefs with hallucinated entities** | `0 / 30` | `0.000` | `[0.0000, 0.1135]` | `0 / 88` extracted entities absent from source event |
| **Verbatim evidence substring grounding** | `61 / 61` | `1.000` | — | Enforced by validator (`2.03` evidence quotes, `2.90` actions/brief) |
| **Underlying classifier accuracy on sample** | `9 / 30` | `0.300` | `[0.1666, 0.4788]` | `21 / 30` sampled briefs inherit an incorrect predicted tactic |
| **Error transfer (unhedged confident errors)** | `6 / 21` | `0.286` | `[0.1381, 0.4996]` | **Key NLG risk:** `28.6%` of wrong predictions produce unhedged prose (`11/30` = `0.367` confident overall, CI `[0.2187, 0.5449]`) |
| **Confidence–uncertainty alignment** (`Spearman ρ`) | `n = 30` | `−0.068` | — | Flat (`ρ = -0.0677` between `prob` and `#uncertainty_markers`); LLM does not hedge on low classifier probability |

---

## 5. Inference Latency (`R21`) & Compute Budget Ledger (`gpu_budget.json`)

### 5.1 Inference Latency (`outputs/LATENCY_BENCHMARK.md`, `T19_K1_fold0`, `84.71M` params, `max_len=128`)

| Device | Hardware / Precision | Batch Size | Warmup / Iters | Per-Req p50 (ms) | Per-Req p95 (ms) | Throughput (req/s) |
|---|---|---:|---:|---:|---:|---:|
| `cuda` | Tesla T4 (FP16 encoder) | `1` | `20 / 200` | **5.530** | **6.086** | **178.46** |
| `cuda` | Tesla T4 (FP16 encoder) | `32` | `10 / 50` (`1600` reqs) | **0.454** | **0.656** | **2,148.27** |
| `cpu` | Intel Xeon @ 2.00GHz (2 threads, FP32) | `1` | `20 / 200` | **35.428** | **55.058** | **26.32** |
| `cpu` | Intel Xeon @ 2.00GHz (2 threads, FP32) | `32` | `10 / 50` (`1600` reqs) | **30.993** | **35.933** | **33.61** |

*Sanity parity note:* `argmax` match against Fold-0 OOF parquet is `100.0%` (`200/200`), with max `|Δp_max| = 2.084e-3` (`> 1e-4` strict FP32 threshold) caused by FP16 encoder evaluation on CUDA.

### 5.2 Compute & GPU Ledger (`gpu_budget.json`)

- **Ledger accounting (`M5`):** `gpu_budget.json` tracks **wall-clock hours** against an internal project cap of **`45.0` wall-hours** (distinct from Kaggle's ~30 h weekly GPU quota): **`29.2305 / 45.0` wall-hours used** (`15.7695` wall-hours remaining) across **`24` logged runs** (including smoke dispatches, failed `HF_TOKEN` attempts, and full 3-fold runs).
- **Dual-GPU multiplier:** On `NvidiaTeslaT4x2` kernels, `run_manifest.json` records `gpu_hours = 2 × wall_hours` (`T31`: `2.5451` wall-h = `5.0902` GPU-h; `T32`: `1.9472` wall-h = `3.8943` GPU-h). `T26+T11` (`6.93` wall-h), `T22` (`0.27` wall-h), and `R22/R23` ran purely on CPU (`0` GPU-hours).
