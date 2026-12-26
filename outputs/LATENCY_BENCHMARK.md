# T19 K=1 (Fold-0) Inference Latency Benchmark (R21)

## Model & Protocol

- **Model:** `T19_K1_fold0` (`Mainz24/secbert-soc-tactic@fold-0` + `WindowAggregator` K=1)
- **Encoder SHA:** `1214d5d335fae13390bc7c0b46c0df58b6107078`
- **Embedded `hierarchical.py` SHA256:** `c8f03254ad8e548b66d00809beb3ed10d11dea6be002d51b6e9e999997d62cc5`
- **Parameters:** aggregator `1,256,201`, encoder `83,450,880`, total `84,707,081`
- **Input Slice:** first `200` valid fold-0 rows of `tactics_v1.parquet` (`max_len=128`)
- **Timed Path:** `tokenize -> frozen SecBERT encoder -> WindowAggregator (K=1) -> softmax` (`eval()`, `torch.no_grad()`, `torch.cuda.synchronize()` around each CUDA batch)

## Latency & Throughput Summary

| Model | Device | Batch | Warmup | N (Batches) | Total Reqs | Per-Req p50 (s) | Per-Req p95 (s) | Per-Req Mean (s) | Per-Req p50 (ms) | Per-Req p95 (ms) | Req/s | Batch Window p50 (s) | Batch Window p95 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T19_K1_fold0` | `cuda` | 1 | 20 | 200 | 200 | 0.0055 | 0.0061 | 0.0056 | 5.530 | 6.086 | 178.46 | 0.0055 | 0.0061 |
| `T19_K1_fold0` | `cuda` | 32 | 10 | 50 | 1600 | 0.0005 | 0.0007 | 0.0005 | 0.454 | 0.656 | 2148.27 | 0.0145 | 0.0210 |
| `T19_K1_fold0` | `cpu` | 1 | 20 | 200 | 200 | 0.0354 | 0.0551 | 0.0380 | 35.428 | 55.058 | 26.32 | 0.0354 | 0.0551 |
| `T19_K1_fold0` | `cpu` | 32 | 10 | 50 | 1600 | 0.0310 | 0.0359 | 0.0298 | 30.993 | 35.933 | 33.61 | 0.9918 | 1.1498 |

## Runtime Environment

- **Timestamp (UTC):** `2026-12-23T19:19:24.191799+00:00`
- **Python:** `3.13.16` (`Linux-6.18.67+-x86_64-with-glibc2.39`)
- **PyTorch / CUDA:** `torch=2.11.0+cu130`, `cuda=13.0`, `cudnn=92700`
- **Transformers:** `5.20.2`
- **GPU:** `Tesla T4` (count: `2`)
- **CPU:** `Intel(R) Xeon(R) CPU @ 2.00GHz` (logical cores: `4`, `torch_num_threads=2`)
