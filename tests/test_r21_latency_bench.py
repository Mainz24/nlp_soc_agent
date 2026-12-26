"""Targeted QA unit & offline smoke tests for R21 T19 K=1 latency benchmark."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_PATH = REPO_ROOT / "scripts" / "bench_latency_t19.py"
KERNEL_DIR = REPO_ROOT / "outputs" / "kaggle" / "t21-latency-benchmark"
KERNEL_PATH = KERNEL_DIR / "main.py"
KERNEL_META_PATH = KERNEL_DIR / "kernel-metadata.json"
DATASET_META_PATH = KERNEL_DIR / "dataset" / "dataset-metadata.json"
HIERARCHICAL_PATH = REPO_ROOT / "src" / "soc_agent" / "modeling" / "hierarchical.py"
REAL_CKPT_DIR = (
    REPO_ROOT
    / "outputs"
    / "kaggle"
    / "hierarchical-secbert-all-folds"
    / "run_output_v1"
    / "checkpoints"
    / "k1-fold-0"
)


def _load_module(name: str, path: Path, *, block_soc_agent: bool = False):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    prev_soc = sys.modules.get("soc_agent", _MISSING)
    if block_soc_agent:
        sys.modules["soc_agent"] = None  # type: ignore[assignment]
    try:
        spec.loader.exec_module(mod)
    finally:
        if block_soc_agent:
            if prev_soc is _MISSING:
                sys.modules.pop("soc_agent", None)
            else:
                sys.modules["soc_agent"] = prev_soc
    return mod


_MISSING = object()


@pytest.fixture(scope="module")
def harness():
    return _load_module("r21_bench_harness", HARNESS_PATH)


@pytest.fixture(scope="module")
def kernel():
    return _load_module("r21_kaggle_kernel", KERNEL_PATH, block_soc_agent=True)


# --- R02/R05: Percentile & req/s math ---


def test_summarize_timings_known_array_b1(harness, kernel):
    # Known batch-1 wall times: 0.1..1.0 seconds
    times = [0.1 * i for i in range(1, 11)]
    expected_p50 = round(float(np.percentile(times, 50)), 4)
    expected_p95 = round(float(np.percentile(times, 95)), 4)
    expected_mean = round(float(np.mean(times)), 4)
    expected_req_s = round(10.0 / sum(times), 4)

    for mod in (harness, kernel):
        stats = mod.summarize_timings(times, batch_size=1, warmup=20, device="cpu")
        assert stats["n"] == 10
        assert stats["count"] == 10
        assert stats["total_requests"] == 10
        assert stats["warmup"] == 20
        assert stats["p50"] == expected_p50
        assert stats["p95"] == expected_p95
        assert stats["mean"] == expected_mean
        assert stats["req_s"] == expected_req_s
        assert stats["raw"] == times
        assert stats["batch_stats"]["p50"] == expected_p50
        assert stats["batch_stats"]["p95"] == expected_p95
        assert stats["batch_stats"]["mean"] == expected_mean


def test_summarize_timings_batch32_per_request_and_throughput(harness):
    # 50 batches of constant 0.32s wall -> 0.01s per request, 1600 / 16.0 = 100.0 req/s
    batch_times = [0.32] * 50
    stats = harness.summarize_timings(batch_times, batch_size=32, warmup=10, device="cuda")

    assert stats["batch_size"] == 32
    assert stats["warmup"] == 10
    assert stats["n"] == 50
    assert stats["total_requests"] == 1600
    assert stats["p50"] == pytest.approx(0.01, abs=1e-4)
    assert stats["p95"] == pytest.approx(0.01, abs=1e-4)
    assert stats["mean"] == pytest.approx(0.01, abs=1e-4)
    assert stats["req_s"] == pytest.approx(100.0, abs=1e-4)
    assert stats["batch_stats"]["p50"] == pytest.approx(0.32, abs=1e-4)
    assert stats["batch_stats"]["p95"] == pytest.approx(0.32, abs=1e-4)
    assert stats["batch_stats"]["count"] == 50
    assert len(stats["raw"]) == 50
    assert len(stats["raw_batch_seconds"]) == 50
    assert stats["raw"][0] == pytest.approx(0.01)


def test_compute_throughput_edge_cases(harness):
    assert harness.compute_throughput_req_s(0, 32, 1.0) == 0.0
    assert harness.compute_throughput_req_s(50, 0, 1.0) == 0.0
    assert harness.compute_throughput_req_s(50, 32, 0.0) == 0.0
    assert harness.compute_throughput_req_s(200, 1, 2.5) == 80.0


# --- R02/R04: Protocol configuration & device/batch parsing ---


def test_protocol_defaults_and_overrides(harness, kernel):
    for mod in (harness, kernel):
        assert mod.get_protocol_for_batch_size(1) == {"warmup": 20, "n_iters": 200}
        assert mod.get_protocol_for_batch_size(32) == {"warmup": 10, "n_iters": 50}
        assert mod.get_protocol_for_batch_size(1, warmup_override=2, n_iters_override=5) == {
            "warmup": 2,
            "n_iters": 5,
        }
        assert mod.get_protocol_for_batch_size(8, warmup_override=1, n_iters_override=3) == {
            "warmup": 1,
            "n_iters": 3,
        }
        with pytest.raises(ValueError):
            mod.get_protocol_for_batch_size(8)
        with pytest.raises(ValueError):
            mod.get_protocol_for_batch_size(1, warmup_override=-1)
        with pytest.raises(ValueError):
            mod.get_protocol_for_batch_size(1, n_iters_override=0)


def test_parse_devices_and_batch_sizes(harness):
    assert harness.parse_batch_sizes("1,32") == [1, 32]
    assert harness.parse_batch_sizes("1, 32, 1") == [1, 32]
    with pytest.raises(ValueError):
        harness.parse_batch_sizes("")
    with pytest.raises(ValueError):
        harness.parse_batch_sizes("0")

    assert harness.parse_devices("auto", cuda_available=True) == ["cuda", "cpu"]
    assert harness.parse_devices("auto", cuda_available=False) == ["cpu"]
    assert harness.parse_devices("cpu,cpu", cuda_available=False) == ["cpu"]
    with pytest.raises(RuntimeError):
        harness.parse_devices("cuda", cuda_available=False)
    with pytest.raises(ValueError):
        harness.parse_devices("tpu", cuda_available=False)


# --- R01: Argparse CLI ---


def test_harness_argparse_defaults_and_aliases(harness):
    parser = harness.build_arg_parser()
    args = parser.parse_args(["--tactics-parquet", "data/tactics_v1.parquet"])
    assert args.input_parquet == Path("data/tactics_v1.parquet")
    assert args.n_samples == 200
    assert args.devices == "auto"
    assert args.batch_sizes == "1,32"
    assert args.hf_token_env == "HF_TOKEN"
    assert args.max_len == 128

    args2 = parser.parse_args(
        [
            "--input-parquet",
            "a.parquet",
            "--checkpoint-dir",
            "ckpt/",
            "--devices",
            "cpu,cuda",
            "--batch-sizes",
            "1,32",
            "--out-json",
            "out.json",
            "--n-samples",
            "50",
            "--max-len",
            "64",
            "--warmup",
            "1",
            "--n-iters",
            "4",
        ]
    )
    assert args2.checkpoint_dir == Path("ckpt/")
    assert args2.devices == "cpu,cuda"
    assert args2.out_json == Path("out.json")
    assert args2.n_samples == 50
    assert args2.max_len == 64
    assert args2.warmup == 1
    assert args2.n_iters == 4


# --- R04: Embedded module SHA256 integrity & zero soc_agent imports ---


def test_embedded_hierarchical_sha256_matches_source(harness, kernel):
    actual_sha = harness.compute_hierarchical_sha256(HIERARCHICAL_PATH)
    assert actual_sha == harness.EXPECTED_HIERARCHICAL_SHA256
    assert kernel.EXPECTED_HIERARCHICAL_SHA256 == actual_sha
    assert kernel.verify_embedded_hierarchical_sha256() == actual_sha
    assert kernel.EMBEDDED_HIERARCHICAL_SOURCE == HIERARCHICAL_PATH.read_text(encoding="utf-8")

    # Tampered source must fail verification
    with pytest.raises((AssertionError, ValueError)):
        kernel.verify_embedded_hierarchical_sha256(
            kernel.EMBEDDED_HIERARCHICAL_SOURCE + "\n# tamper",
            actual_sha,
        )


def test_kernel_has_no_soc_agent_imports():
    import ast

    tree = ast.parse(KERNEL_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("soc_agent"), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("soc_agent"), node.module


# --- R04/R05/R06: Kaggle metadata & input resolution ---


def test_kernel_and_dataset_metadata():
    km = json.loads(KERNEL_META_PATH.read_text(encoding="utf-8"))
    assert km["id"] == "mainz24/soc-agent-t19-latency-bench"
    assert km["title"] == "SOC Agent T19 Latency Bench"
    assert km["code_file"] == "main.py"
    assert km["language"] == "python"
    assert km["kernel_type"] == "script"
    assert km["is_private"] is True
    assert km["enable_gpu"] is True
    assert km["machine_shape"] == "NvidiaTeslaT4"
    assert km["enable_internet"] is True
    assert km["dataset_sources"] == [
        "mainz24/soc-dsl-parquet",
        "mainz24/soc-agent-t19-checkpoints",
    ]
    assert km["competition_sources"] == []
    assert km["kernel_sources"] == []
    assert km["model_sources"] == []

    dm = json.loads(DATASET_META_PATH.read_text(encoding="utf-8"))
    assert dm["id"] == "mainz24/soc-agent-t19-checkpoints"
    assert dm["title"] == "SOC agent T19 checkpoints"
    assert dm["isPrivate"] is True
    assert dm["licenses"] == [{"name": "other"}]


def test_kernel_resolve_inputs_and_missing_token(kernel, tmp_path, monkeypatch):
    # Missing files produce informative error listing discovered entries
    (tmp_path / "unexpected.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="unexpected.txt"):
        kernel.resolve_kaggle_inputs(tmp_path)

    # Valid layout under /kaggle/input-like tree
    pq = tmp_path / "ds1" / "tactics_v1.parquet"
    pq.parent.mkdir(parents=True)
    pq.write_bytes(b"PAR1")
    ckpt = tmp_path / "ds2" / "k1-fold-0"
    ckpt.mkdir(parents=True)
    for fname in ("aggregator.pt", "config.json", "encoder_reference.json"):
        (ckpt / fname).write_bytes(b"{}")

    found_pq, found_ckpt = kernel.resolve_kaggle_inputs(tmp_path)
    assert found_pq == pq
    assert found_ckpt == ckpt

    # Missing HF_TOKEN must fail fast (not silently skip)
    monkeypatch.delenv("HF_TOKEN_R21_TEST_MISSING", raising=False)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)
    with pytest.raises(RuntimeError, match="HF_TOKEN_R21_TEST_MISSING"):
        kernel.resolve_hf_token("HF_TOKEN_R21_TEST_MISSING")


# --- R01/R02: Sample selection helper ---


def test_select_fold0_samples_ordering_and_filtering(harness, kernel):
    df = pd.DataFrame(
        {
            "idx": [50, 10, 20, 5, 30, 40],
            "text": [
                "evt host=srv1.corp ok",
                "   ",  # invalid empty text
                "evt host=srv2.corp a",
                "evt host=srv0.corp first",
                None,  # invalid NaN text
                "evt host=srv3.corp nonfold0",
            ],
            "fold": [0, 0, 0, 0, 0, 1],
            "label_id": [1, 2, 3, 4, 5, 6],
            "host": ["srv1.corp", "srv9.corp", "srv2.corp", "srv0.corp", "srv8.corp", "srv3.corp"],
            "ts": [1, 2, 3, 4, 5, 6],
        }
    )

    for mod in (harness, kernel):
        selected = mod.select_fold0_samples(df, n_samples=2, mask_host=True)
        assert [r["idx"] for r in selected] == [5, 20]
        assert "<HOST>" in selected[0]["text"]
        assert "srv0.corp" not in selected[0]["text"]
        assert selected[0]["label_id"] == 4

        with pytest.raises(ValueError):
            mod.select_fold0_samples(df, n_samples=10)


# --- R03: OOF sanity comparison helper ---


def test_verify_oof_sanity_pass_and_fail(harness):
    sample_preds = [
        {"idx": 10, "y_pred": 0, "max_prob": 0.80005},
        {"idx": 20, "y_pred": 2, "max_prob": 0.90000},
    ]
    oof_df = pd.DataFrame(
        {
            "k": [1, 1, 5],
            "fold": [0, 0, 0],
            "idx": [10, 20, 10],
            "y_pred": [0, 2, 1],
            "proba": [[0.8, 0.2, 0.0], [0.05, 0.05, 0.9], [0.1, 0.8, 0.1]],
        }
    )
    ok = harness.verify_oof_sanity(sample_preds, oof_df, k=1, fold=0)
    assert ok["passed"] is True
    assert ok["n_compared"] == 2
    assert ok["argmax_match_rate"] == 1.0
    assert ok["max_abs_max_prob_diff"] <= 1e-4

    bad_preds = [
        {"idx": 10, "y_pred": 1, "max_prob": 0.802},
        {"idx": 20, "y_pred": 2, "max_prob": 0.9},
    ]
    bad = harness.verify_oof_sanity(bad_preds, oof_df, k=1, fold=0)
    assert bad["passed"] is False
    assert bad["argmax_match_rate"] == 0.5


# --- R02/R03/R04: Tiny offline CPU smoke (no network, no encoder download, <200 reqs) ---


class _DummyTokenizer:
    def __call__(self, texts, padding=True, truncation=True, max_length=128, return_tensors="pt"):
        bsz = len(texts)
        seq = min(4, max_length)
        return {
            "input_ids": torch.ones((bsz, seq), dtype=torch.long),
            "attention_mask": torch.ones((bsz, seq), dtype=torch.long),
        }


class _DummyEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 768):
        super().__init__()
        self.proj = nn.Linear(1, hidden_dim)

    def forward(self, input_ids, attention_mask=None):
        bsz, seq = input_ids.shape
        x = input_ids.unsqueeze(-1).float()
        return SimpleNamespace(last_hidden_state=self.proj(x))


def test_offline_cpu_smoke_and_output_json_schema(harness):
    samples = [
        {"idx": 100 + i, "text": f"evt action=read id={i}", "host": "<HOST>", "label_id": i % 8}
        for i in range(4)
    ]
    encoder = _DummyEncoder(hidden_dim=768)
    tokenizer = _DummyTokenizer()

    payload = harness.run_latency_benchmark(
        checkpoint_dir=REAL_CKPT_DIR,
        samples=samples,
        devices=["cpu"],
        batch_sizes=[1, 2],
        max_len=16,
        warmup_override=1,
        n_iters_override=4,
        tokenizer=tokenizer,
        encoder=encoder,
    )

    assert payload["schema_version"] == "r21.v1"
    assert payload["model"]["window_size"] == 1
    assert payload["model"]["aggregator_params"] == 1_256_201
    assert payload["model"]["hierarchical_sha256"] == harness.EXPECTED_HIERARCHICAL_SHA256

    env = payload["environment"]
    for key in (
        "timestamp",
        "torch_version",
        "transformers_version",
        "cuda_version",
        "device_name",
        "cpu_model",
        "cpu_threads",
        "sample_count",
        "max_len",
    ):
        assert key in env

    assert len(payload["results"]) == 2
    assert set(payload["configs"].keys()) == {"cpu_b1", "cpu_b2"}
    for res in payload["results"]:
        for key in (
            "model",
            "device",
            "batch_size",
            "warmup",
            "n",
            "count",
            "total_requests",
            "p50",
            "p95",
            "mean",
            "req_s",
            "batch_stats",
            "raw",
        ):
            assert key in res
        assert res["n"] == 4
        assert len(res["raw"]) == 4

    preds = payload["sample_preds"]
    assert len(preds) == len(samples)
    assert [p["idx"] for p in preds] == [s["idx"] for s in samples]
    for p in preds:
        assert set(p.keys()) == {"idx", "y_pred", "max_prob"}
        assert isinstance(p["y_pred"], int) and 0 <= p["y_pred"] < 8
        assert isinstance(p["max_prob"], float) and 0.0 <= p["max_prob"] <= 1.0

    # Ensure JSON serializability and Markdown rendering
    encoded = json.dumps(payload)
    assert json.loads(encoded)["schema_version"] == "r21.v1"
    md = harness.render_latency_markdown(payload)
    assert "T19_K1_fold0" in md
    assert "cpu" in md
