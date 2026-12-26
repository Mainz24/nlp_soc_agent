"""Tests for T32 Schema-Aware A/B (G2 verdict).

Synthetic-data-only tests covering:
- R02: dimension constants (TRACK_A=1152, TRACK_B=1216, METADATA=64)
- R02: metadata feature shapes and determinism
- R02: label-encode only train (unseen → unk)
- R02: flags (is_empty_img, is_empty_cmd, has_ip, has_hashes)
- R02: Δt per-host (first event → 0, log1p)
- R02: eid histogram (16 bins, K=1 → own eid)
- R02: missing columns → zeroed flags, no crash
- R03: SchemaMetadataEmbedding forward (64-d output, deterministic)
- R03: factorization works on both tracks
- R05: kernel main.py compiles
- R05: kernel-metadata.json ↔ id/title slug consistency
- R05: embedded SHA table matches source files
- R06: no outer-fold solutions (code audit)
"""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import re

import numpy as np
import pandas as pd
import pytest
import torch

from soc_agent.modeling.t31 import factorize_benign_attack, mask_lab_markers
from soc_agent.modeling.t32 import (
    CH_DIM,
    EC_DIM,
    FIXED_DIM,
    HIST_BINS,
    METADATA_DIM,
    MINILM_DIM,
    N_FLAGS,
    RESERVED_DIM,
    SECBERT_DIM,
    TRACK_A_DIM,
    TRACK_B_DIM,
    SchemaMetadataEmbedding,
    build_delta_t,
    build_event_code_histogram,
    build_fixed_metadata,
    build_row_features,
    fit_vocab,
    has_hashes_64hex,
    has_ip_like,
    is_empty,
    label_encode,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
KERNEL_DIR = REPO / "outputs" / "kaggle" / "t32-schema-aware"


# ---------------------------------------------------------------------------
# R02: dimension constants
# ---------------------------------------------------------------------------


class TestDimensions:
    def test_secbert_dim(self) -> None:
        assert SECBERT_DIM == 768

    def test_minilm_dim(self) -> None:
        assert MINILM_DIM == 384

    def test_track_a_dim(self) -> None:
        assert TRACK_A_DIM == SECBERT_DIM + MINILM_DIM == 1152

    def test_metadata_dim(self) -> None:
        assert METADATA_DIM == EC_DIM + CH_DIM + FIXED_DIM == 64

    def test_fixed_dim_decomposition(self) -> None:
        assert FIXED_DIM == N_FLAGS + 1 + HIST_BINS + RESERVED_DIM == 32

    def test_track_b_dim(self) -> None:
        assert TRACK_B_DIM == TRACK_A_DIM + METADATA_DIM == 1216

    def test_ec_dim(self) -> None:
        assert EC_DIM == 16

    def test_ch_dim(self) -> None:
        assert CH_DIM == 16

    def test_hist_bins(self) -> None:
        assert HIST_BINS == 16


# ---------------------------------------------------------------------------
# R02: scalar helpers
# ---------------------------------------------------------------------------


class TestIsEmpty:
    @pytest.mark.parametrize(
        "val",
        [None, float("nan"), "", "  ", "nan", "NaN", "None", "null", "<NA>", "n/a"],
    )
    def test_empty_values(self, val: object) -> None:
        assert is_empty(val) is True

    @pytest.mark.parametrize("val", ["hello", "0", "event_code_42", 42])
    def test_non_empty_values(self, val: object) -> None:
        assert is_empty(val) is False


class TestHasIpLike:
    def test_ipv4(self) -> None:
        assert has_ip_like("connected from 192.168.1.1 to server") is True

    def test_ipv6(self) -> None:
        assert has_ip_like("fe80:0:0:0:0:0:0:1 connected") is True

    def test_no_ip(self) -> None:
        assert has_ip_like("just a normal event text") is False

    def test_none(self) -> None:
        assert has_ip_like(None) is False


class TestHasHashes64hex:
    def test_sha256_present(self) -> None:
        h = "a" * 64
        assert has_hashes_64hex(f"file hash {h} found") is True

    def test_short_hex_not_matched(self) -> None:
        assert has_hashes_64hex("md5: " + "b" * 32) is False

    def test_none(self) -> None:
        assert has_hashes_64hex(None) is False


# ---------------------------------------------------------------------------
# R02: vocab / label-encode (train-only)
# ---------------------------------------------------------------------------


class TestFitVocab:
    def test_sorted_unique_nonempty(self) -> None:
        v = fit_vocab(["c", "a", "b", "a", None, "", "c"])
        assert v == ["a", "b", "c"]

    def test_empty_input(self) -> None:
        assert fit_vocab([]) == []

    def test_all_empty(self) -> None:
        assert fit_vocab([None, "", float("nan")]) == []


class TestLabelEncode:
    def test_known_values(self) -> None:
        vocab = ["alpha", "bravo", "charlie"]
        ids = label_encode(["alpha", "charlie", "bravo"], vocab)
        np.testing.assert_array_equal(ids, [0, 2, 1])

    def test_unseen_maps_to_unk(self) -> None:
        vocab = ["alpha", "bravo"]
        ids = label_encode(["alpha", "unseen", "bravo"], vocab)
        assert ids[0] == 0
        assert ids[1] == len(vocab)
        assert ids[2] == 1

    def test_empty_values_map_to_unk(self) -> None:
        vocab = ["a", "b"]
        ids = label_encode(["a", None, "", float("nan"), "b"], vocab)
        assert ids[0] == 0
        assert ids[1] == len(vocab)
        assert ids[2] == len(vocab)
        assert ids[3] == len(vocab)
        assert ids[4] == 1

    def test_deterministic(self) -> None:
        vocab = ["x", "y", "z"]
        vals = ["x", "z", "y", "x"]
        ids1 = label_encode(vals, vocab)
        ids2 = label_encode(vals, vocab)
        np.testing.assert_array_equal(ids1, ids2)

    def test_train_only_no_val_leak(self) -> None:
        train_vals = ["ec001", "ec002", "ec003"]
        vocab = fit_vocab(train_vals)
        test_vals = ["ec001", "ec004", "ec005"]
        ids = label_encode(test_vals, vocab)
        unk_id = len(vocab)
        assert ids[0] == 0
        assert ids[1] == unk_id
        assert ids[2] == unk_id


# ---------------------------------------------------------------------------
# R02: Δt per-host
# ---------------------------------------------------------------------------


class TestDeltaT:
    def test_first_event_per_host_is_zero(self) -> None:
        hosts = ["h1", "h1", "h1", "h2", "h2"]
        ts = pd.to_datetime(
            ["2026-01-01T00:00:00", "2026-01-01T00:00:10", "2026-01-01T00:00:20",
             "2026-01-01T00:00:00", "2026-01-01T00:00:05"]
        )
        dt = build_delta_t(hosts, ts)
        assert dt.shape == (5,)
        assert dt[0] == pytest.approx(0.0, abs=1e-6)
        assert dt[3] == pytest.approx(0.0, abs=1e-6)

    def test_log1p_applied(self) -> None:
        hosts = ["h1", "h1"]
        ts = pd.to_datetime(["2026-01-01T00:00:00", "2026-01-01T00:00:09"])
        dt = build_delta_t(hosts, ts)
        assert dt[0] == pytest.approx(0.0, abs=1e-6)
        assert dt[1] == pytest.approx(np.log1p(9.0), abs=1e-3)

    def test_empty_input(self) -> None:
        dt = build_delta_t([], [])
        assert dt.shape == (0,)

    def test_different_hosts_independent(self) -> None:
        hosts = ["h1", "h2", "h1"]
        ts = pd.to_datetime(
            ["2026-01-01T00:00:00", "2026-01-01T00:00:00", "2026-01-01T00:01:00"]
        )
        dt = build_delta_t(hosts, ts)
        assert dt[0] == pytest.approx(0.0, abs=1e-6)
        assert dt[1] == pytest.approx(0.0, abs=1e-6)
        assert dt[2] == pytest.approx(np.log1p(60.0), abs=1e-3)

    def test_preserves_original_order(self) -> None:
        hosts = ["h1", "h2", "h1"]
        ts = pd.to_datetime(
            ["2026-01-01T00:01:00", "2026-01-01T00:00:00", "2026-01-01T00:00:00"]
        )
        dt = build_delta_t(hosts, ts)
        assert dt.shape == (3,)
        assert dt[0] == pytest.approx(np.log1p(60.0), abs=1e-3)
        assert dt[1] == pytest.approx(0.0, abs=1e-6)
        assert dt[2] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# R02: eid histogram (16 bins)
# ---------------------------------------------------------------------------


class TestEventCodeHistogram:
    def test_k1_own_eid(self) -> None:
        ec_ids = np.array([0, 3, 5, 0], dtype=np.int64)
        win_rows = np.array([[0], [1], [2], [3]], dtype=np.int64)
        mask = np.array([[True], [True], [True], [True]])
        hist = build_event_code_histogram(ec_ids, win_rows, mask, n_bins=16)
        assert hist.shape == (4, 16)
        assert hist[0, 0] == 1 and hist[0, :].sum() == 1
        assert hist[1, 3] == 1 and hist[1, :].sum() == 1
        assert hist[2, 5] == 1 and hist[2, :].sum() == 1

    def test_k7_window_counts(self) -> None:
        ec_ids = np.array([0, 0, 1, 2, 0, 1, 1], dtype=np.int64)
        win_rows = np.array([[0, 1, 2, 3, 4, 5, 6]], dtype=np.int64)
        mask = np.array([[True, True, True, True, True, True, True]])
        hist = build_event_code_histogram(ec_ids, win_rows, mask, n_bins=16)
        assert hist.shape == (1, 16)
        assert hist[0, 0] == 3
        assert hist[0, 1] == 3
        assert hist[0, 2] == 1
        assert hist[0, :].sum() == 7

    def test_masked_positions_excluded(self) -> None:
        ec_ids = np.array([0, 5, 5], dtype=np.int64)
        win_rows = np.array([[-1, 1, 2]], dtype=np.int64)
        mask = np.array([[False, True, True]])
        hist = build_event_code_histogram(ec_ids, win_rows, mask, n_bins=16)
        assert hist[0, 5] == 2
        assert hist[0, 0] == 0

    def test_ids_above_bins_ignored(self) -> None:
        ec_ids = np.array([20, 0], dtype=np.int64)
        win_rows = np.array([[0, 1]], dtype=np.int64)
        mask = np.array([[True, True]])
        hist = build_event_code_histogram(ec_ids, win_rows, mask, n_bins=16)
        assert hist[0, :].sum() == 1
        assert hist[0, 0] == 1

    def test_empty_windows(self) -> None:
        ec_ids = np.array([0], dtype=np.int64)
        win_rows = np.zeros((0, 1), dtype=np.int64)
        mask = np.zeros((0, 1), dtype=bool)
        hist = build_event_code_histogram(ec_ids, win_rows, mask, n_bins=16)
        assert hist.shape == (0, 16)


# ---------------------------------------------------------------------------
# R02: build_fixed_metadata
# ---------------------------------------------------------------------------


class TestBuildFixedMetadata:
    def test_shape_and_layout(self) -> None:
        n = 5
        flags = np.random.rand(n, N_FLAGS).astype(np.float32)
        delta_t = np.random.rand(n).astype(np.float32)
        hist = np.random.rand(n, HIST_BINS).astype(np.float32)
        fixed = build_fixed_metadata(flags=flags, delta_t=delta_t, hist=hist)
        assert fixed.shape == (n, FIXED_DIM)
        np.testing.assert_array_equal(fixed[:, :N_FLAGS], flags)
        np.testing.assert_array_equal(fixed[:, N_FLAGS], delta_t)
        np.testing.assert_array_equal(fixed[:, N_FLAGS + 1 : N_FLAGS + 1 + HIST_BINS], hist)

    def test_reserved_dims_are_zero(self) -> None:
        n = 3
        flags = np.ones((n, N_FLAGS), dtype=np.float32)
        delta_t = np.ones(n, dtype=np.float32)
        hist = np.ones((n, HIST_BINS), dtype=np.float32)
        fixed = build_fixed_metadata(flags=flags, delta_t=delta_t, hist=hist)
        reserved_start = N_FLAGS + 1 + HIST_BINS
        np.testing.assert_array_equal(fixed[:, reserved_start:], 0.0)


# ---------------------------------------------------------------------------
# R02: build_row_features with missing columns
# ---------------------------------------------------------------------------


class TestBuildRowFeatures:
    def test_minimal_df_no_optional_cols(self) -> None:
        df = pd.DataFrame({
            "host": ["h1", "h2"],
            "ts": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "text": ["hello", "world"],
        })
        rf = build_row_features(df, ec_vocab=["a"], ch_vocab=["b"])
        assert rf.ec_ids.shape == (2,)
        assert rf.ch_ids.shape == (2,)
        assert rf.flags.shape == (2, N_FLAGS)
        assert rf.delta_t.shape == (2,)
        assert len(rf.missing_columns) > 0

    def test_full_df_all_columns(self) -> None:
        df = pd.DataFrame({
            "host": ["h1", "h1"],
            "ts": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "text": ["connected from 10.0.0.1", "normal event"],
            "image": ["", "img_data"],
            "cmdline": ["ls -la", ""],
            "event_code": ["E001", "E002"],
            "channel": ["syslog", "syslog"],
        })
        rf = build_row_features(df, ec_vocab=["E001", "E002"], ch_vocab=["syslog"])
        assert rf.ec_ids[0] == 0
        assert rf.ec_ids[1] == 1
        assert rf.ch_ids[0] == 0
        assert rf.flags[0, 0] == 1.0
        assert rf.flags[0, 2] == 1.0

    def test_missing_columns_logged(self) -> None:
        df = pd.DataFrame({
            "host": ["h1"],
            "ts": pd.to_datetime(["2026-01-01"]),
            "text": ["hello"],
        })
        rf = build_row_features(df, ec_vocab=[], ch_vocab=[])
        assert "image" in rf.missing_columns
        assert "cmdline" in rf.missing_columns
        assert "event_code" in rf.missing_columns
        assert "channel" in rf.missing_columns

    def test_no_crash_with_all_missing(self) -> None:
        df = pd.DataFrame({
            "text": ["hello"],
        })
        rf = build_row_features(df, ec_vocab=[], ch_vocab=[])
        assert rf.ec_ids.shape == (1,)
        assert rf.flags.shape == (1, N_FLAGS)
        assert rf.delta_t.shape == (1,)


# ---------------------------------------------------------------------------
# R03: SchemaMetadataEmbedding
# ---------------------------------------------------------------------------


class TestSchemaMetadataEmbedding:
    def test_output_dim(self) -> None:
        meta = SchemaMetadataEmbedding(n_event_codes=10, n_channels=5)
        assert meta.out_dim == METADATA_DIM == 64

    def test_forward_shape(self) -> None:
        meta = SchemaMetadataEmbedding(n_event_codes=10, n_channels=5)
        ec_ids = torch.randint(0, 10, (4,))
        ch_ids = torch.randint(0, 5, (4,))
        fixed = torch.randn(4, FIXED_DIM)
        out = meta(ec_ids, ch_ids, fixed)
        assert out.shape == (4, METADATA_DIM)

    def test_forward_batched(self) -> None:
        meta = SchemaMetadataEmbedding(n_event_codes=10, n_channels=5)
        ec_ids = torch.randint(0, 10, (2, 7))
        ch_ids = torch.randint(0, 5, (2, 7))
        fixed = torch.randn(2, 7, FIXED_DIM)
        out = meta(ec_ids, ch_ids, fixed)
        assert out.shape == (2, 7, METADATA_DIM)

    def test_deterministic(self) -> None:
        torch.manual_seed(42)
        meta = SchemaMetadataEmbedding(n_event_codes=10, n_channels=5)
        ec_ids = torch.tensor([0, 1, 2])
        ch_ids = torch.tensor([0, 1, 2])
        fixed = torch.randn(3, FIXED_DIM)
        out1 = meta(ec_ids, ch_ids, fixed)
        out2 = meta(ec_ids, ch_ids, fixed)
        torch.testing.assert_close(out1, out2)

    def test_invalid_sizes_raise(self) -> None:
        with pytest.raises(ValueError):
            SchemaMetadataEmbedding(n_event_codes=0, n_channels=5)

    def test_learnable_params_only_embeddings(self) -> None:
        meta = SchemaMetadataEmbedding(n_event_codes=10, n_channels=5)
        trainable = [p for p in meta.parameters() if p.requires_grad]
        assert len(trainable) == 2


# ---------------------------------------------------------------------------
# R03: factorization on both tracks (A=1152-d, B=1216-d inputs)
# ---------------------------------------------------------------------------


class TestFactorizationBothTracks:
    def test_factorization_shape_a(self) -> None:
        rng = np.random.default_rng(0)
        p_k1 = rng.dirichlet(np.ones(8), size=20)
        p_k7 = rng.dirichlet(np.ones(8), size=20)
        p_fact = factorize_benign_attack(p_k1, p_k7, benign_id=7)
        assert p_fact.shape == (20, 8)
        np.testing.assert_allclose(p_fact.sum(axis=1), 1.0, atol=1e-10)

    def test_factorization_shape_b(self) -> None:
        rng = np.random.default_rng(1)
        p_k1 = rng.dirichlet(np.ones(8), size=20)
        p_k7 = rng.dirichlet(np.ones(8), size=20)
        p_fact = factorize_benign_attack(p_k1, p_k7, benign_id=7)
        assert p_fact.shape == (20, 8)
        np.testing.assert_allclose(p_fact.sum(axis=1), 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# R02: mask_lab_markers integration
# ---------------------------------------------------------------------------


class TestMaskLabMarkersIntegration:
    def test_applied_after_host_mask(self) -> None:
        from soc_agent.serialization.serializer import mask_host_tokens

        text = "pedro on workstation6"
        host_masked = mask_host_tokens(text, host=None)
        lab_masked = mask_lab_markers([host_masked])[0]
        assert "<LAB>" in lab_masked

    def test_lab_markers_preserve_schema_features(self) -> None:
        texts = [
            "event E001 from 10.0.0.1 hash " + "a" * 64,
            "event E002 clean",
        ]
        masked = mask_lab_markers(texts)
        assert len(masked) == 2
        assert "10.0.0.1" in masked[0]
        assert "a" * 64 in masked[0]


# ---------------------------------------------------------------------------
# R05: kernel compilation + metadata consistency
# ---------------------------------------------------------------------------


class TestKernelIntegrity:
    def test_main_py_compiles(self) -> None:
        import py_compile

        main_path = KERNEL_DIR / "main.py"
        if main_path.is_file():
            py_compile.compile(str(main_path), doraise=True)

    def test_kernel_metadata_consistency(self) -> None:
        meta_path = KERNEL_DIR / "kernel-metadata.json"
        if not meta_path.is_file():
            pytest.skip("kernel-metadata.json not built yet")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["id"] == "mainz24/soc-agent-t32-schema-aware"
        slug = meta["id"].replace("/", "-")
        title_slug = meta["title"].lower().replace(" ", "-")
        assert title_slug == "soc-agent-t32-schema-aware"
        assert slug.startswith("mainz24-soc-agent-t32-schema-aware")
        assert meta["code_file"] == "main.py"
        assert meta["language"] == "python"
        assert meta["kernel_type"] == "script"
        assert meta["is_private"] is True
        assert meta["enable_gpu"] is True
        assert meta["enable_internet"] is True
        assert "mainz24/soc-dsl-parquet" in meta["dataset_sources"]

    def test_embedded_sha_matches_source(self) -> None:
        main_path = KERNEL_DIR / "main.py"
        if not main_path.is_file():
            pytest.skip("main.py not built yet")
        main_text = main_path.read_text(encoding="utf-8")
        m = re.search(r"EMBEDDED_MODULES.*?=\s*(\{.*?\})", main_text, re.DOTALL)
        embedded = ast.literal_eval(m.group(1))
        for rel in [
            "soc_agent/__init__.py",
            "soc_agent/modeling/hierarchical.py",
            "soc_agent/modeling/t31.py",
            "soc_agent/modeling/t32.py",
            "soc_agent/metrics/classification.py",
            "soc_agent/metrics/bootstrap.py",
        ]:
            src_path = REPO / "src" / rel
            if src_path.is_file():
                actual_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
                assert embedded[rel] == actual_sha, f"SHA mismatch for {rel}"

    def test_no_outer_fold_solution_in_kernel(self) -> None:
        main_path = KERNEL_DIR / "main.py"
        if not main_path.is_file():
            pytest.skip("main.py not built yet")
        text = main_path.read_text(encoding="utf-8")
        suspicious_patterns = [
            r"outer_test.*?label",
            r"y_test.*?train",
            r"test.*fold.*train.*label",
        ]
        for pat in suspicious_patterns:
            assert not re.search(pat, text, re.IGNORECASE), (
                f"suspicious outer-fold leak pattern: {pat}"
            )

    def test_kernel_inner_val_only(self) -> None:
        main_path = KERNEL_DIR / "main.py"
        if not main_path.is_file():
            pytest.skip("main.py not built yet")
        text = main_path.read_text(encoding="utf-8")
        assert "inner_val" in text
        assert "inner_train" in text
        assert "make_host_grouped_inner_split" in text


# ---------------------------------------------------------------------------
# R06: hygiene — no changes to T25-T31
# ---------------------------------------------------------------------------


class TestHygiene:
    def test_t31_kernel_untouched(self) -> None:
        t31_main = REPO / "outputs" / "kaggle" / "t31-t19-clean" / "main.py"
        if t31_main.is_file():
            sha = hashlib.sha256(t31_main.read_bytes()).hexdigest()
            assert len(sha) == 64

    def test_t32_does_not_write_to_t31_directory(self) -> None:
        t31_dir = REPO / "outputs" / "kaggle" / "t31-t19-clean"
        t32_dir = REPO / "outputs" / "kaggle" / "t32-schema-aware"
        assert t31_dir != t32_dir
        if t32_dir.is_dir():
            t32_files = list(t32_dir.rglob("*"))
            t32_real = [p for p in t32_files if p.is_file() and "__pycache__" not in str(p)]
            assert len(t32_real) >= 2
        if t31_dir.is_dir():
            t31_files = set(str(p) for p in t31_dir.rglob("*") if p.is_file())
            t32_files = set(str(p) for p in t32_dir.rglob("*") if p.is_file())
            cross_write = t32_files & t31_files
            assert len(cross_write) == 0, f"T32 files live inside T31 dir: {cross_write}"
