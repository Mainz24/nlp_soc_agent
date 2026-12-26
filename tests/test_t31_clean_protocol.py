"""Tests for T31 ``T19-Clean`` honest protocol (R06).

Synthetic-data-only tests covering:
- R02.2: left-padded window index (all rows covered, correct mask, K=1 single-event)
- R02.4: host-tempered sample weights (sum=n, mean=1, small-host > large-host)
- R02.3: host-grouped inner split (no host overlap, no outer-fold contamination)
- R03: factorization (sum=1, P_K1(benign)=1 → attack=0, toy correctness)
- R02.4: EMA update (one step correctness)
- bootstrap integration (host_cluster_bootstrap callable)
"""

from __future__ import annotations

import py_compile

import numpy as np
import pandas as pd
import pytest
import torch

from soc_agent.modeling.t31 import (
    LeftPaddedWindowIndex,
    apply_mask_to_embeddings,
    build_left_padded_window_index,
    ema_init,
    ema_update,
    factorize_benign_attack,
    host_tempered_sample_weights,
    make_host_grouped_inner_split,
    mask_lab_markers,
)


def _synthetic_df(
    host_sizes: dict[str, int],
    *,
    n_classes: int = 8,
    n_folds: int = 3,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    base_ts = pd.Timestamp("2026-01-01T00:00:00Z")
    host_idx = 0
    for host, count in host_sizes.items():
        fold_val = host_idx % n_folds
        for i in range(count):
            rows.append(
                {
                    "host": host,
                    "ts": base_ts + pd.Timedelta(seconds=i * 10),
                    "label_id": (host_idx * 3 + i) % n_classes,
                    "fold": fold_val,
                }
            )
        host_idx += 1
    return pd.DataFrame(rows)


class TestLeftPaddedWindowIndex:
    def test_k1_covers_all_rows_single_event(self) -> None:
        df = _synthetic_df({"h_a": 5, "h_b": 3, "h_c": 7})
        idx = build_left_padded_window_index(df, k=1)
        assert isinstance(idx, LeftPaddedWindowIndex)
        assert idx.n_windows == len(df)
        assert idx.n_input_rows == len(df)
        assert idx.win_rows.shape == (len(df), 1)
        assert idx.mask.shape == (len(df), 1)
        assert idx.mask.all()
        assert (idx.win_rows >= 0).all()
        np.testing.assert_array_equal(idx.last_idx, idx.win_rows[:, 0])
        np.testing.assert_array_equal(idx.last_idx, np.arange(len(df), dtype=np.int32))

    @pytest.mark.parametrize("k", [3, 7, 15])
    def test_k_covers_all_rows_and_mask_correct(self, k: int) -> None:
        df = _synthetic_df({"h_a": 10, "h_b": 4, "h_c": 8})
        idx = build_left_padded_window_index(df, k=k)
        assert idx.n_windows == len(df)
        assert idx.n_input_rows == len(df)
        assert idx.win_rows.shape == (len(df), k)
        assert idx.mask.shape == (len(df), k)
        for i in range(len(df)):
            row_mask = idx.mask[i]
            row_win = idx.win_rows[i]
            n_real = int(row_mask.sum())
            assert n_real >= 1
            real_positions = row_win[row_mask]
            assert (real_positions >= 0).all()
            pad_positions = row_win[~row_mask]
            assert (pad_positions == -1).all()
            assert row_mask[-1] == True
            if n_real < k:
                assert row_mask[: k - n_real].sum() == 0
                assert row_mask[k - n_real :].sum() == n_real

    def test_first_host_events_get_left_padded(self) -> None:
        df = _synthetic_df({"h_x": 5}, n_folds=1)
        df["fold"] = 0
        k = 4
        idx = build_left_padded_window_index(df, k=k)
        assert idx.n_windows == 5
        assert int(idx.mask[0].sum()) == 1
        assert int(idx.mask[1].sum()) == 2
        assert int(idx.mask[2].sum()) == 3
        assert int(idx.mask[3].sum()) == 4
        assert int(idx.mask[4].sum()) == 4

    def test_rejects_invalid_k(self) -> None:
        df = _synthetic_df({"h1": 5})
        for bad_k in (0, -1, False):
            with pytest.raises(ValueError):
                build_left_padded_window_index(df, k=bad_k)

    def test_host_isolation_in_windows(self) -> None:
        df = _synthetic_df({"h_a": 6, "h_b": 4})
        k = 5
        idx = build_left_padded_window_index(df, k=k)
        host_arr = df["host"].astype(str).to_numpy()
        for i in range(len(df)):
            real_mask = idx.mask[i]
            real_indices = idx.win_rows[i][real_mask]
            win_hosts = set(host_arr[real_indices].tolist())
            assert len(win_hosts) == 1

    def test_y_and_fold_from_last_event(self) -> None:
        df = _synthetic_df({"h_a": 5, "h_b": 3})
        idx = build_left_padded_window_index(df, k=3)
        labels = df["label_id"].to_numpy(dtype=np.int64)
        folds = df["fold"].to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(idx.y, labels[idx.last_idx])
        np.testing.assert_array_equal(idx.fold, folds[idx.last_idx])


class TestHostTemperedWeights:
    def test_sum_equals_n_and_mean_equals_one(self) -> None:
        hosts = np.array(["h1", "h1", "h1", "h2", "h2", "h3"])
        w = host_tempered_sample_weights(hosts)
        assert len(w) == len(hosts)
        assert float(np.mean(w)) == pytest.approx(1.0)
        assert float(np.sum(w)) == pytest.approx(float(len(hosts)))

    def test_small_host_gets_larger_weight(self) -> None:
        hosts = np.array(["big"] * 100 + ["small"] * 5)
        w = host_tempered_sample_weights(hosts)
        w_big = w[0]
        w_small = w[100]
        assert w_small > w_big

    def test_empty_input(self) -> None:
        w = host_tempered_sample_weights(np.array([]))
        assert len(w) == 0

    def test_single_host_uniform(self) -> None:
        hosts = np.array(["only"] * 10)
        w = host_tempered_sample_weights(hosts)
        np.testing.assert_allclose(w, 1.0)

    def test_power_zero_gives_uniform(self) -> None:
        hosts = np.array(["h1", "h1", "h1", "h2"])
        w = host_tempered_sample_weights(hosts, power=0.0)
        np.testing.assert_allclose(w, 1.0)


class TestInnerSplit:
    def test_no_host_overlap(self) -> None:
        hosts = np.array([f"h{i}" for i in range(20)])
        train_hosts, val_hosts = make_host_grouped_inner_split(hosts, val_every=5)
        overlap = set(train_hosts.tolist()) & set(val_hosts.tolist())
        assert len(overlap) == 0

    def test_val_every_5_gives_correct_fraction(self) -> None:
        hosts = np.array([f"h{i}" for i in range(20)])
        train_h, val_h = make_host_grouped_inner_split(hosts, val_every=5)
        assert len(val_h) == 4
        assert len(train_h) == 16
        assert len(train_h) + len(val_h) == 20

    def test_val_hosts_deterministic(self) -> None:
        hosts = np.array(["charlie", "alpha", "bravo", "delta", "echo"])
        t1, v1 = make_host_grouped_inner_split(hosts, val_every=2)
        t2, v2 = make_host_grouped_inner_split(hosts, val_every=2)
        np.testing.assert_array_equal(v1, v2)
        np.testing.assert_array_equal(t1, t2)

    def test_no_outer_fold_contamination(self) -> None:
        df = _synthetic_df({"h0": 5, "h1": 5, "h2": 5, "h3": 5, "h4": 5}, n_folds=3)
        outer_fold = 0
        outer_hosts = set(df.loc[df["fold"] == outer_fold, "host"].unique())
        train_pool_mask = df["fold"].values != outer_fold
        train_hosts = df.loc[train_pool_mask, "host"].unique()
        inner_train, inner_val = make_host_grouped_inner_split(train_hosts, val_every=5)
        all_inner = set(inner_train.tolist()) | set(inner_val.tolist())
        assert all_inner.issubset(set(train_hosts.tolist()))
        assert len(all_inner & outer_hosts) == 0

    def test_rejects_single_host(self) -> None:
        with pytest.raises(ValueError):
            make_host_grouped_inner_split(np.array(["only_one"]), val_every=5)


class TestFactorization:
    def test_1d_sums_to_one(self) -> None:
        p_k1 = np.array([0.1, 0.2, 0.3, 0.05, 0.05, 0.1, 0.1, 0.1])
        p_k = np.array([0.2, 0.1, 0.15, 0.1, 0.1, 0.15, 0.1, 0.1])
        p_k1 = p_k1 / p_k1.sum()
        p_k = p_k / p_k.sum()
        p_fact = factorize_benign_attack(p_k1, p_k, benign_id=7)
        assert p_fact.sum() == pytest.approx(1.0, abs=1e-10)
        assert (p_fact >= 0).all()

    def test_2d_sums_to_one(self) -> None:
        rng = np.random.default_rng(42)
        p_k1 = rng.dirichlet(np.ones(8), size=100)
        p_k = rng.dirichlet(np.ones(8), size=100)
        p_fact = factorize_benign_attack(p_k1, p_k, benign_id=7)
        assert p_fact.shape == (100, 8)
        row_sums = p_fact.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)
        assert (p_fact >= 0).all()

    def test_benign_one_implies_attack_zero(self) -> None:
        p_k1 = np.zeros(8)
        p_k1[7] = 1.0
        p_k = np.ones(8) / 8.0
        p_fact = factorize_benign_attack(p_k1, p_k, benign_id=7)
        assert p_fact[7] == pytest.approx(1.0)
        attack_sum = p_fact[:7].sum()
        assert attack_sum == pytest.approx(0.0, abs=1e-12)

    def test_benign_zero_preserves_k_distribution(self) -> None:
        p_k1 = np.zeros(8)
        p_k1[0] = 1.0
        p_k = np.array([0.0, 0.1, 0.2, 0.1, 0.1, 0.2, 0.3, 0.0])
        p_k = p_k / p_k.sum()
        p_fact = factorize_benign_attack(p_k1, p_k, benign_id=7)
        assert p_fact[7] == pytest.approx(0.0)
        attack_mass = p_k[:7].sum()
        expected_attack = p_k[:7] / attack_mass
        np.testing.assert_allclose(p_fact[:7], expected_attack, atol=1e-10)

    def test_toy_2class(self) -> None:
        p_k1 = np.array([0.3, 0.7])
        p_k = np.array([0.6, 0.4])
        p_fact = factorize_benign_attack(p_k1, p_k, benign_id=1)
        assert p_fact[1] == pytest.approx(0.7)
        residual = 0.3
        expected_c0 = residual * 0.6 / 0.6
        assert p_fact[0] == pytest.approx(expected_c0)
        assert p_fact.sum() == pytest.approx(1.0)

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            factorize_benign_attack(np.zeros(5), np.zeros(8))

    def test_invalid_benign_id_raises(self) -> None:
        with pytest.raises(ValueError):
            factorize_benign_attack(np.ones(8) / 8, np.ones(8) / 8, benign_id=10)


class TestEMA:
    def test_ema_init_copies_params(self) -> None:
        model = torch.nn.Linear(4, 2)
        shadow = ema_init(model.state_dict())
        for k, v in model.state_dict().items():
            assert torch.equal(shadow[k], v)
        model.weight.data.fill_(999.0)
        assert not torch.equal(shadow["weight"], model.weight)

    def test_ema_update_one_step(self) -> None:
        shadow = {"w": torch.tensor([1.0, 2.0])}
        params = {"w": torch.tensor([3.0, 4.0])}
        decay = 0.9
        ema_update(shadow, params, decay)
        expected = 0.9 * torch.tensor([1.0, 2.0]) + 0.1 * torch.tensor([3.0, 4.0])
        torch.testing.assert_close(shadow["w"], expected)

    def test_ema_update_invalid_decay(self) -> None:
        shadow = {"w": torch.tensor([1.0])}
        params = {"w": torch.tensor([2.0])}
        with pytest.raises(ValueError):
            ema_update(shadow, params, 0.0)
        with pytest.raises(ValueError):
            ema_update(shadow, params, 1.0)


class TestApplyMaskToEmbeddings:
    def test_zeroes_out_padded_positions(self) -> None:
        emb = torch.randn(2, 3, 4)
        mask = torch.tensor([[True, True, True], [False, True, False]])
        out = apply_mask_to_embeddings(emb, mask)
        assert out.shape == emb.shape
        torch.testing.assert_close(out[0], emb[0])
        torch.testing.assert_close(out[1, 0], torch.zeros(4))
        torch.testing.assert_close(out[1, 1], emb[1, 1])
        torch.testing.assert_close(out[1, 2], torch.zeros(4))


class TestBootstrapIntegration:
    def test_host_cluster_bootstrap_callable(self) -> None:
        from soc_agent.metrics.bootstrap import host_cluster_bootstrap

        y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 2, 0, 1, 1, 0, 2])
        host = np.array(["h1", "h1", "h1", "h1", "h2", "h2", "h2", "h3"])
        fold = np.array([0, 0, 0, 0, 1, 1, 1, 2])
        result = host_cluster_bootstrap(y_true, y_pred, host, fold, n_boot=50, seed=42)
        assert "point" in result
        assert "ci_low" in result
        assert "ci_high" in result
        assert result["ci_low"] <= result["point"] <= result["ci_high"]
        assert result["n_hosts"] == 3
        assert result["n_boot"] == 50


class TestMaskLabMarkers:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("event pedro logged in", "event <LAB> logged in"),
            ("workstation6 is up", "<LAB> is up"),
            ("user it001 connected", "user <LAB> connected"),
            ("lab01 started", "<LAB> started"),
            ("lab-01 started", "<LAB> started"),
            ("lab_01 started", "<LAB> started"),
            ("seed_7 done", "<LAB> done"),
            ("seed7 done", "<LAB> done"),
            ("foo.local accessed", "foo<LAB> accessed"),
            ("shire.com dns", "<LAB> dns"),
            ("theshire domain", "<LAB> domain"),
        ],
    )
    def test_lab_markers_replaced(self, text: str, expected: str) -> None:
        result = mask_lab_markers([text])
        assert result == [expected]

    def test_normal_text_unchanged(self) -> None:
        texts = ["normal event text", "another clean line", "host=<HOST> session=abc"]
        assert mask_lab_markers(texts) == texts

    def test_empty_list(self) -> None:
        assert mask_lab_markers([]) == []

    def test_case_insensitive(self) -> None:
        assert mask_lab_markers(["PEDRO here"]) == ["<LAB> here"]
        assert mask_lab_markers(["Workstation6 here"]) == ["<LAB> here"]

    def test_applied_after_mask_host_tokens(self) -> None:
        from soc_agent.serialization.serializer import mask_host_tokens

        text = "pedro on workstation6 shire.com"
        host_masked = mask_host_tokens(text, host=None)
        lab_masked = mask_lab_markers([host_masked])[0]
        assert "<LAB>" in lab_masked
        assert "pedro" not in lab_masked.lower()
        assert "workstation6" not in lab_masked.lower()
        assert "shire.com" not in lab_masked.lower()


class TestKernelScriptCompilation:
    def test_main_py_compiles(self) -> None:
        import pathlib

        repo = pathlib.Path(__file__).resolve().parents[1]
        main_path = repo / "outputs" / "kaggle" / "t31-t19-clean" / "main.py"
        if main_path.is_file():
            py_compile.compile(str(main_path), doraise=True)

    def test_kernel_metadata_consistency(self) -> None:
        import json
        import pathlib

        repo = pathlib.Path(__file__).resolve().parents[1]
        meta_path = repo / "outputs" / "kaggle" / "t31-t19-clean" / "kernel-metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            assert meta["id"] == "mainz24/soc-agent-t31-t19-clean"
            slug = meta["id"].replace("/", "-")
            title_slug = meta["title"].lower().replace(" ", "-")
            assert slug.startswith("mainz24-soc-agent-t31-t19-clean")
            assert title_slug == "soc-agent-t31-t19-clean"
            assert meta["code_file"] == "main.py"
            assert meta["enable_gpu"] is True
            assert meta["enable_internet"] is True
            assert "mainz24/soc-dsl-parquet" in meta["dataset_sources"]
