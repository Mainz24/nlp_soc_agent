"""Tests for T27 host-cluster bootstrap toolkit (R01)."""

from __future__ import annotations

import numpy as np
import pytest

from soc_agent.metrics.bootstrap import (
    balanced_accuracy,
    host_cluster_bootstrap,
    ontology_relaxed_macro_f1,
    paired_host_bootstrap_delta,
    per_host_macro_f1,
    two_level_bootstrap,
)
from soc_agent.metrics.classification import macro_f1


def _make_data(n_hosts: int = 4, n_folds: int = 2, rows_per_host_fold: int = 50, seed: int = 0):
    rng = np.random.default_rng(seed)
    hosts = [f"host{h}" for h in range(n_hosts)]
    y_true_parts, y_pred_parts, host_parts, fold_parts = [], [], [], []
    for f in range(n_folds):
        for h in hosts:
            yt = rng.integers(0, 3, size=rows_per_host_fold)
            yp = yt.copy()
            flip = rng.random(rows_per_host_fold) < 0.3
            yp[flip] = rng.integers(0, 3, size=int(flip.sum()))
            y_true_parts.append(yt)
            y_pred_parts.append(yp)
            host_parts.append(np.full(rows_per_host_fold, h))
            fold_parts.append(np.full(rows_per_host_fold, f))
    return (
        np.concatenate(y_true_parts),
        np.concatenate(y_pred_parts),
        np.concatenate(host_parts),
        np.concatenate(fold_parts),
    )


class TestHostClusterBootstrap:
    def test_ci_covers_point(self):
        yt, yp, h, f = _make_data()
        res = host_cluster_bootstrap(yt, yp, h, f, n_boot=500, seed=42)
        assert res["ci_low"] <= res["point"] <= res["ci_high"]
        assert res["n_hosts"] == 4 * 2
        assert res["n_boot"] == 500

    def test_determinism(self):
        yt, yp, h, f = _make_data()
        r1 = host_cluster_bootstrap(yt, yp, h, f, n_boot=200, seed=99)
        r2 = host_cluster_bootstrap(yt, yp, h, f, n_boot=200, seed=99)
        assert r1["point"] == r2["point"]
        assert r1["ci_low"] == r2["ci_low"]
        assert r1["ci_high"] == r2["ci_high"]

    def test_perfect_predictions(self):
        yt, _, h, f = _make_data()
        res = host_cluster_bootstrap(yt, yt, h, f, n_boot=100, seed=7)
        assert res["point"] == pytest.approx(1.0)
        assert res["ci_low"] == pytest.approx(1.0)
        assert res["ci_high"] == pytest.approx(1.0)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            host_cluster_bootstrap([], [], [], [])

    def test_bad_n_boot_raises(self):
        with pytest.raises(ValueError, match="n_boot"):
            host_cluster_bootstrap([0, 1], [0, 1], ["a", "b"], [0, 0], n_boot=0)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            host_cluster_bootstrap([0, 1, 2], [0, 1], ["a", "b"], [0, 0])


class TestPairedHostBootstrapDelta:
    def test_identical_preds_delta_zero(self):
        yt, yp, h, f = _make_data()
        res = paired_host_bootstrap_delta(yt, yp, yp, h, f, n_boot=200, seed=42)
        assert res["point"] == pytest.approx(0.0)
        assert res["ci_low"] == pytest.approx(0.0)
        assert res["ci_high"] == pytest.approx(0.0)

    def test_delta_direction(self):
        yt, _, h, f = _make_data(n_hosts=2, n_folds=2, rows_per_host_fold=100, seed=11)
        rng = np.random.default_rng(11)
        yp_a = yt.copy()
        flip_a = rng.random(len(yt)) < 0.5
        yp_a[flip_a] = (yt[flip_a] + 1) % 3
        yp_b = yt.copy()
        flip_b = rng.random(len(yt)) < 0.1
        yp_b[flip_b] = (yt[flip_b] + 1) % 3
        res = paired_host_bootstrap_delta(yt, yp_a, yp_b, h, f, n_boot=500, seed=42)
        assert res["point"] > 0
        assert res["a_point"] == pytest.approx(macro_f1(yt, yp_a))
        assert res["b_point"] == pytest.approx(macro_f1(yt, yp_b))


class TestTwoLevelBootstrap:
    def test_dict_input(self):
        yt, yp, h, f = _make_data()
        seed_preds = {"s1": yp, "s2": yp.copy()}
        res = two_level_bootstrap(yt, h, f, seed_preds, n_boot=100, seed=42)
        assert res["n_seeds"] == 2
        assert res["mean"] == pytest.approx(macro_f1(yt, yp))
        assert res["std"] == pytest.approx(0.0)
        assert res["ci_low"] <= res["mean"] <= res["ci_high"]

    def test_sequence_input(self):
        yt, yp, h, f = _make_data()
        res = two_level_bootstrap(yt, h, f, [yp, yp], n_boot=100, seed=42)
        assert res["n_seeds"] == 2


class TestPerHostMacroF1:
    def test_basic(self):
        yt, yp, h, f = _make_data()
        ph = per_host_macro_f1(yt, yp, h, f)
        assert len(ph) == 4
        for key, val in ph.items():
            assert key.startswith("host")
            assert 0.0 <= val <= 1.0

    def test_perfect(self):
        yt, _, h, f = _make_data()
        ph = per_host_macro_f1(yt, yt, h, f)
        for val in ph.values():
            assert val == pytest.approx(1.0)


class TestBalancedAccuracy:
    def test_perfect(self):
        yt = np.array([0, 0, 1, 1, 2, 2])
        assert balanced_accuracy(yt, yt, n_classes=3) == pytest.approx(1.0)

    def test_all_wrong(self):
        yt = np.array([0, 0, 1, 1])
        yp = np.array([1, 1, 0, 0])
        assert balanced_accuracy(yt, yp, n_classes=3) == pytest.approx(0.0)

    def test_empty(self):
        assert balanced_accuracy([], [], n_classes=3) == pytest.approx(0.0)

    def test_manual(self):
        yt = np.array([0, 0, 0, 1, 1, 1])
        yp = np.array([0, 0, 1, 1, 1, 0])
        ba = balanced_accuracy(yt, yp, n_classes=2)
        assert ba == pytest.approx(2.0 / 3.0)


class TestOntologyRelaxedMacroF1:
    def test_exact_match(self):
        yt = np.array([0, 1, 2, 0])
        yp = np.array([0, 1, 2, 0])
        allowed = {}
        tech = np.array(["t1", "t2", "t3", "t1"])
        val = ontology_relaxed_macro_f1(yt, yp, allowed, tech)
        assert val == pytest.approx(1.0)

    def test_relaxed_accepts_alternative(self):
        yt = np.array([0, 1, 2, 0])
        yp = np.array([1, 1, 2, 0])
        allowed = {"t1": {0, 1}}
        tech = np.array(["t1", "t2", "t3", "t1"])
        val = ontology_relaxed_macro_f1(yt, yp, allowed, tech)
        assert val == pytest.approx(1.0)

    def test_relaxed_rejects_outside_set(self):
        yt = np.array([0, 1])
        yp = np.array([2, 2])
        allowed = {"t1": {0, 1}}
        tech = np.array(["t1", "t2"])
        val = ontology_relaxed_macro_f1(yt, yp, allowed, tech)
        assert val < 1.0
