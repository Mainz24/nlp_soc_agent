"""Tests for T19 Hierarchical SecBERT (R01-R05): window index, aggregator, kernel script, config & dispatch."""

from __future__ import annotations

import ast
import json
import py_compile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch
from torch import nn

from soc_agent.cli import main as cli_main
from soc_agent.dispatch import GPUBudgetLedger, KaggleDispatcher, KernelBuilder
from soc_agent.modeling import (
    WindowAggregator,
    WindowIndex,
    build_window_index,
    compute_hierarchical_oof_metrics,
)
from soc_agent.preflight import generate_preflight_stamp


def _make_synthetic_host_df(
    host_sizes: dict[str, int],
    *,
    num_classes: int = 8,
    n_folds: int = 3,
) -> pd.DataFrame:
    """Create a synthetic multi-host DataFrame with deterministic timestamps, labels, and folds."""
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
                    "label_id": (host_idx * 3 + i) % num_classes,
                    "fold": fold_val,
                    "event_uid": f"{host}_e{i}",
                }
            )
        host_idx += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. build_window_index (R01)
# ---------------------------------------------------------------------------


class TestBuildWindowIndex:
    """Unit tests for deterministic single-host sliding window index builder."""

    def test_host_isolation_and_exact_n_windows(self) -> None:
        """Hosts [7, 5, 3] with K=5 -> (7-5+1)+(5-5+1)+0 = 4 windows, 11 boundary rows dropped."""
        df = _make_synthetic_host_df({"host_a": 7, "host_b": 5, "host_c": 3})
        idx = build_window_index(df, k=5)

        assert isinstance(idx, WindowIndex)
        assert idx.n_windows == 4
        assert idx.n_input_rows == 15
        assert idx.excluded_boundary_rows == 11
        assert idx.win_rows.shape == (4, 5)
        assert idx.win_rows.dtype == np.int32
        assert idx.last_idx.shape == (4,)
        assert idx.last_idx.dtype == np.int32
        assert idx.y.shape == (4,)
        assert idx.y.dtype == np.int64
        assert idx.fold.shape == (4,)
        assert idx.fold.dtype == np.int64

        # Every window must be strictly within a single host (host_c excluded completely)
        hosts = df["host"].to_numpy()
        for row_indices in idx.win_rows:
            win_hosts = set(hosts[row_indices].tolist())
            assert len(win_hosts) == 1
            assert "host_c" not in win_hosts

        # last_idx, y, and fold match the LAST event of each window
        np.testing.assert_array_equal(idx.last_idx, idx.win_rows[:, -1])
        np.testing.assert_array_equal(idx.y, df["label_id"].to_numpy(dtype=np.int64)[idx.last_idx])
        np.testing.assert_array_equal(idx.fold, df["fold"].to_numpy(dtype=np.int64)[idx.last_idx])

    def test_determinism_ties_resolved_by_orig_idx(self) -> None:
        """Ties on (host, ts) are broken deterministically by input row order (_orig_idx)."""
        ts_tie = pd.Timestamp("2026-01-01T12:00:00Z")
        ts_later = pd.Timestamp("2026-01-01T12:01:00Z")
        # Interleave two hosts and create 4 tied rows on host_a at ts_tie + 1 later row
        df = pd.DataFrame(
            {
                "host": ["host_a", "host_b", "host_a", "host_a", "host_a", "host_a"],
                "ts": [ts_tie, ts_tie, ts_tie, ts_tie, ts_later, ts_tie],
                "label_id": [1, 0, 2, 3, 7, 4],
                "fold": [0, 1, 0, 0, 0, 0],
            }
        )
        # For host_a: ts_tie rows have _orig_idx [0, 2, 3, 5], then ts_later has _orig_idx 4.
        # Sorted order for host_a: [0, 2, 3, 5, 4]
        idx = build_window_index(df, k=3)
        expected_win_rows = np.array(
            [
                [0, 2, 3],
                [2, 3, 5],
                [3, 5, 4],
            ],
            dtype=np.int32,
        )
        np.testing.assert_array_equal(idx.win_rows, expected_win_rows)
        np.testing.assert_array_equal(idx.last_idx, np.array([3, 5, 4], dtype=np.int32))
        np.testing.assert_array_equal(idx.y, np.array([3, 4, 7], dtype=np.int64))

        # Repeated calls on the same frame are bit-for-bit identical
        idx_repeat = build_window_index(df, k=3)
        np.testing.assert_array_equal(idx.win_rows, idx_repeat.win_rows)

        # For distinct timestamps, shuffling input rows yields identical chronological event sequences
        df_distinct = _make_synthetic_host_df({"h1": 6, "h2": 5})
        df_shuffled = df_distinct.sample(frac=1.0, random_state=123).reset_index(drop=True)
        idx_orig = build_window_index(df_distinct, k=4)
        idx_shuf = build_window_index(df_shuffled, k=4)
        orig_uids = [
            tuple(df_distinct["event_uid"].iloc[r].tolist()) for r in idx_orig.win_rows
        ]
        shuf_uids = [
            tuple(df_shuffled["event_uid"].iloc[r].tolist()) for r in idx_shuf.win_rows
        ]
        assert orig_uids == shuf_uids
        np.testing.assert_array_equal(idx_orig.y, idx_shuf.y)
        np.testing.assert_array_equal(idx_orig.fold, idx_shuf.fold)

    @pytest.mark.parametrize("k", [1, 5, 7])
    def test_window_sizes_k_1_5_7_shapes_and_polars_parity(self, k: int) -> None:
        """K in {1, 5, 7} produces expected shapes, dtypes, and pandas/polars parity."""
        df_pd = _make_synthetic_host_df({"h1": 9, "h2": 7, "h3": 4})
        df_pl = pl.from_pandas(df_pd)

        idx_pd = build_window_index(df_pd, k=k)
        idx_pl = build_window_index(df_pl, k=k)

        expected_n = sum(max(0, sz - k + 1) for sz in (9, 7, 4))
        assert idx_pd.win_rows.shape == (expected_n, k)
        assert idx_pd.win_rows.dtype == np.int32
        assert idx_pd.last_idx.shape == (expected_n,)
        assert idx_pd.last_idx.dtype == np.int32
        assert idx_pd.y.shape == (expected_n,)
        assert idx_pd.y.dtype == np.int64
        assert idx_pd.fold.shape == (expected_n,)
        assert idx_pd.fold.dtype == np.int64
        assert idx_pd.excluded_boundary_rows == len(df_pd) - expected_n

        np.testing.assert_array_equal(idx_pd.win_rows, idx_pl.win_rows)
        np.testing.assert_array_equal(idx_pd.last_idx, idx_pl.last_idx)
        np.testing.assert_array_equal(idx_pd.y, idx_pl.y)
        np.testing.assert_array_equal(idx_pd.fold, idx_pl.fold)

    def test_rejects_null_ts_and_invalid_k(self) -> None:
        """Null/NaT timestamps and k < 1 are rejected with ValueError."""
        df = _make_synthetic_host_df({"h1": 5})

        for bad_k in (0, -1, -5, False):
            with pytest.raises(ValueError, match="k must be an integer >= 1"):
                build_window_index(df, k=bad_k)  # type: ignore[arg-type]

        df_null_ts = df.copy()
        df_null_ts.loc[2, "ts"] = pd.NaT
        with pytest.raises(ValueError, match="ts"):
            build_window_index(df_null_ts, k=3)

        pl_null_ts = pl.DataFrame(
            {
                "host": ["h1", "h1", "h1"],
                "ts": [1, None, 3],
                "label_id": [0, 1, 0],
                "fold": [0, 0, 0],
            }
        )
        with pytest.raises(ValueError, match="ts"):
            build_window_index(pl_null_ts, k=2)


# ---------------------------------------------------------------------------
# 2. WindowAggregator (R02)
# ---------------------------------------------------------------------------


class TestWindowAggregator:
    """Unit tests for the 2-layer Transformer WindowAggregator."""

    @pytest.mark.parametrize("k", [1, 5, 7])
    def test_forward_shapes_with_and_without_mask(self, k: int) -> None:
        """Logits have shape (B, num_labels) and finite values for K in {1, 5, 7}."""
        model = WindowAggregator(num_labels=8, max_window=7, seed=42)
        model.eval()

        batch_size = 4
        emb = torch.randn(batch_size, k, 768)
        logits_no_mask = model(emb)
        assert logits_no_mask.shape == (batch_size, 8)
        assert torch.isfinite(logits_no_mask).all()

        mask = torch.ones(batch_size, k, dtype=torch.bool)
        if k > 1:
            mask[0, 0] = False  # partial padding
            mask[1, : k - 1] = False  # single valid position
        mask[2, :] = False  # all-False row exercises mean fallback without NaN

        logits_masked = model(emb, mask=mask)
        assert logits_masked.shape == (batch_size, 8)
        assert torch.isfinite(logits_masked).all()

    def test_parameter_count_and_gradients(self) -> None:
        """Parameter count is in [1M, 3M] and backward produces finite grads across all submodules."""
        model = WindowAggregator(
            num_labels=8,
            encoder_dim=768,
            d_model=256,
            n_layers=2,
            n_heads=4,
            ff_dim=512,
            dropout=0.15,
            max_window=7,
            seed=42,
        )
        n_params = model.num_parameters
        assert 1_000_000 <= n_params <= 3_000_000

        model.train()
        emb = torch.randn(6, 5, 768)
        targets = torch.randint(0, 8, (6,))
        logits = model(emb)
        loss = nn.CrossEntropyLoss()(logits, targets)
        loss.backward()

        for module_name, module in (
            ("input_proj", model.input_proj),
            ("pos_embedding", model.pos_embedding),
            ("encoder", model.encoder),
            ("attn_pool", model.attn_pool),
            ("classifier", model.classifier),
        ):
            grads = [p.grad for p in module.parameters() if p.requires_grad]
            assert grads and all(g is not None for g in grads), f"Missing grad in {module_name}"
            assert all(torch.isfinite(g).all() for g in grads if g is not None), (
                f"Non-finite grad in {module_name}"
            )
            total_norm = sum(float(g.abs().sum().item()) for g in grads if g is not None)
            assert total_norm > 0.0, f"Zero grad norm in {module_name}"

    def test_deterministic_init_under_manual_seed(self) -> None:
        """Identical torch.manual_seed produces identical initial weights and forward outputs."""
        torch.manual_seed(1337)
        m1 = WindowAggregator(num_labels=8, max_window=7)
        torch.manual_seed(1337)
        m2 = WindowAggregator(num_labels=8, max_window=7)

        for (n1, p1), (n2, p2) in zip(
            m1.state_dict().items(), m2.state_dict().items(), strict=True
        ):
            assert n1 == n2
            assert torch.equal(p1, p2)

        m1.eval()
        m2.eval()
        x = torch.randn(3, 5, 768)
        assert torch.equal(m1(x), m2(x))


# ---------------------------------------------------------------------------
# 3. Kernel script rendering (R03)
# ---------------------------------------------------------------------------


class TestHierarchicalKernelRendering:
    """Verify generated Kaggle script for hierarchical_secbert and non-regression of single-event."""

    @pytest.mark.parametrize("fold", ["all", 0])
    def test_hierarchical_script_contains_required_elements_and_compiles(
        self,
        tmp_path: Path,
        fold: int | str,
    ) -> None:
        """Generated hierarchical script meets R03 contract, has non-fatal HF push, and compiles."""
        builder = KernelBuilder(username="mainz24", output_dir=tmp_path / "kaggle")
        script = builder.build_script(model_name="hierarchical_secbert", fold=fold)

        # Valid Python via py_compile
        script_file = tmp_path / f"main_fold_{fold}.py"
        script_file.write_text(script, encoding="utf-8")
        py_compile.compile(str(script_file), doraise=True)

        # Frozen encoder load with Mainz24/secbert-soc-tactic and per-fold revision
        assert "Mainz24/secbert-soc-tactic" in script
        assert 'revision=f"fold-{fold_idx}"' in script
        assert "AutoModel.from_pretrained(" in script
        assert "AutoTokenizer.from_pretrained(" in script

        # Window sizes loop + single-event control K=1
        assert "for win_k in window_sizes:" in script
        assert "include_single_event_control" in script
        assert "if include_single_event_control and 1 not in window_sizes:" in script

        # Safe HF push, OOF metrics, _orig_idx / last_idx mapping
        assert "push_trained_model_safe(" in script
        assert "oof_metrics.json" in script
        assert "oof_predictions.parquet" in script
        assert '"_orig_idx"' in script
        assert "val_last_idx" in script
        assert "aggregator.pt" in script
        assert "encoder_reference.json" in script

        # KAGGLE_URL_BASE set once BEFORE kaggle_secrets import
        env_stmt = 'os.environ["KAGGLE_URL_BASE"] = "https://www.kaggle.com"'
        client_import = "from kaggle_secrets import UserSecretsClient"
        assert script.count(env_stmt) == 1
        assert script.index("import os") < script.index(env_stmt)
        assert script.index(env_stmt) < script.index(client_import)

        # AST check: NO raise inside any except handler guarding HF upload / link
        tree = ast.parse(script)
        run_training_fn = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "run_training"
        )
        hub_try_nodes: list[ast.Try] = []
        for node in ast.walk(run_training_fn):
            if isinstance(node, ast.Try):
                segment = ast.get_source_segment(script, node) or ""
                if "link_hf_model_to_tracker" in segment or "push_trained_model_safe" in segment:
                    hub_try_nodes.append(node)
        assert hub_try_nodes, "Expected try/except guarding HF Hub tracker link"
        for try_node in hub_try_nodes:
            for handler in try_node.handlers:
                raises = [n for n in ast.walk(handler) if isinstance(n, ast.Raise)]
                assert not raises, f"HF Hub except handler must not re-raise: {ast.dump(handler)}"

    def test_non_hierarchical_rendering_unchanged(self, tmp_path: Path) -> None:
        """Single-event secbert script still uses WeightedTrainer and NOT WindowAggregator."""
        builder = KernelBuilder(username="mainz24", output_dir=tmp_path / "kaggle")
        script = builder.build_script(model_name="secbert", fold="all")
        assert "WeightedTrainer" in script
        assert "WindowAggregator" not in script
        assert "_encode_all_events_frozen" not in script


# ---------------------------------------------------------------------------
# 4. Config composition, dispatch dry-run, and budget recording (R04)
# ---------------------------------------------------------------------------


class TestHierarchicalConfigAndDispatch:
    """Verify Hydra config composition and dispatch/budget wiring for hierarchical_secbert."""

    def test_composed_config_embedded_in_script(self, tmp_path: Path) -> None:
        """Composed config for hierarchical_secbert has all T19 keys and embeds them in script."""
        builder = KernelBuilder(username="mainz24", output_dir=tmp_path / "kaggle")
        cfg = builder.compose_hydra_config(
            "hierarchical_secbert",
            "hierarchical_secbert",
        )

        model_cfg = cfg["model"]
        assert model_cfg["architecture"] == "hierarchical_secbert"
        assert model_cfg["encoder_repo_id"] == "Mainz24/secbert-soc-tactic"
        assert model_cfg["window_sizes"] == [5, 7]
        assert model_cfg["include_single_event_control"] is True
        assert model_cfg["hf_repo_id"] == "Mainz24/hierarchical-secbert-soc-tactic"

        agg_cfg = model_cfg["aggregator"]
        assert agg_cfg["d_model"] == 256
        assert agg_cfg["n_layers"] == 2
        assert agg_cfg["n_heads"] == 4
        assert agg_cfg["ff_dim"] == 512
        assert agg_cfg["dropout"] == pytest.approx(0.15)

        train_cfg = model_cfg["train"]
        assert train_cfg["epochs"] == 12
        assert train_cfg["patience"] == 3
        assert train_cfg["batch_size"] == 512
        assert train_cfg["lr"] == pytest.approx(0.001)
        assert train_cfg["weight_decay"] == pytest.approx(0.01)
        assert train_cfg["encoder_batch_size"] == 128
        assert train_cfg["encoder_max_length"] == 128
        assert train_cfg["seed"] == 42

        # Verify embedded JSON inside generated script contains the composed config
        script = builder.build_script(model_name="hierarchical_secbert", fold="all")
        assert "Mainz24/secbert-soc-tactic" in script
        assert "Mainz24/hierarchical-secbert-soc-tactic" in script
        assert '"window_sizes": [5, 7]' in script
        assert '"include_single_event_control": true' in script
        assert '"d_model": 256' in script
        assert '"encoder_max_length": 128' in script

    def test_dispatch_dry_run_and_budget_hours_3_0(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Dispatch --model hierarchical_secbert --all-folds --budget-hours 3.0 works & records 3.0h."""
        stamp_file = tmp_path / ".preflight_passed"
        ledger_file = tmp_path / "gpu_budget.json"
        out_dir = tmp_path / "kaggle_hier"
        generate_preflight_stamp(output_path=stamp_file, runtime_seconds=2.5)

        # CLI dry-run
        rc = cli_main(
            [
                "dispatch",
                "--model",
                "hierarchical_secbert",
                "--all-folds",
                "--budget-hours",
                "3.0",
                "--dry-run",
                "--stamp-path",
                str(stamp_file),
                "--budget-path",
                str(ledger_file),
                "--output-dir",
                str(out_dir),
            ]
        )
        assert rc == 0
        captured = capsys.readouterr()
        assert "Dispatch status: dry_run" in captured.out
        assert "T19_hierarchical_secbert" in captured.out
        assert "mainz24/soc-agent-hierarchical-secbert-all-folds" in captured.out
        assert "requested=3.00h" in captured.out

        kernel_dir = out_dir / "hierarchical-secbert-all-folds"
        meta = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["id"] == "mainz24/soc-agent-hierarchical-secbert-all-folds"
        assert "mainz24/soc-dsl-parquet" in meta["dataset_sources"]

        script_text = (kernel_dir / "main.py").read_text(encoding="utf-8")
        assert "WindowAggregator" in script_text
        py_compile.compile(str(kernel_dir / "main.py"), doraise=True)

        # Mocked live dispatch records 3.0h under T19_hierarchical_secbert in tmp ledger
        dispatcher = KaggleDispatcher(
            stamp_path=stamp_file,
            ledger_path=ledger_file,
            output_dir=out_dir,
        )
        mock_proc = MagicMock(returncode=0, stdout="Kernel version 1 pushed", stderr="")
        with patch("soc_agent.dispatch.dispatcher.subprocess.run", return_value=mock_proc):
            res = dispatcher.dispatch(
                model="hierarchical_secbert",
                fold="all",
                all_folds=True,
                budget_hours=3.0,
                dry_run=False,
            )
        assert res.task_name == "T19_hierarchical_secbert"
        assert res.requested_hours == pytest.approx(3.0)
        assert res.kernel_id == "mainz24/soc-agent-hierarchical-secbert-all-folds"

        reloaded = GPUBudgetLedger(ledger_path=ledger_file)
        assert len(reloaded.entries) == 1
        assert reloaded.entries[0]["task_name"] == "T19_hierarchical_secbert"
        assert reloaded.entries[0]["actual_hours"] == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# 5. Hierarchical OOF metrics helper (R03.2c)
# ---------------------------------------------------------------------------


def test_compute_hierarchical_oof_metrics_structure() -> None:
    """compute_hierarchical_oof_metrics returns per_k, per_fold, pooled, per_class, logit_adjust."""
    oof_df = pd.DataFrame(
        {
            "k": [5, 5, 5, 5, 1, 1, 1, 1],
            "fold": [0, 0, 1, 1, 0, 0, 1, 1],
            "idx": [4, 5, 10, 11, 0, 1, 6, 7],
            "y_true": [0, 1, 0, 1, 0, 1, 0, 1],
            "y_pred": [0, 1, 0, 0, 0, 1, 1, 1],
            "proba": [
                [0.9, 0.1],
                [0.2, 0.8],
                [0.7, 0.3],
                [0.6, 0.4],
                [0.85, 0.15],
                [0.1, 0.9],
                [0.4, 0.6],
                [0.2, 0.8],
            ],
        }
    )
    metrics = compute_hierarchical_oof_metrics(
        oof_df,
        label2id={"benign": 0, "execution": 1},
        window_counts={"5": 4, "1": 4},
        excluded_boundary_rows={"5": 8, "1": 0},
        training_history={
            5: {0: {"epochs_trained": 4, "best_epoch": 2, "val_macro_f1_best": 1.0}},
            1: {0: {"epochs_trained": 3, "best_epoch": 1, "val_macro_f1_best": 1.0}},
        },
    )

    assert set(metrics.keys()) == {"per_k", "window_counts", "excluded_boundary_rows", "label2id"}
    assert set(metrics["per_k"].keys()) == {"5", "1"}
    assert metrics["excluded_boundary_rows"] == {"5": 8, "1": 0}
    for k_key in ("5", "1"):
        body = metrics["per_k"][k_key]
        assert set(body["per_fold"].keys()) == {"0", "1"}
        assert "macro_f1" in body["pooled"]
        assert "weighted_f1" in body["pooled"]
        assert "accuracy" in body["pooled"]
        assert body["pooled"]["n"] == 4
        assert set(body["per_class"].keys()) == {"benign", "execution"}
        assert "best_tau" in body["logit_adjust"]
        assert "best_macro_f1" in body["logit_adjust"]
        assert "sweep" in body["logit_adjust"]
        assert body["epochs_trained"]["0"] in (3, 4)
        assert body["best_epoch"]["0"] in (1, 2)
        assert body["val_macro_f1_best"]["0"] == pytest.approx(1.0)
