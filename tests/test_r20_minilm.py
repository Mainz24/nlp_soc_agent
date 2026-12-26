"""Tests for R20 (T17): MiniLM Fine-Tuning on Kaggle GPU (Per-Fold Dispatch, Watchdog & HF Hub Lineage)."""

from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from omegaconf import OmegaConf

from soc_agent.cli import main as cli_main
from soc_agent.dispatch import (
    BudgetExceededError,
    GPUBudgetLedger,
    KaggleDispatcher,
    KernelBuilder,
    PreflightGateError,
    _build_embedded_soc_agent_payload,
    dispatch_job,
    resolve_task_and_quota,
)
from soc_agent.hub import (
    HFHubPublisher,
    SessionWatchdogCallback,
)
from soc_agent.preflight import generate_preflight_stamp
from soc_agent.tracking import LocalJsonExperimentTracker
from soc_agent.training import (
    HFTrainerWrapper,
    VertexMetricsCallback,
    WeightedTrainer,
    setup_tokenizer_and_model,
)


def test_r20_1_minilm_config_and_model_setup() -> None:
    """R20.1: Verify configs/model/minilm.yaml specification and mocked setup_tokenizer_and_model."""
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "model" / "minilm.yaml"
    assert cfg_path.is_file()

    cfg = OmegaConf.load(str(cfg_path))
    assert cfg.architecture == "minilm"
    assert cfg.pretrained_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert int(cfg.num_classes) == 14
    assert int(cfg.max_seq_length) == 256
    assert "Mainz24/minilm-soc-tactic" in str(cfg.hf_repo_id)

    mock_tokenizer = MagicMock()
    mock_tokenizer.__len__.return_value = 30528
    mock_model = MagicMock()

    with (
        patch(
            "soc_agent.training.tokenizer_utils.AutoTokenizer.from_pretrained",
            return_value=mock_tokenizer,
        ) as mock_tok_cls,
        patch(
            "soc_agent.training.tokenizer_utils.AutoModelForSequenceClassification.from_pretrained",
            return_value=mock_model,
        ) as mock_mod_cls,
    ):
        tok, mod = setup_tokenizer_and_model(
            "sentence-transformers/all-MiniLM-L6-v2",
            num_labels=14,
        )
        assert tok is mock_tokenizer
        assert mod is mock_model
        mock_tok_cls.assert_called_once_with(
            "sentence-transformers/all-MiniLM-L6-v2",
            cache_dir=None,
        )
        mock_mod_cls.assert_called_once_with(
            "sentence-transformers/all-MiniLM-L6-v2",
            num_labels=14,
            cache_dir=None,
        )


def test_r20_2_kernel_builder_per_fold_metadata_and_script(tmp_path: Path) -> None:
    """R20.2: Verify per-fold slug generation, metadata invariants, and fold split code in main.py."""
    builder = KernelBuilder(username="mainz24", output_dir=tmp_path / "kaggle")

    # 1. Metadata for fold 0..4
    for fold_idx in range(5):
        meta = builder.build_metadata(task_slug="minilm", fold=fold_idx)
        assert meta["id"] == f"mainz24/soc-agent-minilm-fold{fold_idx}"
        assert meta["enable_gpu"] is True
        assert meta["enable_internet"] is True
        assert meta["is_private"] is True
        assert "mainz24/soc-dsl-parquet" in meta["dataset_sources"]

    # 2. Invalid fold values rejected
    for bad_fold in (-1, 5, 99, True):
        with pytest.raises(ValueError, match="Invalid fold"):
            builder.build_metadata(task_slug="minilm", fold=bad_fold)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Invalid fold"):
            builder.build_script(model_name="minilm", fold=bad_fold)  # type: ignore[arg-type]

    # 3. Generated script for minilm with fold=0
    script_fold0 = builder.build_script(model_name="minilm", fold=0)
    assert '_EMBEDDED_PKG_B64 = b"' in script_fold0
    assert '_pkg_dest = Path("/kaggle/working/_embedded_soc_agent")' in script_fold0
    assert (
        "with zipfile.ZipFile(io.BytesIO(base64.b64decode(_EMBEDDED_PKG_B64))) as _zf:"
        in script_fold0
    )
    assert script_fold0.index("_EMBEDDED_PKG_B64") < script_fold0.index(
        "from soc_agent.data.kaggle_source"
    )
    assert "sentence-transformers/all-MiniLM-L6-v2" in script_fold0
    assert '"max_seq_length": 256' in script_fold0
    assert "_HYDRA_CONFIG_JSON" in script_fold0
    assert "set_seed(" in script_fold0
    assert '("text", "label_tactic", "fold")' in script_fold0
    assert "df[fold_series != fold_idx]" in script_fold0
    assert "df[fold_series == fold_idx]" in script_fold0
    assert "_DEFAULT_FOLD: Optional[int | str] = 0" in script_fold0
    assert "WeightedTrainer" in script_fold0
    assert "VertexMetricsCallback" in script_fold0
    assert "SessionWatchdogCallback" in script_fold0
    assert "max_session_hours=12.0" in script_fold0
    assert "safety_margin_minutes=45.0" in script_fold0
    assert "Mainz24/minilm-soc-tactic" in script_fold0
    assert 'revision = f"fold-{fold_idx}"' in script_fold0
    assert "link_hf_model_to_tracker" in script_fold0

    # 4. Generated script without fold (smoke/default mode) uses default fold plan
    script_smoke = builder.build_script(model_name="smoke", fold=None)
    assert "_DEFAULT_FOLD: Optional[int | str] = None" in script_smoke
    assert "_split_inner_train_val" in script_smoke


def test_r20_2_and_r20_4_generated_kernel_execution_mocked(tmp_path: Path) -> None:
    """R20.2, R20.3 & R20.4: Execute generated main.py in-process with zero-network mocks."""
    builder = KernelBuilder(username="mainz24", output_dir=tmp_path / "kernel_exec")
    build_res = builder.build(
        model_or_task="minilm",
        output_dir=tmp_path / "kernel_exec" / "minilm-fold2",
        fold=2,
        min_rows=16,
    )
    script_path = build_res["script_path"]
    script_code = script_path.read_text(encoding="utf-8")

    # Compile and load generated module namespace
    namespace: dict[str, Any] = {"__name__": "kaggle_main_fold2"}
    exec(compile(script_code, str(script_path), "exec"), namespace)
    run_training_fn = namespace["run_training"]

    # Create synthetic 45-row DataFrame with folds 0..2 (15 rows per fold)
    synthetic_df = pd.DataFrame(
        [
            {
                "text": f"[HOST] srv-{i} [PROC] cmd.exe [CMD] whoami {i}",
                "label_tactic": i % 14,
                "fold": i % 3,
            }
            for i in range(45)
        ]
    )
    parquet_path = tmp_path / "tactics_v1.parquet"
    synthetic_df.to_parquet(parquet_path, index=False)

    captured_splits: dict[str, pd.DataFrame] = {}
    captured_callbacks: list[Any] = []
    tracker_out_dir = tmp_path / "tracker_outputs"

    def fake_prepare_dataset(
        df: pd.DataFrame,
        tokenizer: Any,
        text_col: str = "text",
        label_col: str = "label_tactic",
        max_length: int = 256,
        label2id: Any = None,
    ) -> list[dict[str, Any]]:
        if "train" not in captured_splits:
            captured_splits["train"] = df.copy()
        elif "eval" not in captured_splits:
            captured_splits["eval"] = df.copy()
        else:
            captured_splits["holdout"] = df.copy()
        assert max_length == 256
        return [{"input_ids": [1, 2], "attention_mask": [1, 1], "labels": 0}] * len(df)

    import numpy as np

    mock_trainer = MagicMock(spec=WeightedTrainer)
    mock_trainer.evaluate.return_value = {"eval_loss": 0.5, "eval_macro_f1": 0.5}
    mock_trainer.predict.return_value = SimpleNamespace(
        predictions=np.zeros((15, 14), dtype=np.float32)
    )
    mock_Publisher_instance = MagicMock(spec=HFHubPublisher)

    def fake_create_trainer(**kwargs: Any) -> Any:
        cbs = list(kwargs.get("callbacks") or [])
        if kwargs.get("tracker") is not None:
            cbs.insert(0, VertexMetricsCallback(kwargs["tracker"]))
        captured_callbacks.extend(cbs)
        mock_trainer.callback_handler = SimpleNamespace(callbacks=cbs)
        return mock_trainer

    real_tracker = LocalJsonExperimentTracker(
        experiment_name="mitre_tactic_triage",
        output_dir=str(tracker_out_dir),
    )

    with (
        patch.object(
            namespace["KaggleDatasetSource"],
            "resolve_path",
            return_value=parquet_path,
        ),
        patch.dict(
            namespace,
            {
                "setup_tokenizer_and_model": MagicMock(
                    return_value=(MagicMock(), MagicMock())
                ),
                "HFHubPublisher": MagicMock(return_value=mock_Publisher_instance),
                "LocalJsonExperimentTracker": MagicMock(return_value=real_tracker),
                "push_trained_model_safe": MagicMock(
                    return_value=(
                        "1234567890abcdef1234567890abcdef12345678",
                        None,
                    )
                ),
            },
        ),
        patch.object(
            namespace["HFTrainerWrapper"],
            "prepare_dataset",
            side_effect=fake_prepare_dataset,
        ),
        patch.object(
            namespace["HFTrainerWrapper"],
            "create_trainer",
            side_effect=fake_create_trainer,
        ),
    ):
        rc = run_training_fn()
        assert rc == 0

    # Verify R20.2 & R04 per-fold partitioning:
    # fold != 2 -> 30 outer train rows split into inner train + inner val; fold == 2 -> 15 holdout OOF rows
    assert len(captured_splits["train"]) + len(captured_splits["eval"]) == 30
    assert 2 not in set(captured_splits["train"]["fold"].unique())
    assert 2 not in set(captured_splits["eval"]["fold"].unique())
    assert len(captured_splits["holdout"]) == 15
    assert set(captured_splits["holdout"]["fold"].unique()) == {2}

    # Verify R20.3 callbacks attached (VertexMetricsCallback + SessionWatchdogCallback with 11h15m cutoff)
    assert any(isinstance(cb, VertexMetricsCallback) for cb in captured_callbacks)
    watchdog_cbs = [cb for cb in captured_callbacks if isinstance(cb, SessionWatchdogCallback)]
    assert len(watchdog_cbs) == 1
    assert watchdog_cbs[0].cutoff_seconds == pytest.approx(40500.0)
    assert watchdog_cbs[0].fold == 2
    assert watchdog_cbs[0].repo_id == "Mainz24/minilm-soc-tactic"

    # Verify R20.4 HF Hub SHA and revision linked to tracker
    assert real_tracker._params["hf_repo_id"] == "Mainz24/minilm-soc-tactic"
    assert real_tracker._params["hf_commit_sha"] == "1234567890abcdef1234567890abcdef12345678"
    assert real_tracker._params["hf_fold"] == 2
    assert real_tracker._params["hf_revision"] == "fold-2"
    assert (
        real_tracker._artifact_refs["hf_model_hub"]
        == "https://huggingface.co/Mainz24/minilm-soc-tactic/commit/1234567890abcdef1234567890abcdef12345678"
    )

    # Verify missing 'fold' column in dataset raises ValueError
    no_fold_df = pd.DataFrame([{"text": "sample", "label_tactic": 0}])
    no_fold_parquet = tmp_path / "no_fold.parquet"
    no_fold_df.to_parquet(no_fold_parquet, index=False)
    with patch.object(
        namespace["KaggleDatasetSource"],
        "resolve_path",
        return_value=no_fold_parquet,
    ):
        with pytest.raises(ValueError, match="fold"):
            run_training_fn()


def test_r20_3_harness_attaches_watchdog_and_vertex_callbacks() -> None:
    """R20.3: HFTrainerWrapper.create_trainer wires both VertexMetricsCallback and SessionWatchdogCallback."""
    tracker = MagicMock()
    watchdog = SessionWatchdogCallback(
        max_session_hours=12.0,
        safety_margin_minutes=45.0,
        repo_id="mainz24/minilm-soc-tactic-fold0",
        fold=0,
    )

    with patch("soc_agent.training.harness.WeightedTrainer") as mock_weighted_trainer:
        HFTrainerWrapper.create_trainer(
            model=MagicMock(),
            tokenizer=MagicMock(),
            train_dataset=MagicMock(),
            eval_dataset=MagicMock(),
            tracker=tracker,
            callbacks=[watchdog],
        )
        call_kwargs = mock_weighted_trainer.call_args.kwargs
        cbs = call_kwargs["callbacks"]
        assert any(isinstance(cb, VertexMetricsCallback) for cb in cbs)
        assert watchdog in cbs


def test_r20_5_dispatcher_and_budget_per_fold(tmp_path: Path) -> None:
    """R20.5: KaggleDispatcher and GPUBudgetLedger support --fold 0..4 with 0.6h per-fold quota."""
    stamp_file = tmp_path / ".preflight_passed"
    ledger_file = tmp_path / "gpu_budget.json"
    out_dir = tmp_path / "outputs" / "kaggle"

    # 1. Quota resolution for minilm per-fold vs full task
    assert resolve_task_and_quota("minilm") == ("T17_minilm", pytest.approx(3.0))
    for fold_idx in range(5):
        task_name, quota = resolve_task_and_quota("minilm", fold=fold_idx)
        assert task_name == f"minilm-fold{fold_idx}"
        assert quota == pytest.approx(0.6)
        assert resolve_task_and_quota(f"minilm-fold{fold_idx}") == (
            f"minilm-fold{fold_idx}",
            pytest.approx(0.6),
        )

    # 2. Preflight gate blocks when stamp is missing
    dispatcher = KaggleDispatcher(
        stamp_path=stamp_file,
        ledger_path=ledger_file,
        output_dir=out_dir,
    )
    with pytest.raises(PreflightGateError):
        dispatcher.dispatch(model="minilm", fold=0, dry_run=True)

    # 3. Dry-run with valid preflight stamp
    generate_preflight_stamp(output_path=stamp_file, runtime_seconds=2.5)
    dry_res = dispatcher.dispatch(model="minilm", fold=0, dry_run=True)
    assert dry_res.status == "dry_run"
    assert dry_res.model == "minilm"
    assert dry_res.task_name == "minilm-fold0"
    assert dry_res.fold == 0
    assert dry_res.kernel_id == "mainz24/soc-agent-minilm-fold0"
    assert dry_res.requested_hours == pytest.approx(0.6)
    assert dry_res.used_hours == pytest.approx(0.0)
    assert dry_res.kernel_dir == out_dir / "minilm-fold0"
    assert (out_dir / "minilm-fold0" / "kernel-metadata.json").is_file()
    assert (out_dir / "minilm-fold0" / "main.py").is_file()

    # 4. Dispatch all 5 folds in mocked live mode (5 * 0.6h = 3.0h total)
    mock_proc = MagicMock(returncode=0, stdout="Kernel pushed OK", stderr="")
    with patch("soc_agent.dispatch.dispatcher.subprocess.run", return_value=mock_proc) as mock_run:
        for fold_idx in range(5):
            res = dispatch_job(
                model="minilm",
                fold=fold_idx,
                compute="kaggle",
                dry_run=False,
                stamp_path=stamp_file,
                ledger_path=ledger_file,
                output_dir=out_dir,
            )
            assert res.status == "dispatched"
            assert res.task_name == f"minilm-fold{fold_idx}"
            assert res.fold == fold_idx
            assert res.requested_hours == pytest.approx(0.6)
            assert res.kernel_dir == out_dir / f"minilm-fold{fold_idx}"

        assert mock_run.call_count == 5

    reloaded_ledger = GPUBudgetLedger(ledger_path=ledger_file)
    assert reloaded_ledger.used_hours == pytest.approx(3.0)
    assert reloaded_ledger.remaining_hours == pytest.approx(19.0)
    recorded_tasks = [entry["task_name"] for entry in reloaded_ledger.entries]
    assert recorded_tasks == [f"minilm-fold{i}" for i in range(5)]

    # 5. Explicit --budget-hours override is respected
    override_res = dispatcher.dispatch(
        model="minilm",
        fold=0,
        budget_hours=0.75,
        dry_run=True,
    )
    assert override_res.requested_hours == pytest.approx(0.75)

    # 6. Budget cap overflow raises BudgetExceededError
    with pytest.raises(BudgetExceededError, match="GPU budget exceeded"):
        dispatcher.dispatch(
            model="minilm",
            fold=1,
            budget_hours=20.0,
            dry_run=True,
        )


def test_r20_5_and_r20_6_cli_dispatch_minilm_fold_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R20.5 & R20.6: CLI `soc-agent dispatch --model minilm --fold 0 --dry-run` with zero network calls."""
    stamp_file = tmp_path / ".preflight_passed"
    ledger_file = tmp_path / "gpu_budget.json"
    out_dir = tmp_path / "outputs" / "kaggle"
    generate_preflight_stamp(output_path=stamp_file, runtime_seconds=1.8)

    with (
        patch("soc_agent.dispatch.dispatcher.subprocess.run") as mock_subproc,
        patch("soc_agent.hub.publisher.HfApi") as mock_hf_api,
    ):
        rc = cli_main(
            [
                "dispatch",
                "--model",
                "minilm",
                "--fold",
                "0",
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
        mock_subproc.assert_not_called()
        mock_hf_api.assert_not_called()

    captured = capsys.readouterr()
    assert "Dispatch status: dry_run" in captured.out
    assert "minilm (minilm-fold0)" in captured.out
    assert "mainz24/soc-agent-minilm-fold0" in captured.out
    assert "requested=0.60h" in captured.out

    expected_dir = out_dir / "minilm-fold0"
    assert (expected_dir / "kernel-metadata.json").is_file()
    assert (expected_dir / "main.py").is_file()

    meta = json.loads((expected_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "mainz24/soc-agent-minilm-fold0"
    script_text = (expected_dir / "main.py").read_text(encoding="utf-8")
    assert '_EMBEDDED_PKG_B64 = b"' in script_text
    assert "sentence-transformers/all-MiniLM-L6-v2" in script_text
    assert "Mainz24/minilm-soc-tactic" in script_text
    assert "link_hf_model_to_tracker" in script_text


def test_r20_bootstrap_embedded_soc_agent_payload_and_extraction(tmp_path: Path) -> None:
    """R20_BOOTSTRAP.1 & R20_BOOTSTRAP.2: Verify embedded base64 zip payload, exclusions, fallback, and extraction."""
    b64_payload = _build_embedded_soc_agent_payload()
    assert isinstance(b64_payload, str) and len(b64_payload) > 100

    raw_zip = base64.b64decode(b64_payload.encode("ascii"))
    extract_dir = tmp_path / "_embedded_soc_agent"
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        names = zf.namelist()
        assert "soc_agent/__init__.py" in names
        assert "soc_agent/data/kaggle_source.py" in names
        assert "soc_agent/hub/__init__.py" in names
        assert "soc_agent/tracking.py" in names
        assert "soc_agent/training/__init__.py" in names
        assert not any(
            "__pycache__" in n or ".pytest_cache" in n or n.endswith(".pyc") for n in names
        )
        zf.extractall(extract_dir)

    assert (extract_dir / "soc_agent" / "__init__.py").is_file()
    assert (extract_dir / "soc_agent" / "data" / "kaggle_source.py").is_file()

    # Verify fallback stub when repo_root does not contain src/soc_agent
    empty_root = tmp_path / "empty_repo"
    empty_root.mkdir(parents=True, exist_ok=True)
    fallback_b64 = _build_embedded_soc_agent_payload(repo_root=empty_root)
    fallback_dir = tmp_path / "fallback_extract"
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(fallback_b64.encode("ascii")))) as zf_fb:
        assert "soc_agent/__init__.py" in zf_fb.namelist()
        zf_fb.extractall(fallback_dir)
    assert (fallback_dir / "soc_agent" / "__init__.py").is_file()


# =============================================================================
# B1, B3, B4: Orchestrator Budget/Report, Inner Split, Class Weights, OOF
# =============================================================================


def test_b1_orchestrator_budget_and_report_no_fake_entries(tmp_path: Path) -> None:
    """B1: update_gpu_budget derives from actuals only; write_final_report writes under outputs/."""
    from scripts.orchestrate_folds import update_gpu_budget, write_final_report

    # Empty workdir (no runs) -> 0 used hours, no fake minilm-fold* entries
    summary_empty = update_gpu_budget(workdir=tmp_path, folds_data={})
    assert summary_empty["used_hours"] == 0.0
    assert summary_empty["remaining_hours"] == 22.0

    # Zero-runtime fold -> skipped, no fabricated 0h success entry recorded
    summary_zero = update_gpu_budget(workdir=tmp_path, folds_data={0: {"train_runtime": 0.0}})
    assert summary_zero["used_hours"] == 0.0
    budget_file = tmp_path / "gpu_budget.json"
    assert budget_file.is_file()
    import json

    budget_data = json.loads(budget_file.read_text(encoding="utf-8"))
    entries = budget_data.get("entries", [])
    assert all(e.get("task_name") != "minilm-fold0" for e in entries)

    # With harvested fold runtime -> recorded accurately
    summary_real = update_gpu_budget(
        workdir=tmp_path,
        folds_data={0: {"train_runtime": 1800.0}},
    )
    assert summary_real["used_hours"] == pytest.approx(0.5, abs=1e-4)

    report_path = write_final_report(
        folds_data={0: {"eval_loss": 0.2, "eval_accuracy": 0.9, "eval_weighted_f1": 0.88, "eval_macro_f1": 0.85, "train_runtime": 1800.0}},
        workdir=tmp_path,
        budget_summary=summary_real,
    )
    assert report_path == tmp_path / "outputs" / "ML_RUN_REPORT.md"
    assert report_path.is_file()
    assert not (tmp_path / "ML_RUN_REPORT.md").exists()


def test_b3_b4_inner_split_class_weights_and_compute_oof_frame(tmp_path: Path) -> None:
    """B3 & B4: Exercise StratifiedGroupKFold inner split, class_weights helper, and _compute_oof_frame."""
    import importlib.util

    import numpy as np

    from soc_agent.labeling.class_balancer import compute_class_weights

    # 1. Class weights real calculation
    weights = compute_class_weights({"execution": 30, "discovery": 10})
    assert len(weights) == 2
    assert float(weights["discovery"]) > float(weights["execution"])

    # 2. Build generated main.py and exercise real _split_inner_train_val + _compute_oof_frame
    builder = KernelBuilder(output_dir=tmp_path / "build")
    build_res = builder.build(model_or_task="minilm", fold=0)
    spec = importlib.util.spec_from_file_location("gen_main_b4", str(build_res["script_path"]))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    df = pd.DataFrame(
        {
            "text": [f"ev {i}" for i in range(12)],
            "recording_id": [f"g{i // 2}" for i in range(12)],
            "_label_id": [i % 2 for i in range(12)],
        }
    )
    tr_df, va_df = mod._split_inner_train_val(df, seed=42, val_fraction=0.25)
    assert len(tr_df) + len(va_df) == len(df)
    assert set(tr_df["recording_id"]).isdisjoint(set(va_df["recording_id"]))

    holdout_df = pd.DataFrame({"_orig_idx": [10, 20], "_label_id": [0, 1]})

    # Valid predictions -> real probabilities & argmax
    mock_trainer_ok = MagicMock()
    mock_trainer_ok.predict.return_value = SimpleNamespace(
        predictions=np.array([[2.0, 0.5], [0.1, 3.0]], dtype=np.float32)
    )
    oof_df = mod._compute_oof_frame(mock_trainer_ok, holdout_ds=[], holdout_df=holdout_df, fold_idx=0, num_labels=2)
    assert list(oof_df["y_pred"]) == [0, 1]
    assert list(oof_df["idx"]) == [10, 20]

    # B4.2: Missing predictions (None) -> ValueError
    mock_trainer_none = MagicMock()
    mock_trainer_none.predict.return_value = SimpleNamespace(predictions=None)
    with pytest.raises(ValueError, match="missing predictions"):
        mod._compute_oof_frame(mock_trainer_none, holdout_ds=[], holdout_df=holdout_df, fold_idx=0, num_labels=2)

    # B4.2: Invalid shape -> ValueError
    mock_trainer_bad_shape = MagicMock()
    mock_trainer_bad_shape.predict.return_value = SimpleNamespace(predictions=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="Invalid predictions shape"):
        mod._compute_oof_frame(mock_trainer_bad_shape, holdout_ds=[], holdout_df=holdout_df, fold_idx=0, num_labels=2)

    # B4.2: Unsupported type -> ValueError
    mock_trainer_bad_type = MagicMock()
    mock_trainer_bad_type.predict.return_value = SimpleNamespace(predictions="invalid")
    with pytest.raises(ValueError, match="Unsupported predictions type"):
        mod._compute_oof_frame(mock_trainer_bad_type, holdout_ds=[], holdout_df=holdout_df, fold_idx=0, num_labels=2)
