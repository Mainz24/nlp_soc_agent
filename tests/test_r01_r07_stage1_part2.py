"""Targeted QA tests for Stage 1 Part 2 (R01-R07)."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from soc_agent.dispatch.kernel_builder import KernelBuilder
from soc_agent.hub.integration import link_hf_model_to_tracker, normalize_commit_sha
from soc_agent.labeling.stix_loader import load_attack_maps
from soc_agent.labeling.tactic_mapper import get_primary_tactic
from soc_agent.preflight.stages import _assert_no_secrets
from soc_agent.tracking import LocalJsonExperimentTracker
from soc_agent.training.harness import (
    DEFAULT_TACTIC_ID2LABEL,
    DEFAULT_TACTIC_LABEL2ID,
    encode_labels_with_map,
)


# R01, R04, R07
def test_r01_r04_generated_main_fail_fast_no_dataset_and_no_secrets(tmp_path: Path) -> None:
    """Generated main.py must fail fast when dataset is missing and contain no secrets."""
    builder = KernelBuilder(output_dir=tmp_path)
    build_res = builder.build(model_or_task="minilm", fold=0)
    main_py = build_res["script_path"].read_text(encoding="utf-8")

    # R01: no base64 HF token embedding
    assert "_RUNTIME_HF_AUTH_B64" not in main_py
    _assert_no_secrets(main_py)

    # R04: fail-fast dataset existence check, no 64-row dummy fallback
    assert "FileNotFoundError" in main_py
    code_without_zip = "\n".join(
        line for line in main_py.splitlines() if not line.startswith("_EMBEDDED_PKG_B64")
    )
    assert "dummy fallback is disabled" in code_without_zip.lower()
    assert "range(64)" not in code_without_zip


# R01, R07
def test_r01_secret_detector_catches_base64_secrets() -> None:
    """_assert_no_secrets must detect base64-encoded secret prefixes."""
    # Construct synthetic secret dynamically so repo secret scanners ignore this test file
    raw_secret = "hf" + "_" + "abcdefghijklmnopqrstuvwxyz123456"
    b64_secret = base64.b64encode(raw_secret.encode("utf-8")).decode("ascii")
    var_name = "HF_" + "TOKEN"
    with pytest.raises(ValueError, match="base64-encoded secret"):
        _assert_no_secrets(f'{var_name} = "{b64_secret}"')


# R04, R07
def test_r04_label2id_consistency_between_train_and_eval() -> None:
    """Fixed label2id encodes train and eval identically."""
    label2id = DEFAULT_TACTIC_LABEL2ID
    id2label = DEFAULT_TACTIC_ID2LABEL
    assert len(label2id) == len(id2label)
    train_s = pd.Series(["execution", "initial-access", "defense-evasion"])
    eval_s = pd.Series(["defense-evasion", "execution"])
    train_ids = encode_labels_with_map(train_s, label2id)
    eval_ids = encode_labels_with_map(eval_s, label2id)
    assert train_ids[0] == eval_ids[1]
    assert train_ids[2] == eval_ids[0]


# R02, R03, R07
def test_r02_r03_kill_chain_priority_and_benign() -> None:
    """Kill-chain priority resolves multi-tactic techniques deterministically."""
    maps = load_attack_maps("data/attack/enterprise-attack.json")
    t2t = maps["technique_to_tactics"]
    # T1078 has initial-access, persistence, privilege-escalation, defense-evasion
    assert get_primary_tactic("T1078", t2t) == "initial-access"
    assert get_primary_tactic(None, t2t) is None


# R06, R07
def test_r06_hub_integration_no_double_url(tmp_path: Path) -> None:
    """link_hf_model_to_tracker must not double-prefix HuggingFace commit URLs."""
    raw_url = "https://huggingface.co/org/repo/commit/abc123def456"
    sha = normalize_commit_sha(raw_url)
    assert sha == "abc123def456"

    tracker = LocalJsonExperimentTracker(
        experiment_name="r06_test",
        output_dir=str(tmp_path / "tracker"),
    )
    tracker.start_run("r06-run")
    try:
        link_hf_model_to_tracker(
            tracker=tracker,
            repo_id="org/repo",
            commit_sha=raw_url,
            fold=0,
            revision="fold-0",
        )
    finally:
        tracker.end_run()

    assert tracker._params["hf_commit_sha"] == "abc123def456"
    assert (
        tracker._artifact_refs["hf_model_hub"]
        == "https://huggingface.co/org/repo/commit/abc123def456"
    )
    assert "huggingface.co/org/repo/commit/https://" not in tracker._artifact_refs["hf_model_hub"]


# =============================================================================
# B3: Real Behavioral Tests (Fail-Fast Training, Labeling, Splitting, Quality)
# =============================================================================


def _load_generated_main_module(tmp_path: Path, name: str = "gen_main_b3") -> Any:
    """Build and import generated main.py without executing __main__."""
    import importlib.util

    builder = KernelBuilder(output_dir=tmp_path)
    build_res = builder.build(model_or_task="minilm", fold=0)
    script_path = build_res["script_path"]
    spec = importlib.util.spec_from_file_location(name, str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_b3_generated_main_run_training_fail_fast_behavioral(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute generated main.py run_training() on missing dataset, too few rows, empty fold, and unknown label."""
    mod = _load_generated_main_module(tmp_path / "build")

    # 1. Missing dataset -> FileNotFoundError
    missing_parquet = tmp_path / "does_not_exist.parquet"
    monkeypatch.setattr(mod.KaggleDatasetSource, "resolve_path", lambda self, *a, **kw: missing_parquet)
    with pytest.raises(FileNotFoundError, match="not found"):
        mod.run_training(
            argv=[],
            fold_override=0,
            output_dir=tmp_path / "out_missing",
        )

    # 2. Too few rows (< min_rows) -> ValueError
    few_rows_parquet = tmp_path / "few_rows.parquet"
    pd.DataFrame(
        {
            "text": ["event 1", "event 2"],
            "label_tactic": ["execution", "discovery"],
            "fold": [0, 1],
        }
    ).to_parquet(few_rows_parquet, index=False)
    monkeypatch.setattr(mod.KaggleDatasetSource, "resolve_path", lambda self, *a, **kw: few_rows_parquet)
    with pytest.raises(ValueError, match="below required min_rows"):
        mod.run_training(
            argv=[],
            fold_override=0,
            output_dir=tmp_path / "out_few",
            min_rows=10,
        )

    # 3. Empty fold -> ValueError
    empty_fold_parquet = tmp_path / "empty_fold.parquet"
    pd.DataFrame(
        {
            "text": [f"event {i}" for i in range(6)],
            "label_tactic": ["execution"] * 6,
            "fold": [1, 1, 1, 2, 2, 2],  # no fold == 0
        }
    ).to_parquet(empty_fold_parquet, index=False)
    monkeypatch.setattr(mod.KaggleDatasetSource, "resolve_path", lambda self, *a, **kw: empty_fold_parquet)
    with pytest.raises(ValueError, match="Dataset contains empty fold"):
        mod.run_training(
            argv=[],
            fold_override=0,
            output_dir=tmp_path / "out_empty_fold",
            min_rows=2,
        )

    # 4. Unknown label -> ValueError
    unknown_label_parquet = tmp_path / "unknown_label.parquet"
    pd.DataFrame(
        {
            "text": [f"event {i}" for i in range(6)],
            "label_tactic": ["execution", "nonexistent-tactic-xyz", "discovery", "execution", "discovery", "execution"],
            "fold": [0, 0, 1, 1, 2, 2],
        }
    ).to_parquet(unknown_label_parquet, index=False)
    monkeypatch.setattr(mod.KaggleDatasetSource, "resolve_path", lambda self, *a, **kw: unknown_label_parquet)
    with pytest.raises(ValueError, match="Unknown"):
        mod.run_training(
            argv=[],
            fold_override=0,
            output_dir=tmp_path / "out_unknown",
            min_rows=2,
        )


def test_b3_mordor_yaml_and_evtx_path_metadata_and_3tier_priority(tmp_path: Path) -> None:
    """Test parse_mordor_yaml, extract_evtx_path_metadata, and 3-tier weak-label priority."""
    from soc_agent.data.normalizer_duckdb import extract_evtx_path_metadata, parse_mordor_yaml
    from soc_agent.labeling.tactic_mapper import resolve_tactic

    yaml_file = tmp_path / "empire_mimikatz.yaml"
    yaml_file.write_text(
        "title: Empire Mimikatz\n"
        "attack_mappings:\n"
        "  - technique: T1003\n"
        "    tactics:\n"
        "      - credential-access\n",
        encoding="utf-8",
    )
    meta = parse_mordor_yaml(yaml_file)
    assert meta["technique"] == "T1003"
    assert meta["tactic"] == "credential-access"

    evtx_meta = extract_evtx_path_metadata("datasets/execution/T1059_powershell/sample.evtx")
    assert evtx_meta["tactic"] == "execution"
    assert evtx_meta["technique"] == "T1059"

    maps = load_attack_maps("data/attack/enterprise-attack.json")
    t2t = maps["technique_to_tactics"]

    # record_tactic priority over technique_id
    assert (
        resolve_tactic(
            technique_id="T1059",
            record_tactic="lateral-movement",
            technique_to_tactics=t2t,
        )
        == "lateral-movement"
    )
    assert (
        resolve_tactic(
            technique_id="T1059",
            record_tactic=None,
            technique_to_tactics=t2t,
        )
        == "execution"
    )


def test_b3_assign_benign_filter_informative_and_build_label_map() -> None:
    """Test assign_benign_events, filter_informative_events, and build_label_map."""
    from soc_agent.labeling.runner import (
        assign_benign_events,
        build_label_map,
        filter_informative_events,
    )

    df = pd.DataFrame(
        {
            "EventID": [1, 4624, 4688, 9999],
            "channel": ["Security", "Security", "Security", "Security"],
            "source_type": ["mordor", "evtx_benign", "mordor", "evtx_benign"],
            "label_tactic": [None, None, "execution", None],
            "message": ["hello", "", "powershell -enc abc", "normal logon"],
            "process_name": ["", "", "powershell.exe", "svchost.exe"],
            "recording_id": ["r1", "r2", "r3", "r4"],
        }
    )
    benign_df = assign_benign_events(df, tactic_column="label_tactic")
    # Rows with None tactic in benign/non-attacker context are assigned "benign"
    assert benign_df.loc[1, "label_tactic"] == "benign"
    assert benign_df.loc[2, "label_tactic"] == "execution"
    assert benign_df.loc[3, "label_tactic"] == "benign"

    filtered = filter_informative_events(benign_df)
    assert len(filtered) == 2
    assert "execution" in filtered["label_tactic"].values

    # build_label_map: only classes with >= n_splits unique groups
    label_df = pd.DataFrame(
        {
            "label_tactic": ["execution"] * 3 + ["discovery"] * 2 + ["rare"] * 2,
            "recording_id": ["g1", "g2", "g3", "g4", "g5", "g6", "g6"],
        }
    )
    label_map = build_label_map(label_df, target_col="label_tactic", group_col="recording_id", n_splits=2)
    assert "execution" in label_map["label2id"]
    assert "discovery" in label_map["label2id"]
    assert "rare" not in label_map["label2id"]


def test_b3_assign_folds_fallback_and_no_group_leakage() -> None:
    """Test assign_folds fallback host -> recording_id when < 15 hosts, and verify_no_group_leakage."""
    from soc_agent.splitting.leakage import verify_no_group_leakage
    from soc_agent.splitting.splitter import assign_folds

    # 3 hosts (< 15) but 10 recording_ids -> should fall back to recording_id
    rows = []
    for i in range(10):
        rows.append(
            {
                "host": f"h{i % 3}",
                "recording_id": f"rec_{i}",
                "label_tactic": "execution" if i % 2 == 0 else "discovery",
                "text": f"event {i}",
            }
        )
    df = pd.DataFrame(rows)
    folded = assign_folds(df, n_splits=2, group_by="host", target_col="label_tactic")
    assert "fold" in folded.columns
    assert folded["fold"].nunique() == 2
    assert folded.attrs.get("effective_group_by") == "recording_id"
    verify_no_group_leakage(folded, group_by="recording_id", fold_col="fold")


def test_b3_serializer_deterministic_placeholders_and_data_quality(tmp_path: Path) -> None:
    """Test serializer deterministic placeholders (<GUID>, <PID>, <TS>) and data_quality.json."""
    import json
    from datetime import datetime, timezone

    from soc_agent.serialization.event_model import EventV1
    from soc_agent.serialization.serializer import serialize_event
    from soc_agent.splitting.quality import generate_data_quality_report

    ev = EventV1(
        ts=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
        host="win-host-1",
        image="C:\\Windows\\System32\\cmd.exe",
        cmdline="cmd.exe /c whoami {12345678-1234-1234-1234-1234567890AB} pid=4242",
        parent_image="C:\\Windows\\System32\\explorer.exe",
        session_id="sess-1",
        event_id="4688",
        recording_id="rec-1",
    )
    s1 = serialize_event(ev, mask_timestamp=True)
    s2 = serialize_event(ev, mask_timestamp=True)
    assert s1 == s2
    assert "<TS>" in s1
    assert "<GUID>" in s1 and "<PID>" in s1

    df = pd.DataFrame(
        {
            "text": [s1, "event 2", "event 3"],
            "label_tactic": ["execution", "discovery", "benign"],
            "recording_id": ["r1", "r2", "r3"],
            "fold": [0, 1, 2],
        }
    )
    dq_path = tmp_path / "data_quality.json"
    report = generate_data_quality_report(df, target_col="label_tactic", output_path=dq_path)
    assert report["total_events"] == 3
    assert dq_path.is_file()
    on_disk = json.loads(dq_path.read_text(encoding="utf-8"))
    assert on_disk == report
    assert on_disk["total_events"] == 3
    assert on_disk["num_classes"] == 3
