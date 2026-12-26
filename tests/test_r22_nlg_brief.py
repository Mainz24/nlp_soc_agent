"""Unit & contract tests for R22 incident-brief NLG (zero network, no LLM calls)."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from soc_agent.nlg import (
    ID2LABEL,
    LABEL2ID,
    NUM_CLASSES,
    PER_CLASS_CAPS,
    SUMMARY_MAX_CHARS,
    TOTAL_SAMPLES,
    IncidentBrief,
    KaggleProxyClient,
    build_messages,
    build_user_prompt,
    generate_briefs,
    generate_incident_brief,
    is_flash_model,
    normalize_text,
    parse_brief_json,
    pick_flash_model,
    render_briefs_markdown,
    resolve_proxy_credentials,
    select_stratified_samples,
    strip_code_fences,
    validate_brief,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIR = REPO_ROOT / "outputs" / "kaggle" / "r22-nlg-incident-brief"
KERNEL_MAIN = KERNEL_DIR / "main.py"
KERNEL_META = KERNEL_DIR / "kernel-metadata.json"
DATASET_DIR = KERNEL_DIR / "dataset"
DATASET_META = DATASET_DIR / "dataset-metadata.json"
DATASET_PARQUET = DATASET_DIR / "oof_predictions.parquet"
DATASET_README = DATASET_DIR / "README.md"
REPORT_FILE = REPO_ROOT / "R22_IMPL_REPORT.md"

SAMPLE_TEXT = (
    "2025-01-10T12:00:00Z host=srv-01 user=alice "
    "cmd=powershell.exe -EncodedCommand SQBFAFgA src=10.0.0.5 dst=10.0.0.9"
)


def _valid_brief(tactic: str = "execution") -> dict[str, Any]:
    return {
        "summary": "Suspicious encoded PowerShell execution observed on srv-01.",
        "tactic": tactic,
        "evidence": ["powershell.exe -EncodedCommand SQBFAFgA", "host=srv-01 user=alice"],
        "recommended_actions": [
            "Isolate host srv-01 from the corporate network.",
            "Decode and inspect the PowerShell payload.",
        ],
    }


def _make_synthetic_frames(rows_per_class: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    oof_rows: list[dict[str, Any]] = []
    tactics_rows: list[dict[str, Any]] = []
    idx = 0
    for label in range(NUM_CLASSES):
        for j in range(rows_per_class):
            proba = [0.02] * NUM_CLASSES
            proba[label] = 0.86
            oof_rows.append(
                {
                    "k": 1,
                    "fold": 0,
                    "idx": idx,
                    "y_true": (label + 1) % NUM_CLASSES,
                    "y_pred": label,
                    "proba": proba,
                }
            )
            tactics_rows.append(
                {
                    "text": f"event-{label}-{j} host=h{label} cmd=suspicious_cmd_{idx}",
                    "label_id": (label + 1) % NUM_CLASSES,
                    "host": f"h{label}",
                    "ts": f"2025-01-01T00:{label:02d}:{j:02d}Z",
                    "fold": 0,
                }
            )
            idx += 1

    # Add decoy rows with wrong k and wrong fold that must be excluded.
    oof_rows.append(
        {
            "k": 5,
            "fold": 0,
            "idx": idx,
            "y_true": 0,
            "y_pred": 0,
            "proba": [0.99] + [0.0] * (NUM_CLASSES - 1),
        }
    )
    oof_rows.append(
        {
            "k": 1,
            "fold": 1,
            "idx": idx + 1,
            "y_true": 0,
            "y_pred": 0,
            "proba": [0.99] + [0.0] * (NUM_CLASSES - 1),
        }
    )
    tactics_rows.append({"text": "wrong k row", "label_id": 0, "host": "bad", "ts": "t", "fold": 0})
    tactics_rows.append(
        {"text": "wrong fold row", "label_id": 0, "host": "bad", "ts": "t", "fold": 1}
    )
    return pd.DataFrame(oof_rows), pd.DataFrame(tactics_rows)


class _FakeClient:
    def __init__(self, responses: list[str], model_id: str = "gemini-2.0-flash") -> None:
        self._responses = list(responses)
        self.model_id = model_id
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> tuple[str, dict[str, int]]:
        self.calls.append([dict(m) for m in messages])
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return self._responses[idx], {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}


# --------------------------------------------------------------------------- #
# R03: Parser & Validator
# --------------------------------------------------------------------------- #


def test_validate_brief_valid() -> None:
    ok, errors = validate_brief(_valid_brief(), text=SAMPLE_TEXT, predicted_tactic="execution")
    assert ok is True
    assert errors == []


def test_validate_brief_normalizes_case_and_whitespace() -> None:
    brief = _valid_brief()
    brief["evidence"] = ["  POWERSHELL.EXE   -encodedcommand   sqbfafga  "]
    ok, errors = validate_brief(brief, text=SAMPLE_TEXT, predicted_tactic="execution")
    assert ok is True
    assert errors == []


def test_parse_brief_json_strips_code_fences() -> None:
    raw = "```json\n" + json.dumps(_valid_brief()) + "\n```"
    parsed = parse_brief_json(raw)
    assert parsed["tactic"] == "execution"
    assert strip_code_fences("```\n{}\n```") == "{}"


@pytest.mark.parametrize("raw", ["not json", "[]", "42", '"hello"'])
def test_parse_brief_json_bad_input(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_brief_json(raw)


def test_validate_brief_tactic_mismatch() -> None:
    brief = _valid_brief(tactic="discovery")
    ok, errors = validate_brief(brief, text=SAMPLE_TEXT, predicted_tactic="execution")
    assert ok is False
    assert any("tactic mismatch" in e for e in errors)


def test_validate_brief_evidence_not_substring() -> None:
    brief = _valid_brief()
    brief["evidence"] = ["completely fabricated quote not in log"]
    ok, errors = validate_brief(brief, text=SAMPLE_TEXT, predicted_tactic="execution")
    assert ok is False
    assert any("substring" in e for e in errors)


def test_validate_brief_evidence_too_short() -> None:
    brief = _valid_brief()
    brief["evidence"] = ["srv-01"]  # 6 chars < 8
    ok, errors = validate_brief(brief, text=SAMPLE_TEXT, predicted_tactic="execution")
    assert ok is False
    assert any("too short" in e for e in errors)


def test_validate_brief_too_few_and_too_many_items() -> None:
    brief_no_ev = _valid_brief()
    brief_no_ev["evidence"] = []
    ok, errors = validate_brief(brief_no_ev, text=SAMPLE_TEXT, predicted_tactic="execution")
    assert ok is False
    assert any("evidence count" in e for e in errors)

    brief_many_ev = _valid_brief()
    brief_many_ev["evidence"] = ["host=srv-01 user=alice"] * 6
    ok, errors = validate_brief(brief_many_ev, text=SAMPLE_TEXT, predicted_tactic="execution")
    assert ok is False
    assert any("evidence count" in e for e in errors)

    brief_no_act = _valid_brief()
    brief_no_act["recommended_actions"] = []
    ok, errors = validate_brief(brief_no_act, text=SAMPLE_TEXT, predicted_tactic="execution")
    assert ok is False
    assert any("recommended_actions count" in e for e in errors)

    brief_many_act = _valid_brief()
    brief_many_act["recommended_actions"] = ["step"] * 6
    ok, errors = validate_brief(brief_many_act, text=SAMPLE_TEXT, predicted_tactic="execution")
    assert ok is False
    assert any("recommended_actions count" in e for e in errors)


def test_validate_brief_summary_empty_and_too_long() -> None:
    brief_empty = _valid_brief()
    brief_empty["summary"] = "   "
    ok, errors = validate_brief(brief_empty, text=SAMPLE_TEXT, predicted_tactic="execution")
    assert ok is False
    assert any("empty" in e for e in errors)

    brief_long = _valid_brief()
    brief_long["summary"] = "x" * (SUMMARY_MAX_CHARS + 1)
    ok, errors = validate_brief(brief_long, text=SAMPLE_TEXT, predicted_tactic="execution")
    assert ok is False
    assert any("too long" in e for e in errors)


def test_validate_brief_schema_missing_field() -> None:
    bad = {"summary": "hi", "tactic": "execution"}
    ok, errors = validate_brief(bad, text=SAMPLE_TEXT, predicted_tactic="execution")
    assert ok is False
    assert any("schema error" in e for e in errors)


# --------------------------------------------------------------------------- #
# R01: Stratified sample selection determinism
# --------------------------------------------------------------------------- #


def test_select_stratified_samples_deterministic_and_caps() -> None:
    oof_df, tactics_df = _make_synthetic_frames(rows_per_class=8)
    s1 = select_stratified_samples(oof_df, tactics_df, seed=42)
    s2 = select_stratified_samples(oof_df, tactics_df, seed=42)

    assert s1 == s2
    assert len(s1) == TOTAL_SAMPLES == 30

    counts: dict[int, int] = {}
    for rec in s1:
        label = rec["predicted_label"]
        counts[label] = counts.get(label, 0) + 1
        assert rec["predicted_tactic"] == ID2LABEL[label]
        assert rec["prob"] == pytest.approx(0.86)
        assert "wrong" not in rec["text"]
        assert "host" in rec and "ts" in rec
        assert "y_true" not in rec

    expected = {label: PER_CLASS_CAPS[label] for label in range(NUM_CLASSES)}
    assert counts == expected


# --------------------------------------------------------------------------- #
# R02: Prompt builder
# --------------------------------------------------------------------------- #


def test_prompt_builder_includes_text_and_tactic_excludes_y_true() -> None:
    prompt = build_user_prompt(SAMPLE_TEXT, "execution", 0.9123)
    assert SAMPLE_TEXT in prompt
    assert "execution" in prompt
    assert "0.9123" in prompt
    assert "y_true" not in prompt
    assert "ground truth" not in prompt.lower()

    messages = build_messages(SAMPLE_TEXT, "execution", 0.9123)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "JSON" in messages[0]["content"]


# --------------------------------------------------------------------------- #
# R04: Model-pick helper & credential fail-fast
# --------------------------------------------------------------------------- #


def test_pick_flash_model() -> None:
    models = [
        "google/gemini-2.5-pro",
        "google/gemini-2.5-flash",
        "anthropic/claude-opus-4",
        "openai/gpt-4o-mini",
    ]
    assert is_flash_model("google/gemini-2.5-flash") is True
    assert is_flash_model("google/gemini-2.5-pro") is False
    assert pick_flash_model(models) == "google/gemini-2.5-flash"

    # Prefer non-preview flash over preview flash.
    assert (
        pick_flash_model(["google/gemini-2.5-flash-preview", "google/gemini-2.0-flash"])
        == "google/gemini-2.0-flash"
    )

    # Fallback heuristic when no flash model exists.
    assert (
        pick_flash_model(["anthropic/claude-opus-4", "openai/gpt-4o-mini"]) == "openai/gpt-4o-mini"
    )

    with pytest.raises(ValueError):
        pick_flash_model(["openai/gpt-4o-mini"], require_flash=True)

    with pytest.raises(ValueError):
        pick_flash_model([])


def test_pick_flash_model_prefers_flash_lite() -> None:
    staging_ids = [
        "google/gemini-3.5-flash-lite",
        "google/gemini-3.1-flash-lite",
        "google/gemini-3.6-flash",
        "google/gemini-3-flash-preview",
        "openai/gpt-5.4-nano-2026-03-17",
        "openai/gpt-oss-120b",
        "anthropic/claude-sonnet-5@default",
    ]
    assert pick_flash_model(staging_ids) == "google/gemini-3.5-flash-lite"

    assert (
        pick_flash_model(["google/gemini-3.1-flash-lite", "google/gemini-3.6-flash"])
        == "google/gemini-3.1-flash-lite"
    )

    assert (
        pick_flash_model(["openai/gpt-5.4-nano-2026-03-17", "google/gemini-3.6-flash"])
        == "google/gemini-3.6-flash"
    )


def test_proxy_client_list_models_url_and_chat_url(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_urls: list[str] = []

    def fake_http(method, url, *, headers, payload=None, timeout=60.0):
        captured_urls.append(url)
        if "openapi/chat/completions" in url:
            return 200, json.dumps({
                "choices": [{"message": {"content": '{"summary":"s","tactic":"execution","evidence":["host=srv-01 user=alice"],"recommended_actions":["step1"]}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            })
        return 200, json.dumps({
            "object": "models",
            "data": [{"id": "google/gemini-3.5-flash-lite"}, {"id": "openai/gpt-oss-120b"}],
        })

    import soc_agent.nlg.client as client_mod
    monkeypatch.setattr(client_mod, "_http_request", fake_http)

    c = client_mod.KaggleProxyClient(
        base_url="https://mp-staging.kaggle.net/models",
        api_key="test",
        env={},
        run=None,
    )
    models = c.list_models()
    assert models == ["google/gemini-3.5-flash-lite", "openai/gpt-oss-120b"]
    assert captured_urls[0] == "https://mp-staging.kaggle.net/models"
    assert "/models/models" not in captured_urls[0]

    content, usage = c.complete([{"role": "user", "content": "test"}])
    chat_url = captured_urls[-1]
    assert chat_url.endswith("/openapi/chat/completions")


def test_proxy_client_request_body_json_schema_and_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_payloads: list[dict] = []

    def fake_http(method, url, *, headers, payload=None, timeout=60.0):
        if payload is not None:
            captured_payloads.append(dict(payload))
        if "openapi/chat/completions" in url:
            return 200, json.dumps({
                "choices": [{"message": {"content": '{"summary":"s","tactic":"execution","evidence":["host=srv-01 user=alice"],"recommended_actions":["step1"]}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            })
        return 200, json.dumps({"object": "models", "data": [{"id": "google/gemini-3.5-flash-lite"}]})

    import soc_agent.nlg.client as client_mod
    monkeypatch.setattr(client_mod, "_http_request", fake_http)

    c = client_mod.KaggleProxyClient(
        base_url="https://mp-staging.kaggle.net/models",
        api_key="test",
        env={},
        run=None,
    )
    c.complete([{"role": "user", "content": "test"}])

    body = captured_payloads[0]
    assert body["max_completion_tokens"] == 800
    rf = body["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "IncidentBrief"
    assert rf["json_schema"]["strict"] is True
    schema_props = rf["json_schema"]["schema"]["properties"]
    for field in ("summary", "tactic", "evidence", "recommended_actions"):
        assert field in schema_props


def test_incident_brief_json_schema_has_four_fields() -> None:
    schema = IncidentBrief.model_json_schema()
    assert "properties" in schema
    for field in ("summary", "tactic", "evidence", "recommended_actions"):
        assert field in schema["properties"]


def test_client_auth_env_and_fail_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_proxy_credentials(
        env={"MODEL_PROXY_URL": "https://example.invalid", "MODEL_PROXY_API_KEY": "k"},
        run=None,
    ) == ("https://example.invalid", "k")

    # Ensure fail-fast RuntimeError when no env, subprocess returns nothing, and SDK unavailable.
    import builtins

    real_import = builtins.__import__

    def _no_kbench(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "kaggle_benchmarks":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_kbench)
    with pytest.raises(RuntimeError, match="MODEL_PROXY_URL"):
        KaggleProxyClient(env={}, run=lambda _cmd: None)


# --------------------------------------------------------------------------- #
# R03 + R07: Retry orchestration, output JSON schema, markdown render
# --------------------------------------------------------------------------- #


def test_generate_incident_brief_retry_and_failure() -> None:
    bad = json.dumps(_valid_brief(tactic="discovery"))
    good = json.dumps(_valid_brief(tactic="execution"))

    # Invalid then valid -> 2 attempts, valid=True, error feedback appended.
    client_retry = _FakeClient([bad, good])
    res = generate_incident_brief(
        client_retry, text=SAMPLE_TEXT, predicted_tactic="execution", prob=0.9
    )
    assert res["valid"] is True
    assert res["attempts"] == 2
    assert res["brief"]["tactic"] == "execution"
    assert res["error"] is None
    assert res["tokens"] == {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
    assert "tactic mismatch" in client_retry.calls[1][-1]["content"]

    # Always invalid -> marked invalid with reason after 2 attempts.
    client_fail = _FakeClient([bad, bad])
    res_fail = generate_incident_brief(
        client_fail, text=SAMPLE_TEXT, predicted_tactic="execution", prob=0.9
    )
    assert res_fail["valid"] is False
    assert res_fail["attempts"] == 2
    assert res_fail["brief"] is None
    assert res_fail["error"] and "tactic mismatch" in res_fail["error"]


def test_output_json_schema_and_markdown_table() -> None:
    oof_df, tactics_df = _make_synthetic_frames(rows_per_class=4)
    samples = select_stratified_samples(oof_df, tactics_df, seed=42)[:2]
    fake_responses = [
        json.dumps(
            {
                "summary": "Summary line",
                "tactic": samples[0]["predicted_tactic"],
                "evidence": [f"cmd=suspicious_cmd_{samples[0]['idx']}"],
                "recommended_actions": ["Review host logs."],
            }
        ),
        json.dumps(
            {
                "summary": "Summary line 2",
                "tactic": samples[1]["predicted_tactic"],
                "evidence": [f"cmd=suspicious_cmd_{samples[1]['idx']}"],
                "recommended_actions": ["Contain host."],
            }
        ),
    ]

    class _SeqClient:
        model_id = "google/gemini-2.0-flash"

        def __init__(self) -> None:
            self._i = 0

        def complete(self, _messages: list[dict[str, str]]) -> tuple[str, dict[str, int]]:
            out = fake_responses[self._i]
            self._i += 1
            return out, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    records = generate_briefs(samples, _SeqClient())
    required_keys = {
        "idx",
        "predicted_tactic",
        "predicted_label",
        "prob",
        "text",
        "brief",
        "valid",
        "attempts",
        "model_id",
        "tokens",
    }
    for rec in records:
        assert required_keys.issubset(rec.keys())
        assert rec["valid"] is True
        IncidentBrief.model_validate(rec["brief"])

    # JSON round-trip check
    dumped = json.loads(json.dumps(records))
    assert len(dumped) == 2

    md = render_briefs_markdown(records)
    assert "| idx | tactic | prob | summary | #evidence | #actions | valid | attempts |" in md
    assert "google/gemini-2.0-flash" in md
