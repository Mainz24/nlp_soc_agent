"""Tests for T26 data audit A1-A8 (R02)."""

from __future__ import annotations

import pandas as pd
import pytest

from soc_agent.analysis.data_audit import LAB_MARKER_RE, run_audit


def _mask_fn(text: str, host: str = "") -> str:
    if not text:
        return text
    if host and host.lower() != "<host>":
        out = text.replace(host, "<HOST>")
        short = host.split(".")[0] if "." in host else ""
        if short and len(short) >= 3:
            out = out.replace(short, "<HOST>")
        return out
    return text


def _make_df() -> pd.DataFrame:
    return pd.DataFrame({
        "fold": [0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1],
        "host": ["h1", "h1", "h2", "h2", "h1", "h1", "h2", "h2", "h3", "h3", "h4", "h5"],
        "text": [
            "cmd run on workstation1",
            "another cmd",
            "host=h1 process",
            "",
            "sheshire.local scan",
            "pedro exec",
            "plain text",
            "other",
            "lab01 process",
            "seed001 thing",
            "dup_cmd",
            "dup_cmd",
        ],
        "label_tactic": [0, 0, 1, 7, 0, 1, 7, 0, 5, 3, 0, 1],
        "label_technique": ["t1", "t1", "t2", "t3", "t1", "t2", "t3", "t4", "t1", "t2", "t5", "t6"],
        "event_code": [1, 1, 3, 5, 1, 3, 5, 7, 1, 3, 1, 3],
        "channel": ["sec", "sec", "sys", "sys", "sec", "sys", "sys", "sec", "sys", "sys", "sec", "sys"],
        "image": ["", "", "img.exe", "", "", "img2.exe", "", "", "", "", "", ""],
        "cmdline": ["cmd1", "", "cmd3", "", "", "", "", "cmd8", "cmd9", "", "dup1", "dup2"],
        "parent_image": ["", "", "", "", "", "", "", "", "", "", "", ""],
        "recording_id": ["r1", "r1", "r2", "r3", "r1", "r2", "r3", "r4", "r1", "r2", "r5", "r6"],
    })


class TestRunAuditKeys:
    def test_keys_a1_to_a8(self):
        df = _make_df()
        res = run_audit(df, _mask_fn)
        for key in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"):
            assert key in res
        assert "markdown_table" in res


class TestA1:
    def test_empty_ratios(self):
        df = _make_df()
        n = len(df)
        a1 = run_audit(df, _mask_fn)["A1"]
        assert a1["n_rows"] == n
        img_empty = sum(1 for x in df["image"] if str(x).strip() == "")
        assert a1["image_empty_ratio"] == pytest.approx(img_empty / n)
        all_three = sum(
            1 for i in range(n)
            if str(df.iloc[i]["image"]).strip() == ""
            and str(df.iloc[i]["cmdline"]).strip() == ""
            and str(df.iloc[i]["parent_image"]).strip() == ""
        )
        assert a1["all_three_empty_ratio"] == pytest.approx(all_three / n)
        assert isinstance(a1["by_class"], dict)
        assert isinstance(a1["by_event_code_top5"], list)

    def test_missing_columns(self):
        df = pd.DataFrame({"label_tactic": [0, 1]})
        a1 = run_audit(df, _mask_fn)["A1"]
        assert a1["image_empty_ratio"] == "n/a"


class TestA2:
    def test_collision_keys(self):
        df = _make_df()
        a2 = run_audit(df, _mask_fn)["A2"]
        assert a2["available"] is True
        assert a2["n_unique_mtext"] > 0
        assert 0.0 <= a2["multi_class_bucket_row_share"] <= 1.0
        assert a2["conditional_entropy_bits"] >= 0.0
        assert "in_sample_oracle" in a2
        assert "cross_fold_lookup" in a2

    def test_missing_text_unavailable(self):
        df = pd.DataFrame({"label_tactic": [0, 1], "fold": [0, 1]})
        a2 = run_audit(df, _mask_fn)["A2"]
        assert a2["available"] is False


class TestA5:
    def test_host_concentration(self):
        df = _make_df()
        a5 = run_audit(df, _mask_fn)["A5"]
        assert a5["available"] is True
        assert 0.0 <= a5["top1_host_share"] <= 1.0
        assert 0.0 <= a5["top3_host_share"] <= 1.0
        assert len(a5["top_hosts"]) <= 5
        assert isinstance(a5["max_prior_ratio_between_hosts"], dict)


class TestA6:
    def test_blind_dsl(self):
        df = _make_df()
        n = len(df)
        a6 = run_audit(df, _mask_fn)["A6"]
        blind = sum(
            1 for i in range(n)
            if str(df.iloc[i]["image"]).strip() == "" and str(df.iloc[i]["cmdline"]).strip() == ""
        )
        assert a6["blind_dsl_ratio"] == pytest.approx(blind / n)
        assert isinstance(a6["by_class"], dict)


class TestA8:
    def test_lab_markers(self):
        df = _make_df()
        a8 = run_audit(df, _mask_fn)["A8"]
        assert a8["available"] is True
        assert 0.0 <= a8["residual_lab_marker_ratio"] <= 1.0
        assert isinstance(a8["top_matched_substrings"], list)

    def test_lab_marker_regex(self):
        assert LAB_MARKER_RE.search("workstation1")
        assert LAB_MARKER_RE.search("theshire")
        assert LAB_MARKER_RE.search("shire.com")
        assert LAB_MARKER_RE.search("foo.local")
        assert LAB_MARKER_RE.search("it001")
        assert LAB_MARKER_RE.search("pedro")
        assert LAB_MARKER_RE.search("lab01")
        assert LAB_MARKER_RE.search("seed001")


def _make_a2_exact_df() -> pd.DataFrame:
    return pd.DataFrame({
        "fold": [0, 0, 1, 1, 0, 1],
        "host": ["hA", "hB", "hA", "hB", "hA", "hB"],
        "text": ["same", "same", "same", "same", "uniq1", "uniq2"],
        "label_tactic": [0, 1, 0, 1, 0, 1],
        "label_technique": ["t1", "t1", "t1", "t1", "t1", "t1"],
        "event_code": [1, 1, 1, 1, 1, 1],
        "channel": ["sec"] * 6,
        "image": [""] * 6,
        "cmdline": ["c"] * 6,
        "parent_image": [""] * 6,
        "recording_id": ["r1", "r2", "r3", "r4", "r5", "r6"],
    })


class TestA2Exact:
    def test_manual_values(self):
        df = _make_a2_exact_df()
        a2 = run_audit(df, _mask_fn)["A2"]
        assert a2["available"] is True

        assert a2["n_unique_mtext"] == 3

        assert a2["multi_class_bucket_row_share"] == pytest.approx(4 / 6)

        assert a2["conditional_entropy_bits"] == pytest.approx(4 / 6)

        assert a2["in_sample_oracle"]["accuracy"] == pytest.approx(4 / 6)
        assert a2["in_sample_oracle"]["macro_f1"] == pytest.approx(0.625)
        assert a2["in_sample_oracle"]["per_class_f1"]["0"] == pytest.approx(0.75)
        assert a2["in_sample_oracle"]["per_class_f1"]["1"] == pytest.approx(0.5)

        assert a2["cross_fold_lookup"]["coverage"] == pytest.approx(4 / 6)
        assert a2["cross_fold_lookup"]["macro_f1"] == pytest.approx(0.25)


def _make_a5_exact_df() -> pd.DataFrame:
    return pd.DataFrame({
        "fold": [0, 0, 0, 1, 1, 1],
        "host": ["hA", "hA", "hB", "hB", "hC", "hC"],
        "text": ["a", "b", "c", "d", "e", "f"],
        "label_tactic": [0, 0, 0, 1, 1, 0],
        "label_technique": ["t1"] * 6,
        "event_code": [1] * 6,
        "channel": ["sec"] * 6,
        "image": [""] * 6,
        "cmdline": ["c"] * 6,
        "parent_image": [""] * 6,
        "recording_id": ["r1", "r2", "r3", "r4", "r5", "r6"],
    })


class TestA5Exact:
    def test_manual_values(self):
        df = _make_a5_exact_df()
        a5 = run_audit(df, _mask_fn)["A5"]
        assert a5["available"] is True

        assert a5["top1_host_share"] == pytest.approx(2 / 6)
        assert a5["top3_host_share"] == pytest.approx(1.0)

        assert a5["max_prior_ratio_between_hosts"]["ratio"] == pytest.approx(2.0)
        assert a5["max_prior_ratio_between_hosts"]["class"] == "0"

        assert a5["top_hosts"] == [
            {"host": "hA", "n_rows": 2},
            {"host": "hB", "n_rows": 2},
            {"host": "hC", "n_rows": 2},
        ]


def _make_a8_exact_df() -> pd.DataFrame:
    return pd.DataFrame({
        "fold": [0, 0, 1, 1, 0, 1],
        "host": ["h1", "h2", "h1", "h2", "h1", "h2"],
        "text": [
            "workstation1 cmd",
            "plain text",
            "pedro exec",
            "nothing here",
            "lab01 scan",
            "other stuff",
        ],
        "label_tactic": [0, 7, 1, 7, 5, 3],
        "label_technique": ["t1", "t2", "t3", "t4", "t5", "t6"],
        "event_code": [1] * 6,
        "channel": ["sec"] * 6,
        "image": [""] * 6,
        "cmdline": ["c"] * 6,
        "parent_image": [""] * 6,
        "recording_id": ["r1", "r2", "r3", "r4", "r5", "r6"],
    })


class TestA8Exact:
    def test_manual_values(self):
        df = _make_a8_exact_df()
        a8 = run_audit(df, _mask_fn)["A8"]
        assert a8["available"] is True

        assert a8["residual_lab_marker_ratio"] == pytest.approx(3 / 6)

        assert a8["by_class"]["0"] == pytest.approx(1.0)
        assert a8["by_class"]["1"] == pytest.approx(1.0)
        assert a8["by_class"]["7"] == pytest.approx(0.0)

        matched = {item["substring"] for item in a8["top_matched_substrings"]}
        assert "workstation1" in matched
        assert "pedro" in matched


class TestMissingColumns:
    def test_missing_fold(self):
        df = pd.DataFrame({"label_tactic": [0, 1]})
        res = run_audit(df, _mask_fn)
        assert res["A7"]["available"] is False

    def test_missing_recording_id(self):
        df = _make_df().drop(columns=["recording_id"])
        a4 = run_audit(df, _mask_fn)["A4"]
        assert a4["available"] is False

    def test_missing_technique(self):
        df = _make_df().drop(columns=["label_technique"])
        a3 = run_audit(df, _mask_fn)["A3"]
        assert a3["available"] is False
