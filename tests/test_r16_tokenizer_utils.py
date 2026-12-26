"""Tests for R16.3: special token injection and embedding resize."""

from __future__ import annotations

from soc_agent.training import DEFAULT_CYBER_SPECIAL_TOKENS, setup_tokenizer_and_model
from tests.conftest import build_tiny_bert_model_path


def test_default_cyber_special_tokens():
    assert DEFAULT_CYBER_SPECIAL_TOKENS == [
        "[CVE]",
        "[ATT&CK]",
        "[IOC]",
        "[SIGMA]",
        "[HOST]",
        "[CMD]",
    ]


def test_setup_adds_special_tokens_and_resizes_embeddings(tmp_path):
    model_path = build_tiny_bert_model_path(tmp_path, num_labels=3)
    base_size = len(
        setup_tokenizer_and_model(str(model_path), num_labels=3)[0]
    )

    tokenizer, model = setup_tokenizer_and_model(
        str(model_path),
        num_labels=3,
        special_tokens=DEFAULT_CYBER_SPECIAL_TOKENS,
    )

    assert len(tokenizer) == base_size + len(DEFAULT_CYBER_SPECIAL_TOKENS)
    added_vocab = tokenizer.get_added_vocab()
    for token in DEFAULT_CYBER_SPECIAL_TOKENS:
        assert token in added_vocab
        assert tokenizer.convert_tokens_to_ids(token) != tokenizer.unk_token_id

    assert model.get_input_embeddings().num_embeddings == len(tokenizer)


def test_setup_without_special_tokens_does_not_resize(tmp_path):
    model_path = build_tiny_bert_model_path(tmp_path, num_labels=3)
    tokenizer, model = setup_tokenizer_and_model(str(model_path), num_labels=3)

    base_size = len(tokenizer)
    assert model.get_input_embeddings().num_embeddings == base_size


def test_added_tokens_are_reconstructible(tmp_path):
    model_path = build_tiny_bert_model_path(tmp_path, num_labels=3)
    tokenizer, _ = setup_tokenizer_and_model(
        str(model_path),
        num_labels=3,
        special_tokens=["[CVE]"],
    )

    encoded = tokenizer("[CVE] vulnerability detected", add_special_tokens=False)["input_ids"]
    assert len(encoded) > 0
    assert tokenizer.convert_ids_to_tokens(encoded[0]) == "[CVE]"
