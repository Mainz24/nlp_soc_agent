"""Shared test fixtures for R16 transformer training."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pytest


def build_tiny_bert_model_path(
    base_dir: Path,
    num_labels: int = 3,
    special_tokens: Optional[list[str]] = None,
) -> Path:
    """Create a tiny BERT model + tokenizer saved locally for zero-network tests."""
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    special_tokens = special_tokens or []
    vocab = (
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        + list(special_tokens)
        + [
            "the",
            "a",
            "is",
            "was",
            "attack",
            "cve",
            "host",
            "cmd",
            "sigma",
            "ioc",
            "initial",
            "access",
            "execution",
            "persistence",
            "defense",
            "evasion",
            "discovery",
            "lateral",
            "movement",
            "collection",
            "exfiltration",
            "impact",
            "command",
            "control",
        ]
    )
    model_path = base_dir / "tiny_bert"
    model_path.mkdir(parents=True, exist_ok=True)

    vocab_file = model_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = BertTokenizerFast(str(vocab_file))

    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=num_labels,
    )
    model = BertForSequenceClassification(config)

    model.save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)
    return model_path


@pytest.fixture
def tiny_bert_path(tmp_path: Path) -> Path:
    """Default tiny BERT fixture with 3 labels."""
    return build_tiny_bert_model_path(tmp_path, num_labels=3)
