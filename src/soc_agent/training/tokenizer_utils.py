"""Tokenizer and model initialization with domain-specific special tokens.

Implements R16.3: add cyber tokens and resize token embeddings.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertForSequenceClassification,
    BertTokenizer,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

DEFAULT_CYBER_SPECIAL_TOKENS = ["[CVE]", "[ATT&CK]", "[IOC]", "[SIGMA]", "[HOST]", "[CMD]"]


def apply_label_map_to_model_config(
    model: Any,
    label2id: Optional[Mapping[str, int]] = None,
    id2label: Optional[Mapping[int, str] | Mapping[str, str]] = None,
) -> None:
    """Sync fixed ``label2id`` and ``id2label`` dictionaries onto ``model.config``."""
    if label2id is None and id2label is None:
        return

    if label2id is not None:
        norm_l2i: dict[str, int] = {str(k).strip(): int(v) for k, v in label2id.items()}
        norm_i2l: dict[int, str] = (
            {int(k): str(v).strip() for k, v in id2label.items()}
            if id2label is not None
            else {int(v): str(k) for k, v in norm_l2i.items()}
        )
    else:
        assert id2label is not None
        norm_i2l = {int(k): str(v).strip() for k, v in id2label.items()}
        norm_l2i = {str(v): int(k) for k, v in norm_i2l.items()}

    cfg = getattr(model, "config", None)
    if cfg is not None:
        cfg.label2id = norm_l2i
        cfg.id2label = norm_i2l
        cfg.num_labels = len(norm_l2i)


def setup_tokenizer_and_model(
    model_name_or_path: str,
    num_labels: int,
    special_tokens: Optional[list[str]] = None,
    cache_dir: Optional[str] = None,
    label2id: Optional[Mapping[str, int]] = None,
    id2label: Optional[Mapping[int, str] | Mapping[str, str]] = None,
) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """Load a tokenizer and sequence-classification model.

    If ``special_tokens`` is provided, the tokens are registered as additional
    special tokens and the model's token embedding matrix is resized.
    If ``label2id`` / ``id2label`` are provided, they are stored in ``model.config``
    so ``save_pretrained`` persists them in ``config.json``.

    Args:
        model_name_or_path: HuggingFace model id or local path.
        num_labels: Number of classification labels.
        special_tokens: Optional list of additional special tokens to add.
        cache_dir: Optional cache directory for downloaded artifacts.
        label2id: Optional fixed ``label -> int`` mapping from ``label_map.json``.
        id2label: Optional fixed ``int -> label`` mapping from ``label_map.json``.

    Returns:
        A tuple of ``(tokenizer, model)``.
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            cache_dir=cache_dir,
        )
    except ValueError:
        tokenizer = BertTokenizer.from_pretrained(
            model_name_or_path,
            cache_dir=cache_dir,
        )

    added = False
    if special_tokens:
        tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
        added = True

    model_kwargs: dict[str, Any] = {
        "num_labels": num_labels,
        "cache_dir": cache_dir,
    }
    if label2id is not None or id2label is not None:
        if label2id is not None:
            norm_l2i = {str(k).strip(): int(v) for k, v in label2id.items()}
            norm_i2l = (
                {int(k): str(v).strip() for k, v in id2label.items()}
                if id2label is not None
                else {int(v): str(k) for k, v in norm_l2i.items()}
            )
        else:
            assert id2label is not None
            norm_i2l = {int(k): str(v).strip() for k, v in id2label.items()}
            norm_l2i = {str(v): int(k) for k, v in norm_i2l.items()}
        model_kwargs["label2id"] = norm_l2i
        model_kwargs["id2label"] = norm_i2l

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path,
            **model_kwargs,
        )
    except ValueError:
        model = BertForSequenceClassification.from_pretrained(
            model_name_or_path,
            **model_kwargs,
        )

    if label2id is not None or id2label is not None:
        apply_label_map_to_model_config(model, label2id=label2id, id2label=id2label)

    if added:
        model.resize_token_embeddings(len(tokenizer))

    return tokenizer, model
