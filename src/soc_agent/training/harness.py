"""Training harness/orchestrator for HuggingFace Transformer fine-tuning.

Implements R16.5 & R04.2: HFTrainerWrapper for dataset preparation with fixed
``label2id``/``id2label`` from ``label_map.json`` (no dynamic ``.cat.codes``)
and WeightedTrainer creation with ``id2label`` persisted in ``model.config``.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase, Trainer, TrainingArguments

from soc_agent.serialization.serializer import mask_host_tokens
from soc_agent.training.callback import VertexMetricsCallback
from soc_agent.training.metrics_utils import compute_metrics_for_hf
from soc_agent.training.tokenizer_utils import apply_label_map_to_model_config
from soc_agent.training.trainer import WeightedTrainer
from soc_agent.utils.tracker import BaseExperimentTracker

KILL_CHAIN_PRIORITY: tuple[str, ...] = (
    "reconnaissance",
    "resource-development",
    "initial-access",
    "execution",
    "persistence",
    "privilege-escalation",
    "defense-evasion",
    "credential-access",
    "discovery",
    "lateral-movement",
    "collection",
    "command-and-control",
    "exfiltration",
    "impact",
)

DEFAULT_TACTIC_LABEL2ID: dict[str, int] = {
    tactic: idx for idx, tactic in enumerate(KILL_CHAIN_PRIORITY)
}
DEFAULT_TACTIC_ID2LABEL: dict[int, str] = {
    idx: tactic for tactic, idx in DEFAULT_TACTIC_LABEL2ID.items()
}


def _is_valid_tactic_label_map_dict(raw: Any) -> bool:
    """Return True if ``raw`` represents a tactic ``label_map.json`` payload."""
    if not isinstance(raw, dict) or not raw:
        return False
    if "label2id" in raw and isinstance(raw["label2id"], dict) and raw["label2id"]:
        return all(
            isinstance(v, int) and not isinstance(v, bool)
            for v in raw["label2id"].values()
        )
    return all(isinstance(v, int) and not isinstance(v, bool) for v in raw.values())


def load_tactic_label_map(
    label_map_path: str | Path,
) -> tuple[dict[str, int], dict[int, str]]:
    """Load and validate ``(label2id, id2label)`` from ``label_map.json`` (R04.2)."""
    path = Path(label_map_path)
    if not path.is_file():
        raise FileNotFoundError(f"label_map.json not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not _is_valid_tactic_label_map_dict(raw):
        raise ValueError(
            f"Invalid label_map.json format in {path}; expected 'label2id'/'id2label' mapping."
        )

    if "label2id" in raw and isinstance(raw["label2id"], dict):
        label2id = {str(k).strip(): int(v) for k, v in raw["label2id"].items()}
        if "id2label" in raw and isinstance(raw["id2label"], dict):
            id2label = {int(k): str(v).strip() for k, v in raw["id2label"].items()}
        else:
            id2label = {int(v): str(k) for k, v in label2id.items()}
    else:
        label2id = {str(k).strip(): int(v) for k, v in raw.items()}
        id2label = {int(v): str(k) for k, v in label2id.items()}

    if not label2id or len(id2label) != len(label2id):
        raise ValueError(
            f"Inconsistent label2id ({len(label2id)}) / id2label ({len(id2label)}) in {path}."
        )
    for lbl, idx in label2id.items():
        if id2label.get(idx) != lbl:
            raise ValueError(
                f"Mismatched label2id[{lbl!r}]={idx} vs id2label[{idx}]={id2label.get(idx)!r} in {path}."
            )

    return label2id, id2label


def discover_label_map_path(
    dataset_path: str | Path,
    extra_roots: Optional[Sequence[str | Path]] = None,
) -> Optional[Path]:
    """Locate a valid tactic ``label_map.json`` adjacent to ``dataset_path``."""
    ds_path = Path(dataset_path)
    base_dir = ds_path if ds_path.is_dir() else ds_path.parent

    candidates: list[Path] = [
        base_dir / "label_map.json",
        base_dir / "metadata" / "label_map.json",
        base_dir.parent / "label_map.json",
        base_dir.parent / "metadata" / "label_map.json",
    ]
    if extra_roots:
        for root in extra_roots:
            rp = Path(root)
            if rp.is_file() and rp.name == "label_map.json":
                candidates.append(rp)
            elif rp.is_dir():
                candidates.append(rp / "label_map.json")
                candidates.append(rp / "metadata" / "label_map.json")
                for found in sorted(rp.rglob("label_map.json")):
                    candidates.append(found)

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen or not cand.is_file():
            continue
        seen.add(cand)
        try:
            raw = json.loads(cand.read_text(encoding="utf-8"))
            if _is_valid_tactic_label_map_dict(raw):
                return cand
        except Exception:
            continue
    return None


def build_integer_fallback_label_map(
    num_labels: int,
) -> tuple[dict[str, int], dict[int, str]]:
    """Construct a deterministic ``(label2id, id2label)`` for pre-encoded integer datasets."""
    if num_labels == len(KILL_CHAIN_PRIORITY):
        return dict(DEFAULT_TACTIC_LABEL2ID), dict(DEFAULT_TACTIC_ID2LABEL)
    label2id = {f"LABEL_{idx}": idx for idx in range(num_labels)}
    id2label = {idx: f"LABEL_{idx}" for idx in range(num_labels)}
    return label2id, id2label


def encode_labels_with_map(
    series: pd.Series[Any],
    label2id: Optional[Mapping[str, int]] = None,
) -> list[int]:
    """Encode a label Series deterministically using ``label2id`` (never ``.cat.codes``)."""
    if series.isna().any():
        raise ValueError("Label series contains null/NaN values.")

    if label2id is not None:
        norm_l2i = {str(k).strip(): int(v) for k, v in label2id.items()}
        valid_ids = set(norm_l2i.values())

        if pd.api.types.is_integer_dtype(series):
            int_vals = [int(v) for v in series.tolist()]
            invalid_ids = sorted(set(int_vals) - valid_ids)
            if invalid_ids:
                raise ValueError(
                    f"Dataset contains integer label ID(s) {invalid_ids} outside label2id {sorted(valid_ids)}."
                )
            return int_vals

        encoded: list[int] = []
        unknown: set[str] = set()
        for val in series.tolist():
            if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                iv = int(val)
                if iv in valid_ids:
                    encoded.append(iv)
                else:
                    unknown.add(str(val))
            else:
                s_val = str(val).strip()
                if s_val in norm_l2i:
                    encoded.append(norm_l2i[s_val])
                else:
                    unknown.add(s_val)
        if unknown:
            raise ValueError(
                f"Unknown label(s) {sorted(unknown)} not present in label2id ({sorted(norm_l2i.keys())})."
            )
        return encoded

    if pd.api.types.is_integer_dtype(series):
        return [int(v) for v in series.tolist()]

    raw_items = series.tolist()
    if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in raw_items):
        return [int(v) for v in raw_items]

    raise ValueError(
        "String/categorical tactic labels require an explicit fixed 'label2id' or "
        "'label_map_path' (from label_map.json); dynamic category encoding is disabled."
    )


def compute_fold_class_weights(
    label_ids: Sequence[int] | pd.Series[Any],
    num_labels: int,
) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights over a fold's train split."""
    if num_labels <= 0:
        raise ValueError(f"num_labels must be positive, got {num_labels}")
    arr = np.asarray(list(label_ids), dtype=np.int64)
    if arr.size == 0:
        raise ValueError("Cannot compute class weights from an empty train split.")
    if np.any(arr < 0) or np.any(arr >= num_labels):
        raise ValueError(
            f"Label IDs out of bounds [0, {num_labels - 1}] while computing class weights."
        )

    counts = np.bincount(arr, minlength=num_labels).astype(np.float64)
    total = float(arr.size)
    raw_weights = total / (float(num_labels) * np.maximum(counts, 1.0))
    mean_weight = float(np.mean(raw_weights))
    norm_weights = raw_weights / mean_weight if mean_weight > 0.0 else raw_weights
    return torch.tensor(norm_weights, dtype=torch.float32)


class HFTrainerWrapper:
    """Facade that prepares a pandas DataFrame for HF Trainer and builds a
    WeightedTrainer instance wired to an optional experiment tracker.
    """

    @staticmethod
    def prepare_dataset(
        df: pd.DataFrame,
        tokenizer: PreTrainedTokenizerBase,
        text_col: str = "text",
        label_col: str = "label_tactic",
        max_length: int = 256,
        label2id: Optional[Mapping[str, int]] = None,
        label_map_path: Optional[str | Path] = None,
        mask_host: bool = True,
    ) -> Dataset:
        """Tokenize a DataFrame and return a HuggingFace Dataset using fixed ``label2id``.

        Args:
            df: Input dataframe with text and label columns.
            tokenizer: HF tokenizer.
            text_col: Name of the text column.
            label_col: Name of the label column.
            max_length: Maximum sequence length (with truncation).
            label2id: Optional fixed ``label -> int`` mapping from ``label_map.json``.
            label_map_path: Optional path to ``label_map.json`` when ``label2id`` is not passed.
            mask_host: When True (default), mask literal host/domain tokens in ``text`` before
                tokenization without modifying the DataFrame's ``host`` column (R05).

        Returns:
            HuggingFace ``Dataset`` with ``input_ids``, ``attention_mask``,
            and ``labels``.
        """
        resolved_l2i = label2id
        if resolved_l2i is None and label_map_path is not None:
            resolved_l2i, _ = load_tactic_label_map(label_map_path)

        raw_texts = df[text_col].astype(str).tolist()
        if mask_host:
            if "host" in df.columns:
                hosts = df["host"].tolist()
                texts = [
                    mask_host_tokens(
                        t,
                        host=None if (h is None or (isinstance(h, float) and np.isnan(h))) else str(h),
                    )
                    for t, h in zip(raw_texts, hosts, strict=True)
                ]
            else:
                texts = [mask_host_tokens(t) for t in raw_texts]
        else:
            texts = raw_texts
        labels = encode_labels_with_map(df[label_col], label2id=resolved_l2i)

        encodings = tokenizer(
            texts,
            truncation=True,
            padding=False,
            max_length=max_length,
        )
        encodings["labels"] = labels
        return Dataset.from_dict(encodings)

    @staticmethod
    def create_trainer(
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        training_args: Optional[TrainingArguments] = None,
        tracker: Optional[BaseExperimentTracker] = None,
        class_weights: Optional[torch.Tensor] = None,
        callbacks: Optional[list[Any]] = None,
        label2id: Optional[Mapping[str, int]] = None,
        id2label: Optional[Mapping[int, str] | Mapping[str, str]] = None,
    ) -> WeightedTrainer:
        """Build a WeightedTrainer with metrics callback, class weights, and ``id2label`` config.

        Args:
            model: HF sequence classification model.
            tokenizer: HF tokenizer.
            train_dataset: Training dataset.
            eval_dataset: Optional evaluation dataset.
            training_args: HF TrainingArguments. If None, a minimal CPU default
                set is created.
            tracker: Optional experiment tracker for streaming metrics.
            class_weights: Optional per-class loss weights.
            callbacks: Optional additional TrainerCallback instances (e.g.
                ``SessionWatchdogCallback``, ``EarlyStoppingCallback``).
            label2id: Optional fixed ``label -> int`` mapping persisted to ``model.config``.
            id2label: Optional fixed ``int -> label`` mapping persisted to ``model.config``.

        Returns:
            Configured ``WeightedTrainer`` instance.
        """
        if label2id is not None or id2label is not None:
            apply_label_map_to_model_config(model, label2id=label2id, id2label=id2label)

        if training_args is None:
            training_args = TrainingArguments(
                output_dir="outputs/trainer_default",
                num_train_epochs=1,
                per_device_train_batch_size=2,
                per_device_eval_batch_size=2,
                logging_strategy="no",
                report_to="none",
            )

        resolved_callbacks: list[Any] = []
        if tracker is not None:
            resolved_callbacks.append(VertexMetricsCallback(tracker))
        if callbacks:
            for cb in callbacks:
                if cb not in resolved_callbacks:
                    resolved_callbacks.append(cb)

        # Support both legacy ``tokenizer=`` (transformers<5) and
        # ``processing_class=`` (transformers>=5) signatures.
        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "args": training_args,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "compute_metrics": compute_metrics_for_hf,
            "class_weights": class_weights,
            "callbacks": resolved_callbacks,
        }
        if "tokenizer" in inspect.signature(Trainer.__init__).parameters:
            trainer_kwargs["tokenizer"] = tokenizer
        else:
            trainer_kwargs["processing_class"] = tokenizer

        return WeightedTrainer(**trainer_kwargs)
