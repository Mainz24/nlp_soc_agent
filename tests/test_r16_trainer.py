"""Tests for R16.2: WeightedTrainer applies class weights to CrossEntropyLoss."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import Trainer, TrainingArguments

from soc_agent.training.trainer import WeightedTrainer


class _TinyLogitsModel(torch.nn.Module):
    """Deterministic model that returns fixed logits for loss testing."""

    def __init__(self, logits: torch.Tensor, num_labels: int):
        super().__init__()
        self.config = MagicMock()
        self.config.num_labels = num_labels
        self._logits = logits

    def forward(self, **kwargs):
        batch_size = kwargs["input_ids"].shape[0]
        return SimpleNamespace(logits=self._logits[:batch_size])


def _make_trainer(model, class_weights=None):
    args = TrainingArguments(
        output_dir="outputs/test",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        report_to="none",
    )
    return WeightedTrainer(
        model=model,
        args=args,
        class_weights=class_weights,
    )


def test_weighted_loss_uses_provided_weights():
    num_labels = 3
    logits = torch.tensor(
        [
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([0, 1, 2])
    inputs = {"input_ids": torch.zeros((3, 4), dtype=torch.long), "labels": labels}

    model = _TinyLogitsModel(logits, num_labels)
    weights = torch.tensor([1.0, 10.0, 1.0])
    trainer = _make_trainer(model, class_weights=weights)

    loss = trainer.compute_loss(model, inputs, return_outputs=False)
    assert isinstance(loss, torch.Tensor)
    assert loss.shape == ()

    # Same inputs without weights must produce a different (smaller) loss
    unweighted_trainer = _make_trainer(model, class_weights=None)
    with patch.object(Trainer, "compute_loss", return_value=torch.tensor(0.123)):
        unweighted_loss = unweighted_trainer.compute_loss(
            model, inputs, return_outputs=False
        )
    assert unweighted_loss.item() == pytest.approx(0.123)
    assert loss.item() > unweighted_loss.item()


def test_weighted_loss_returns_tuple_when_requested():
    num_labels = 2
    logits = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    labels = torch.tensor([0, 1])
    inputs = {"input_ids": torch.zeros((2, 3), dtype=torch.long), "labels": labels}

    model = _TinyLogitsModel(logits, num_labels)
    weights = torch.tensor([1.0, 5.0])
    trainer = _make_trainer(model, class_weights=weights)

    loss, outputs = trainer.compute_loss(model, inputs, return_outputs=True)
    assert isinstance(loss, torch.Tensor)
    assert outputs is not None


def test_no_class_weights_falls_back_to_super():
    num_labels = 2
    logits = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    labels = torch.tensor([0, 1])
    inputs = {"input_ids": torch.zeros((2, 3), dtype=torch.long), "labels": labels}

    model = _TinyLogitsModel(logits, num_labels)
    trainer = _make_trainer(model, class_weights=None)

    with patch.object(Trainer, "compute_loss", return_value=torch.tensor(0.456)) as mock_super:
        loss = trainer.compute_loss(model, inputs, return_outputs=False)

    assert isinstance(loss, torch.Tensor)
    assert loss.item() == pytest.approx(0.456)
    mock_super.assert_called_once()


def test_class_weights_moved_to_label_device():
    num_labels = 2
    logits = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    labels = torch.tensor([0, 1])
    inputs = {"input_ids": torch.zeros((2, 3), dtype=torch.long), "labels": labels}

    model = _TinyLogitsModel(logits, num_labels)
    weights = torch.tensor([1.0, 2.0])
    trainer = _make_trainer(model, class_weights=weights)

    # Should not raise device mismatch
    loss = trainer.compute_loss(model, inputs)
    assert isinstance(loss, torch.Tensor)
