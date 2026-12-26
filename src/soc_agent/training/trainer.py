"""Weighted HuggingFace Trainer for imbalanced MITRE ATT&CK tactic classes.

Implements R16.2: optional per-class weights in CrossEntropyLoss.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from transformers import Trainer


class WeightedTrainer(Trainer):
    """HuggingFace Trainer variant that supports a weighted CrossEntropyLoss.

    Args:
        class_weights: Optional 1-D tensor of shape ``(num_labels,)`` passed as
            the ``weight`` argument to ``torch.nn.CrossEntropyLoss``.
    """

    def __init__(self, class_weights: Optional[torch.Tensor] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: Any,
        inputs: Dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: Optional[torch.Tensor | int] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        """Compute loss, optionally using class weights.

        Falls back to the default Trainer loss logic when no weights are given.
        """
        labels = inputs.get("labels")
        if self.class_weights is None or labels is None:
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

        outputs = model(**inputs)
        if hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            logits = outputs["logits"]
        if logits is None:
            raise ValueError("Model outputs do not contain 'logits'.")

        device = labels.device
        weights = self.class_weights.to(device)
        loss_fct = torch.nn.CrossEntropyLoss(weight=weights)
        num_labels = int(getattr(getattr(self.model, "config", None), "num_labels", logits.shape[-1]))
        loss = loss_fct(
            logits.view(-1, num_labels),
            labels.view(-1),
        )

        return (loss, outputs) if return_outputs else loss
