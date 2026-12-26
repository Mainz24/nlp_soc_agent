"""12-Hour Session Watchdog Callback for Kaggle and Colab GPU runtimes.

Implements R19.4: prevents hard session timeout kills (12h Kaggle/Colab limit)
by triggering a graceful training stop and emergency checkpoint push to HF Hub
once the safety threshold (default 11h 15m) is reached.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

from transformers import TrainerCallback, TrainerControl, TrainingArguments

from soc_agent.hub.publisher import HFHubPublisher

logger = logging.getLogger("nlp_soc.hub.watchdog")

WATCHDOG_WARNING_MESSAGE = (
    "Approaching 12h session limit. Triggering graceful training stop and emergency checkpoint push."
)


class SessionWatchdogCallback(TrainerCallback):
    """HuggingFace TrainerCallback guarding against 12-hour Kaggle/Colab session timeouts."""

    def __init__(
        self,
        max_session_hours: float = 12.0,
        safety_margin_minutes: float = 45.0,
        emergency_publisher: Optional[HFHubPublisher] = None,
        repo_id: Optional[str] = None,
        fold: int = 0,
    ) -> None:
        super().__init__()
        if max_session_hours <= 0:
            raise ValueError("max_session_hours must be positive.")
        if safety_margin_minutes < 0:
            raise ValueError("safety_margin_minutes must be non-negative.")

        self.max_session_hours = float(max_session_hours)
        self.safety_margin_minutes = float(safety_margin_minutes)
        self.cutoff_seconds: float = (self.max_session_hours * 3600.0) - (
            self.safety_margin_minutes * 60.0
        )
        if self.cutoff_seconds <= 0:
            raise ValueError(
                "cutoff_seconds must be positive; safety_margin_minutes exceeds max_session_hours."
            )

        self.emergency_publisher = emergency_publisher
        self.repo_id = repo_id
        self.fold = fold
        self.start_time: float = time.time()
        self.triggered: bool = False
        self.last_commit_sha: Optional[str] = None

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: Any,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        self.start_time = time.time()
        self.triggered = False
        return control

    def _check_and_trigger(
        self,
        args: TrainingArguments,
        state: Any,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        if self.triggered:
            control.should_training_stop = True
            return control

        elapsed = time.time() - self.start_time
        if elapsed < self.cutoff_seconds:
            return control

        control.should_training_stop = True
        control.should_save = True
        logger.warning(WATCHDOG_WARNING_MESSAGE)

        output_dir_raw = getattr(args, "output_dir", None) or "outputs/emergency_checkpoint"
        checkpoint_dir = Path(output_dir_raw)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        model = kwargs.get("model")
        if model is not None and hasattr(model, "save_pretrained"):
            model.save_pretrained(str(checkpoint_dir))

        tokenizer = kwargs.get("tokenizer") or kwargs.get("processing_class")
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(checkpoint_dir))

        if self.emergency_publisher is not None:
            target_repo = self.repo_id or "mainz24/soc-agent-emergency"
            raw_epoch = getattr(state, "epoch", None)
            epoch_int = int(raw_epoch) if raw_epoch is not None else None
            commit_msg = (
                f"Checkpoint fold={self.fold} epoch={epoch_int}"
                if epoch_int is not None
                else f"Checkpoint fold={self.fold}"
            )
            self.last_commit_sha = self.emergency_publisher.push_checkpoint(
                checkpoint_dir=checkpoint_dir,
                repo_id=target_repo,
                fold=self.fold,
                epoch=epoch_int,
                commit_message=commit_msg,
            )

        self.triggered = True
        return control

    def on_step_end(
        self,
        args: TrainingArguments,
        state: Any,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        return self._check_and_trigger(args, state, control, **kwargs)

    def on_epoch_end(
        self,
        args: TrainingArguments,
        state: Any,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        return self._check_and_trigger(args, state, control, **kwargs)
