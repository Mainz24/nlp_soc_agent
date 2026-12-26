"""Hugging Face Hub publishing, checkpoint resolution, and session watchdog package.

Implements R19 (T16) & R06.1:
- ``HFHubPublisher`` and ``push_trained_model`` for private repository weight/checkpoint uploads.
- ``link_hf_model_to_tracker`` and ``normalize_commit_sha`` for clean commit SHA lineage.
- ``resolve_checkpoint_from_hub`` for fold-level checkpoint resumption.
- ``SessionWatchdogCallback`` for 12-hour Kaggle/Colab session timeout protection.
"""

from __future__ import annotations

from soc_agent.hub.integration import (
    link_hf_model_to_tracker,
    normalize_commit_sha,
    normalize_repo_id,
)
from soc_agent.hub.publisher import (
    HFHubPublisher,
    push_trained_model,
    push_trained_model_safe,
)
from soc_agent.hub.resumption import resolve_checkpoint_from_hub
from soc_agent.hub.watchdog import WATCHDOG_WARNING_MESSAGE, SessionWatchdogCallback

__all__ = [
    "HFHubPublisher",
    "SessionWatchdogCallback",
    "WATCHDOG_WARNING_MESSAGE",
    "link_hf_model_to_tracker",
    "normalize_commit_sha",
    "normalize_repo_id",
    "push_trained_model",
    "push_trained_model_safe",
    "resolve_checkpoint_from_hub",
]
