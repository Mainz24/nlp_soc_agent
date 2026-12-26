"""Checkpoint resolution and training resumption from Hugging Face Hub.

Implements R19.3: downloading fold/revision snapshots from HF Hub and validating
required model artifacts before passing to ``Trainer.train(resume_from_checkpoint=...)``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import huggingface_hub
from huggingface_hub import snapshot_download

logger = logging.getLogger("nlp_soc.hub.resumption")

_ORIG_SNAPSHOT_DOWNLOAD = snapshot_download

REQUIRED_CONFIG_FILE = "config.json"
WEIGHT_FILE_CANDIDATES = ("model.safetensors", "pytorch_model.bin")


def _resolve_snapshot_download_fn() -> Any:
    """Resolve snapshot_download function supporting both module and package mocks."""
    return (
        huggingface_hub.snapshot_download
        if snapshot_download is _ORIG_SNAPSHOT_DOWNLOAD
        else snapshot_download
    )


def resolve_checkpoint_from_hub(
    repo_id: str,
    fold: int,
    revision: Optional[str] = None,
    cache_dir: Optional[Path | str] = None,
    token: Optional[str] = None,
) -> Path:
    """Download and validate a fold checkpoint from Hugging Face Hub.

    Args:
        repo_id: Hugging Face Hub repository slug (e.g. ``mainz24/secbert-soc``).
        fold: Cross-validation fold index (e.g. ``0..4``).
        revision: Optional branch/tag/commit SHA; defaults to ``f"fold-{fold}"``.
        cache_dir: Optional local directory for caching downloaded snapshots.
        token: Optional HF token; defaults to ``os.environ.get("HF_TOKEN")``.

    Returns:
        Validated local ``Path`` suitable for ``trainer.train(resume_from_checkpoint=path)``.

    Raises:
        ValueError: If ``repo_id`` is empty or invalid.
        FileNotFoundError: If the downloaded snapshot is missing ``config.json``
            or model weight files (``model.safetensors`` / ``pytorch_model.bin``).
    """
    if not repo_id or not repo_id.strip() or "/" not in repo_id:
        raise ValueError(
            f"Invalid repo_id '{repo_id}'. Expected 'owner/repo' format (e.g. 'mainz24/secbert-soc')."
        )

    resolved_revision = revision if revision is not None else f"fold-{fold}"
    resolved_token = token if token is not None else os.environ.get("HF_TOKEN")
    cache_dir_str = str(cache_dir) if cache_dir is not None else None

    download_fn = _resolve_snapshot_download_fn()
    local_dir = download_fn(
        repo_id=repo_id,
        revision=resolved_revision,
        cache_dir=cache_dir_str,
        token=resolved_token,
    )

    checkpoint_path = Path(local_dir)
    if not checkpoint_path.exists() or not checkpoint_path.is_dir():
        raise FileNotFoundError(
            f"Downloaded checkpoint directory does not exist: {checkpoint_path}"
        )

    config_file = checkpoint_path / REQUIRED_CONFIG_FILE
    if not config_file.is_file():
        raise FileNotFoundError(
            f"Checkpoint at '{checkpoint_path}' is missing required '{REQUIRED_CONFIG_FILE}'."
        )

    has_weights = any(
        (checkpoint_path / candidate).is_file()
        for candidate in WEIGHT_FILE_CANDIDATES
    )
    if not has_weights:
        raise FileNotFoundError(
            f"Checkpoint at '{checkpoint_path}' is missing model weights. "
            f"Expected one of: {', '.join(WEIGHT_FILE_CANDIDATES)}."
        )

    logger.info(
        "Resolved valid HF Hub checkpoint for %s (fold=%d, revision=%s) at %s",
        repo_id,
        fold,
        resolved_revision,
        checkpoint_path,
    )
    return checkpoint_path
