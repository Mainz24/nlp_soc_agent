"""Hugging Face Hub publisher for private model, tokenizer, and checkpoint versioning.

Implements R19.1 and R19.6:
- Private-by-default repository creation (``private=True``).
- Per-fold revision versioning (``fold-0..4``).
- Exact Git commit SHA extraction for Vertex AI / LocalJson lineage tracking.
- Strict ``HF_TOKEN`` isolation via environment or explicit runtime injection.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional

import huggingface_hub
from huggingface_hub import HfApi

from soc_agent.hub.integration import link_hf_model_to_tracker, normalize_commit_sha
from soc_agent.utils.tracker import BaseExperimentTracker

logger = logging.getLogger("nlp_soc.hub.publisher")

_ORIG_HF_API = HfApi


def _resolve_hf_api_cls() -> Any:
    """Resolve HfApi class supporting both module-level and package-level mocks."""
    return huggingface_hub.HfApi if HfApi is _ORIG_HF_API else HfApi


class HFHubPublisher:
    """Publishes trained models, tokenizers, and fold checkpoints to Hugging Face Hub."""

    def __init__(
        self,
        token: Optional[str] = None,
        api: Optional[Any] = None,
    ) -> None:
        self.token: Optional[str] = (
            token if token is not None else os.environ.get("HF_TOKEN")
        )
        api_cls = _resolve_hf_api_cls()
        self.api: Any = api if api is not None else api_cls(token=self.token)

    @staticmethod
    def _validate_repo_and_privacy(repo_id: str, private: bool) -> None:
        if not repo_id or not repo_id.strip() or "/" not in repo_id:
            raise ValueError(
                f"Invalid repo_id '{repo_id}'. Expected 'owner/repo' format (e.g. 'mainz24/secbert-soc')."
            )
        if not private:
            raise ValueError(
                "All Hugging Face Hub repositories must be private (private=True)."
            )

    @staticmethod
    def _resolve_repo_url(create_result: Any, repo_id: str) -> str:
        if isinstance(create_result, str) and create_result.strip():
            return create_result.strip()
        url_attr = getattr(create_result, "url", None)
        if isinstance(url_attr, str) and url_attr.strip():
            return url_attr.strip()
        return f"https://huggingface.co/{repo_id}"

    def _extract_commit_sha(
        self,
        upload_result: Any,
        repo_id: str,
        revision: Optional[str] = None,
    ) -> str:
        for attr in ("oid", "commit_oid", "sha"):
            val = getattr(upload_result, attr, None)
            if isinstance(val, str) and val.strip():
                return str(normalize_commit_sha(val))

        commit_url = getattr(upload_result, "commit_url", None)
        if isinstance(commit_url, str) and "/commit/" in commit_url:
            return str(normalize_commit_sha(commit_url))

        if isinstance(upload_result, str) and upload_result.strip():
            return str(normalize_commit_sha(upload_result))

        if hasattr(self.api, "repo_info"):
            try:
                info = (
                    self.api.repo_info(repo_id=repo_id, revision=revision)
                    if revision
                    else self.api.repo_info(repo_id=repo_id)
                )
                for attr in ("sha", "oid"):
                    info_sha = getattr(info, attr, None)
                    if isinstance(info_sha, str) and info_sha.strip():
                        return info_sha.strip()
            except Exception as exc:
                logger.debug("Fallback repo_info lookup failed for %s: %s", repo_id, exc)

        raise RuntimeError(
            f"Failed to obtain commit SHA after uploading to Hugging Face Hub repo '{repo_id}'."
        )

    def _ensure_branch(self, repo_id: str, branch: Optional[str]) -> None:
        if not branch or branch == "main":
            return
        if hasattr(self.api, "create_branch"):
            try:
                self.api.create_branch(
                    repo_id=repo_id,
                    branch=branch,
                    exist_ok=True,
                )
            except Exception as exc:
                logger.debug(
                    "Branch creation skipped or handled by upload_folder for %s@%s: %s",
                    repo_id,
                    branch,
                    exc,
                )

    def push_model_and_tokenizer(
        self,
        model: Any,
        tokenizer: Any,
        repo_id: str,
        commit_message: str = "Upload model and tokenizer",
        branch: Optional[str] = None,
        private: bool = True,
    ) -> tuple[str, str]:
        """Save model and tokenizer and upload them to a private Hugging Face Hub repo.

        Args:
            model: PreTrainedModel instance (with ``save_pretrained``) or directory path.
            tokenizer: PreTrainedTokenizer instance (with ``save_pretrained``) or None.
            repo_id: Target repository slug (e.g. ``mainz24/secbert-soc``).
            commit_message: Commit message recorded on HF Hub.
            branch: Optional target branch/revision (e.g. ``fold-0``).
            private: Must be ``True`` (enforces private repository creation).

        Returns:
            Tuple of ``(commit_sha, repo_url)``.
        """
        self._validate_repo_and_privacy(repo_id=repo_id, private=private)

        create_res = self.api.create_repo(
            repo_id=repo_id,
            private=private,
            exist_ok=True,
        )
        repo_url = self._resolve_repo_url(create_res, repo_id)
        self._ensure_branch(repo_id=repo_id, branch=branch)

        with tempfile.TemporaryDirectory(prefix="soc_hf_push_") as tmp_dir:
            tmp_path = Path(tmp_dir)

            if hasattr(model, "save_pretrained"):
                model.save_pretrained(str(tmp_path))
            elif isinstance(model, (str, Path)) and Path(model).is_dir():
                shutil.copytree(Path(model), tmp_path, dirs_exist_ok=True)
            else:
                raise TypeError(
                    "model must implement save_pretrained() or be an existing directory path."
                )

            if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
                tokenizer.save_pretrained(str(tmp_path))

            upload_kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "folder_path": str(tmp_path),
                "commit_message": commit_message,
            }
            if branch is not None:
                upload_kwargs["revision"] = branch

            upload_res = self.api.upload_folder(**upload_kwargs)

        commit_sha = self._extract_commit_sha(
            upload_res,
            repo_id=repo_id,
            revision=branch,
        )
        logger.info(
            "Pushed model and tokenizer to %s (branch=%s, sha=%s)",
            repo_id,
            branch or "main",
            commit_sha,
        )
        return commit_sha, repo_url

    def push_checkpoint(
        self,
        checkpoint_dir: Path | str,
        repo_id: str,
        fold: int,
        epoch: Optional[int] = None,
        commit_message: Optional[str] = None,
        branch: Optional[str] = None,
        private: bool = True,
    ) -> str:
        """Push a local checkpoint directory to a fold-versioned HF Hub repository.

        Args:
            checkpoint_dir: Local directory containing checkpoint artifacts.
            repo_id: Target repository slug (e.g. ``mainz24/secbert-soc``).
            fold: Fold index (e.g. ``0..4``).
            epoch: Optional epoch number for commit metadata.
            commit_message: Optional custom commit message.
            branch: Optional target branch; defaults to ``f"fold-{fold}"``.
            private: Must be ``True``.

        Returns:
            Exact Git commit SHA string.
        """
        self._validate_repo_and_privacy(repo_id=repo_id, private=private)

        ckpt_path = Path(checkpoint_dir)
        if not ckpt_path.exists() or not ckpt_path.is_dir():
            raise FileNotFoundError(
                f"Checkpoint directory not found or not a directory: {ckpt_path}"
            )

        if commit_message is None:
            if epoch is not None:
                commit_message = f"Checkpoint fold={fold} epoch={epoch}"
            else:
                commit_message = f"Checkpoint fold={fold}"

        target_revision = branch if branch is not None else f"fold-{fold}"

        self.api.create_repo(
            repo_id=repo_id,
            private=private,
            exist_ok=True,
        )
        self._ensure_branch(repo_id=repo_id, branch=target_revision)

        upload_res = self.api.upload_folder(
            repo_id=repo_id,
            folder_path=str(ckpt_path),
            commit_message=commit_message,
            revision=target_revision,
        )
        commit_sha = self._extract_commit_sha(
            upload_res,
            repo_id=repo_id,
            revision=target_revision,
        )
        logger.info(
            "Pushed checkpoint %s to %s (revision=%s, sha=%s)",
            ckpt_path,
            repo_id,
            target_revision,
            commit_sha,
        )
        return commit_sha


def push_trained_model(
    model: Any,
    tokenizer: Any,
    repo_id: str,
    fold: int = 0,
    tracker: Optional[BaseExperimentTracker] = None,
    commit_message: Optional[str] = None,
    branch: Optional[str] = None,
    private: bool = True,
    token: Optional[str] = None,
    publisher: Optional[HFHubPublisher] = None,
) -> tuple[str, str]:
    """Publish a trained model and tokenizer to HF Hub and link SHA to tracker.

    Args:
        model: Trained model object or directory.
        tokenizer: Tokenizer object or None.
        repo_id: Target HF Hub repository slug.
        fold: Fold index (0..4).
        tracker: Optional active BaseExperimentTracker to record lineage.
        commit_message: Optional custom commit message.
        branch: Optional revision/branch name (defaults to ``f"fold-{fold}"``).
        private: Ensure private repository (must be True).
        token: Optional HF token override.
        publisher: Optional pre-configured HFHubPublisher instance.

    Returns:
        Tuple of ``(commit_sha, repo_url)``.
    """
    pub = publisher if publisher is not None else HFHubPublisher(token=token)
    target_branch = branch if branch is not None else f"fold-{fold}"
    msg = commit_message or f"Upload model and tokenizer fold={fold}"

    commit_sha, repo_url = pub.push_model_and_tokenizer(
        model=model,
        tokenizer=tokenizer,
        repo_id=repo_id,
        commit_message=msg,
        branch=target_branch,
        private=private,
    )

    if tracker is not None:
        link_hf_model_to_tracker(
            tracker=tracker,
            repo_id=repo_id,
            commit_sha=commit_sha,
            fold=fold,
            revision=target_branch,
        )

    return commit_sha, repo_url


def push_trained_model_safe(
    model: Any,
    tokenizer: Any,
    repo_id: str,
    fold: int = 0,
    tracker: Optional[BaseExperimentTracker] = None,
    commit_message: Optional[str] = None,
    branch: Optional[str] = None,
    private: bool = True,
    token: Optional[str] = None,
    publisher: Optional[HFHubPublisher] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Non-fatal wrapper around :func:`push_trained_model`.

    Catches any exception from HF Hub upload (e.g. missing/unauthorized
    ``HF_TOKEN``, HTTP 403/404, or network errors), logs a warning containing
    the fold index, ``repo_id@revision``, and exception class/message, and
    returns ``(None, error_message)`` so multi-fold training loops continue.

    Returns:
        Tuple of ``(commit_sha, None)`` on success, or ``(None, error_message)``
        on failure.
    """
    target_revision = branch if branch is not None else f"fold-{fold}"
    try:
        commit_sha, _repo_url = push_trained_model(
            model=model,
            tokenizer=tokenizer,
            repo_id=repo_id,
            fold=fold,
            tracker=tracker,
            commit_message=commit_message,
            branch=branch,
            private=private,
            token=token,
            publisher=publisher,
        )
        return commit_sha, None
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "HF Hub upload failed for fold=%d (%s@%s); continuing without Hub upload (%s)",
            fold,
            repo_id,
            target_revision,
            err_msg,
        )
        return None, err_msg
