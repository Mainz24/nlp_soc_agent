"""Tracker integration utilities for linking Hugging Face Hub commits to experiments.

Implements R19.2 & R06.1: strict cross-referencing of Hugging Face Hub repository IDs,
normalized clean commit SHAs, folds, and revisions into BaseExperimentTracker
(Vertex AI / LocalJson) without duplicate commit URL prefixes.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from soc_agent.utils.tracker import BaseExperimentTracker

logger = logging.getLogger("nlp_soc.hub.integration")

_HF_BASE_URL = "https://huggingface.co"


def normalize_repo_id(repo_id: str) -> str:
    """Validate and normalize a Hugging Face Hub ``owner/repo`` identifier."""
    if not repo_id or not str(repo_id).strip():
        raise ValueError("repo_id must be a non-empty string.")
    cleaned = str(repo_id).strip()
    for prefix in ("https://huggingface.co/", "http://huggingface.co/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    if "/commit/" in cleaned:
        cleaned = cleaned.split("/commit/", 1)[0]
    if "/tree/" in cleaned:
        cleaned = cleaned.split("/tree/", 1)[0]
    cleaned = cleaned.strip("/")
    if not cleaned:
        raise ValueError("repo_id must be a non-empty string.")
    return cleaned


def normalize_commit_sha(commit_sha: Any) -> str:
    """Extract a clean Git commit SHA from a raw SHA, ``CommitInfo``, or HF commit URL."""
    if commit_sha is None:
        raise ValueError("commit_sha must be a non-empty string.")

    for attr in ("oid", "commit_oid", "sha"):
        attr_val = getattr(commit_sha, attr, None)
        if isinstance(attr_val, str) and attr_val.strip() and "://" not in attr_val:
            return attr_val.strip().strip("/")

    commit_url_attr = getattr(commit_sha, "commit_url", None)
    raw = (
        commit_url_attr.strip()
        if isinstance(commit_url_attr, str) and commit_url_attr.strip()
        else str(commit_sha).strip()
    )
    if not raw:
        raise ValueError("commit_sha must be a non-empty string.")

    if "/commit/" in raw:
        raw = raw.rsplit("/commit/", 1)[-1]

    raw = raw.split("?", 1)[0].split("#", 1)[0].strip().strip("/")
    if not raw:
        raise ValueError("commit_sha must be a non-empty string.")
    if raw.startswith(("http://", "https://")):
        raise ValueError(
            f"Invalid commit_sha '{commit_sha}'; expected commit SHA or HF commit URL."
        )
    return raw


def link_hf_model_to_tracker(
    tracker: BaseExperimentTracker,
    repo_id: str,
    commit_sha: str,
    fold: int,
    revision: Optional[str] = None,
) -> None:
    """Record Hugging Face Hub model lineage into the active experiment tracker.

    Logs ``hf_repo_id``, clean ``hf_commit_sha``, ``hf_fold``, and ``hf_revision``
    parameters along with a single well-formed ``hf_model_hub`` commit URL reference.

    Args:
        tracker: Active BaseExperimentTracker instance (Vertex AI or LocalJson).
        repo_id: Hugging Face Hub repository identifier (e.g. ``mainz24/secbert-soc``).
        commit_sha: Commit SHA (or ``CommitInfo`` / commit URL normalized to clean SHA).
        fold: Cross-validation fold index (e.g. ``0..4``).
        revision: Optional branch/revision name; defaults to normalized ``commit_sha``.
    """
    clean_repo_id = normalize_repo_id(repo_id)
    clean_sha = normalize_commit_sha(commit_sha)

    if revision is not None and str(revision).strip():
        raw_rev = str(revision).strip()
        resolved_revision = (
            normalize_commit_sha(raw_rev)
            if ("/commit/" in raw_rev or raw_rev.startswith(("http://", "https://")))
            else raw_rev
        )
    else:
        resolved_revision = clean_sha

    commit_url = f"{_HF_BASE_URL}/{clean_repo_id}/commit/{clean_sha}"

    if hasattr(tracker, "log_param"):
        tracker.log_param("hf_repo_id", clean_repo_id)
        tracker.log_param("hf_commit_sha", clean_sha)
        tracker.log_param("hf_fold", fold)
        tracker.log_param("hf_revision", resolved_revision)
    else:
        tracker.log_params(
            {
                "hf_repo_id": clean_repo_id,
                "hf_commit_sha": clean_sha,
                "hf_fold": fold,
                "hf_revision": resolved_revision,
            }
        )

    tracker.log_artifact_ref("hf_model_hub", commit_url)
    logger.info(
        "Linked HF Hub checkpoint to tracker: repo=%s sha=%s fold=%d rev=%s",
        clean_repo_id,
        clean_sha,
        fold,
        resolved_revision,
    )
