"""Public API surface for stratified group K-Fold splitting and data quality reports (R12, R03)."""

from __future__ import annotations

from soc_agent.splitting.leakage import GroupLeakageError, verify_no_group_leakage
from soc_agent.splitting.manifest import (
    FoldManifest,
    build_fold_manifest,
    export_manifest,
    load_manifest,
)
from soc_agent.splitting.quality import (
    generate_data_quality_report,
    generate_weak_label_audit_sample,
    save_data_quality_artifacts,
)
from soc_agent.splitting.splitter import (
    MIN_RECOMMENDED_HOSTS,
    GroupKFoldSplitter,
    assign_folds,
    resolve_effective_group_by,
)

__all__ = [
    "FoldManifest",
    "GroupKFoldSplitter",
    "GroupLeakageError",
    "MIN_RECOMMENDED_HOSTS",
    "assign_folds",
    "build_fold_manifest",
    "export_manifest",
    "generate_data_quality_report",
    "generate_weak_label_audit_sample",
    "load_manifest",
    "resolve_effective_group_by",
    "save_data_quality_artifacts",
    "verify_no_group_leakage",
]
