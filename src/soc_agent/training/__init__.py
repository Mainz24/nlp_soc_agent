"""Training package public API for R16 & R04."""

from __future__ import annotations

from soc_agent.training.callback import VertexMetricsCallback
from soc_agent.training.harness import (
    DEFAULT_TACTIC_ID2LABEL,
    DEFAULT_TACTIC_LABEL2ID,
    HFTrainerWrapper,
    build_integer_fallback_label_map,
    compute_fold_class_weights,
    discover_label_map_path,
    encode_labels_with_map,
    load_tactic_label_map,
)
from soc_agent.training.metrics_utils import compute_metrics_for_hf
from soc_agent.training.tokenizer_utils import (
    DEFAULT_CYBER_SPECIAL_TOKENS,
    apply_label_map_to_model_config,
    setup_tokenizer_and_model,
)
from soc_agent.training.trainer import WeightedTrainer

__all__ = [
    "VertexMetricsCallback",
    "WeightedTrainer",
    "HFTrainerWrapper",
    "setup_tokenizer_and_model",
    "apply_label_map_to_model_config",
    "compute_metrics_for_hf",
    "DEFAULT_CYBER_SPECIAL_TOKENS",
    "DEFAULT_TACTIC_LABEL2ID",
    "DEFAULT_TACTIC_ID2LABEL",
    "load_tactic_label_map",
    "discover_label_map_path",
    "build_integer_fallback_label_map",
    "encode_labels_with_map",
    "compute_fold_class_weights",
]
