"""Pydantic schema definitions and validation utilities for Hydra configs."""

from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field


class ModelArch(str, Enum):
    TFIDF_RIDGE = "tfidf_ridge"
    MINILM = "minilm"
    SECBERT = "secbert"
    HIERARCHICAL_SECBERT = "hierarchical_secbert"
    CASCADE_SECBERT = "cascade_secbert"


class TrainEnv(str, Enum):
    LOCAL_SMOKE = "local_smoke"
    KAGGLE = "kaggle"
    COLAB = "colab"


class DataConfig(BaseModel):
    dataset_name: str
    source_format: str
    num_classes: int = Field(default=14, ge=2, le=50)
    min_rows: int = Field(default=2000, ge=1)
    raw_path: str = ""
    processed_path: str = ""
    split_strategy: str = "stratified_group_kfold"
    n_splits: int = Field(default=3, ge=2)
    random_state: int = 42


class ModelConfig(BaseModel):
    architecture: ModelArch
    pretrained_name: Optional[str] = None
    base_encoder: Optional[str] = None
    encoder_repo_id: Optional[str] = None
    minilm_dataset_slug: Optional[str] = None
    num_classes: int = Field(default=14, ge=2, le=50)
    max_seq_length: Optional[int] = Field(default=None, le=512)
    dropout: Optional[float] = Field(default=None, ge=0.0, le=0.5)
    classifier_pooling: Optional[str] = None
    window_size: Optional[int] = None
    window_sizes: Optional[List[int]] = None
    include_single_event_control: Optional[bool] = None
    hidden_dim: Optional[int] = None
    temporal_aggregation: Optional[str] = None
    aggregator: Optional[Dict[str, Any]] = None
    cascade: Optional[Dict[str, Any]] = None
    train: Optional[Dict[str, Any]] = None
    hf_repo_id: Optional[str] = None
    ngram_range: Optional[List[int]] = None
    max_features: Optional[int] = None
    alpha: Optional[float] = None


class TrainConfig(BaseModel):
    env: TrainEnv
    seed: int = 42
    epochs: int = Field(default=1, ge=1, le=100)
    batch_size: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    fp16: bool = False
    gradient_accumulation_steps: int = Field(default=1, ge=1)
    early_stopping_patience: int = Field(default=1, ge=1)
    dry_run: bool = False
    output_dir: str = "outputs"
    max_training_hours: float = Field(default=1.0, gt=0.0)


class TrackingConfig(BaseModel):
    backend: str
    project_id: Optional[str] = None
    location: Optional[str] = None
    experiment_name: Optional[str] = None
    credentials_env_var: Optional[str] = None
    auto_log_checkpoints: Optional[bool] = None
    output_dir: Optional[str] = None
    log_csv: Optional[bool] = None


class StorageConfig(BaseModel):
    backend: str
    endpoint_url: Optional[str] = None
    bucket_name: Optional[str] = None
    prefix: Optional[str] = None
    data_dir: Optional[str] = None
    cache_dir: Optional[str] = None


class ComputeConfig(BaseModel):
    provider: str
    accelerator: str
    max_runtime_hours: float = Field(default=1.0, gt=0.0)
    cpu_count: int = Field(default=2, ge=1)
    memory_gb: int = Field(default=2, ge=1)


class SplitConfig(BaseModel):
    n_splits: int = Field(default=3, ge=2)
    group_by: str = "host"
    target_col: str = "label_tactic"
    seed: int = 42
    shuffle: bool = True


class RootConfig(BaseModel):
    project_name: str = "nlp_soc_agent"
    experiment_name: str = "mitre_tactic_triage"
    version: str = "0.1.0"
    data: DataConfig
    model: ModelConfig
    train: TrainConfig
    tracking: TrackingConfig
    storage: StorageConfig
    compute: ComputeConfig
    split: SplitConfig = SplitConfig()


def validate_configs(config_root: str | Path) -> None:
    """Validates configuration directory structure and root config file."""
    root = Path(config_root)
    config_file = root / "config.yaml"
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    with open(config_file, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not raw:
        raise ValueError(f"Configuration file {config_file} is empty")

    required_groups = ["data", "model", "train", "tracking", "storage", "compute"]
    for group in required_groups:
        group_dir = root / group
        if not group_dir.is_dir():
            raise FileNotFoundError(f"Required config group directory missing: {group_dir}")
        yaml_files = list(group_dir.glob("*.yaml"))
        if not yaml_files:
            raise ValueError(f"No YAML configs found in group directory: {group_dir}")
