"""Tests for R12.6: Hydra split configuration composition."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from soc_agent.utils.config_schema import RootConfig

CONFIG_DIR = Path("configs").resolve()


@pytest.fixture(autouse=True)
def _clear_hydra() -> None:
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


def test_r12_config_composition_defaults() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config")
    assert "split" in cfg
    assert cfg.split.n_splits == 3
    assert cfg.split.group_by == "host"
    assert cfg.split.target_col == "label_tactic"
    assert cfg.split.seed == 42
    assert cfg.split.shuffle is True


def test_r12_config_override_via_cli() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "split.n_splits=4",
                "split.group_by=session",
                "split.seed=7",
            ],
        )
    assert cfg.split.n_splits == 4
    assert cfg.split.group_by == "session"
    assert cfg.split.seed == 7
    assert cfg.split.shuffle is True


def test_r12_config_standalone_split_config() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="split")
    assert cfg.split.n_splits == 3
    assert cfg.split.group_by == "host"


def test_r12_config_validates_against_root_config() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=["split.n_splits=10"],
        )
    resolved = {
        k: v for k, v in dict(cfg).items() if not k.startswith("_")
    }
    validated = RootConfig.model_validate(resolved)
    assert validated.split.n_splits == 10
    assert validated.split.shuffle is True


@pytest.mark.parametrize(
    ("model_name", "expected_repo"),
    [
        ("secbert", "Mainz24/secbert-soc-tactic"),
        ("hierarchical_secbert", "Mainz24/hierarchical-secbert-soc-tactic"),
        ("minilm", "Mainz24/minilm-soc-tactic"),
    ],
)
def test_hf_repo_namespace_exact_case_in_configs_and_kernel_builder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_name: str,
    expected_repo: str,
) -> None:
    """Regression: HF repo ids must use exact-case 'Mainz24/' namespace, never lowercase 'mainz24/'."""
    from soc_agent.dispatch import KernelBuilder

    monkeypatch.delenv("HF_REPO_ID", raising=False)

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"model={model_name}"])

    resolved_repo = str(cfg.model.hf_repo_id)
    assert resolved_repo == expected_repo
    assert resolved_repo.startswith("Mainz24/")
    assert not resolved_repo.startswith("mainz24/")

    builder = KernelBuilder(output_dir=tmp_path / "kaggle")
    resolved_kb_cfg = builder.compose_hydra_config(base_model=model_name, slug_key=model_name)
    kb_repo = str(resolved_kb_cfg["model"]["hf_repo_id"])
    assert kb_repo == expected_repo
    assert kb_repo.startswith("Mainz24/")
    assert not kb_repo.startswith("mainz24/")

    script = builder.build_script(model_name=model_name, fold=0)
    assert 'f"Mainz24/{_BASE_MODEL_SLUG}-soc-tactic"' in script
    assert 'f"mainz24/{_BASE_MODEL_SLUG}-soc-tactic"' not in script
    assert expected_repo in script
    assert expected_repo.replace("Mainz24/", "mainz24/") not in script

    # Kaggle slugs remain lowercase mainz24/...
    meta = builder.build_metadata(task_slug=model_name, fold=0)
    assert meta["id"].startswith("mainz24/")
    assert "mainz24/soc-dsl-parquet" in meta["dataset_sources"]
