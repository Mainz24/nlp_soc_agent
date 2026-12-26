"""Tests for R11.7: Hydra serialization config composition."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

CONFIG_DIR = Path("configs").resolve()


@pytest.fixture(autouse=True)
def _clear_hydra():
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


def test_r11_config_composition():
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config")
    assert "serialization" in cfg
    assert cfg.serialization.max_tokens == 512
    assert cfg.serialization.default_window_size == 5
    assert cfg.serialization.supported_window_sizes == [5, 6, 7]


def test_r11_config_override_via_cli():
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=["serialization.max_tokens=128"],
        )
    assert cfg.serialization.max_tokens == 128
    assert cfg.serialization.default_window_size == 5


def test_r11_config_standalone_serialization_config():
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="serialization")
    assert cfg.serialization.max_tokens == 512
