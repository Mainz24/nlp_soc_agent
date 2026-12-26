"""Tests that generated Kaggle scripts set KAGGLE_URL_BASE before importing kaggle_secrets."""

from __future__ import annotations

from pathlib import Path

import pytest

from soc_agent.dispatch import KernelBuilder

_EXPECTED_ENV_STMT = 'os.environ["KAGGLE_URL_BASE"] = "https://www.kaggle.com"'
_KAGGLE_CLIENT_TRY_BLOCK = "try:\n    from kaggle_secrets import UserSecretsClient"
_KAGGLE_CLIENT_IMPORT = "from kaggle_secrets import UserSecretsClient"


def test_minilm_sets_kaggle_url_base_before_kaggle_secrets_import(tmp_path: Path) -> None:
    """R02: minilm fold=0 script sets KAGGLE_URL_BASE before importing kaggle_secrets."""
    builder = KernelBuilder(username="mainz24", output_dir=tmp_path / "kaggle")
    script = builder.build_script(model_name="minilm", fold=0)

    assert _EXPECTED_ENV_STMT in script
    assert script.index("import os") < script.index(_EXPECTED_ENV_STMT)
    assert script.index(_EXPECTED_ENV_STMT) < script.index(_KAGGLE_CLIENT_TRY_BLOCK)
    assert script.index(_EXPECTED_ENV_STMT) < script.index(_KAGGLE_CLIENT_IMPORT)


@pytest.mark.parametrize(
    ("model_name", "fold"),
    [
        ("minilm", 0),
        ("secbert", 0),
    ],
)
def test_kaggle_url_base_override_appears_once_before_secrets_import(
    tmp_path: Path,
    model_name: str,
    fold: int,
) -> None:
    """R02: KAGGLE_URL_BASE override appears exactly once before try/import for each model."""
    builder = KernelBuilder(username="mainz24", output_dir=tmp_path / "kaggle")
    script = builder.build_script(model_name=model_name, fold=fold)

    assert script.count(_EXPECTED_ENV_STMT) == 1
    assert script.index("import os") < script.index(_EXPECTED_ENV_STMT)
    assert script.index(_EXPECTED_ENV_STMT) < script.index(_KAGGLE_CLIENT_TRY_BLOCK)
    assert script.index(_EXPECTED_ENV_STMT) < script.index(_KAGGLE_CLIENT_IMPORT)
