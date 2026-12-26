"""Tests for R01: uv skeleton, packaging layout, and pre-commit configuration."""

import tomllib
from pathlib import Path

import yaml


def test_r01_uv_project_structure():
    root = Path(__file__).resolve().parent.parent

    # Assert configuration and lock files exist
    pyproject_path = root / "pyproject.toml"
    assert pyproject_path.exists(), "pyproject.toml must exist"

    uv_lock_path = root / "uv.lock"
    assert uv_lock_path.exists(), "uv.lock must exist"
    assert uv_lock_path.stat().st_size > 0, "uv.lock must not be empty"

    python_version_path = root / ".python-version"
    assert python_version_path.exists(), ".python-version must exist"
    assert "3.11" in python_version_path.read_text(encoding="utf-8")

    gitignore_path = root / ".gitignore"
    assert gitignore_path.exists(), ".gitignore must exist"
    gitignore_content = gitignore_path.read_text(encoding="utf-8")
    assert ".venv" in gitignore_content
    assert "__pycache__" in gitignore_content

    # Validate pyproject.toml structure
    with open(pyproject_path, "rb") as f:
        pyproject = tomllib.load(f)

    project_meta = pyproject.get("project", {})
    assert project_meta.get("name") in ("soc-agent", "soc_agent")
    assert "dependencies" in project_meta
    deps = project_meta["dependencies"]
    assert any("hydra-core" in d for d in deps), "hydra-core must be a dependency"
    assert any("pydantic" in d for d in deps), "pydantic must be a dependency"

    # Validate package layout
    src_dir = root / "src" / "soc_agent"
    assert src_dir.is_dir(), "src/soc_agent/ directory must exist"
    assert (src_dir / "__init__.py").exists(), "src/soc_agent/__init__.py must exist"

    utils_dir = src_dir / "utils"
    assert utils_dir.is_dir(), "src/soc_agent/utils/ directory must exist"
    assert (utils_dir / "__init__.py").exists(), "src/soc_agent/utils/__init__.py must exist"
    assert (utils_dir / "config_schema.py").exists(), (
        "src/soc_agent/utils/config_schema.py must exist"
    )

    # Validate importability
    from soc_agent.utils.config_schema import RootConfig, validate_configs

    assert RootConfig is not None
    assert callable(validate_configs)


def test_r01_pre_commit_hooks_defined():
    root = Path(__file__).resolve().parent.parent
    pre_commit_file = root / ".pre-commit-config.yaml"
    assert pre_commit_file.exists(), ".pre-commit-config.yaml must exist"

    with open(pre_commit_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert "repos" in config, ".pre-commit-config.yaml must have 'repos' key"
    repos = config["repos"]

    hook_ids = set()
    for repo in repos:
        for hook in repo.get("hooks", []):
            hook_ids.add(hook.get("id"))

    assert "ruff" in hook_ids, "ruff hook must be defined in pre-commit config"
    assert "mypy" in hook_ids, "mypy hook must be defined in pre-commit config"
    assert "detect-secrets" in hook_ids, "detect-secrets hook must be defined in pre-commit config"
    assert "gitleaks" in hook_ids, "gitleaks hook must be defined in pre-commit config"
