"""Tests for R02: Hydra config hierarchy, composition, and env interpolation."""

import itertools
import re
from pathlib import Path

import hydra
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from soc_agent.utils.config_schema import RootConfig


def test_r02_hydra_group_composition():
    root = Path(__file__).resolve().parent.parent
    configs_dir = root / "configs"

    data_options = ["mordor_tactics", "beth_tactics"]
    model_options = ["tfidf_ridge", "minilm", "secbert", "hierarchical_secbert"]
    train_options = ["local_smoke", "kaggle", "colab"]
    tracking_options = ["vertex_ai", "local_json"]
    storage_options = ["garage_s3", "local"]
    compute_options = ["kaggle", "colab", "local"]

    GlobalHydra.instance().clear()
    with hydra.initialize_config_dir(config_dir=str(configs_dir), version_base="1.3"):
        # Test default configuration
        default_cfg = hydra.compose(config_name="config")
        assert default_cfg is not None
        assert default_cfg.project_name == "nlp_soc_agent"

        # Test every valid group combination (288 combinations)
        for d, m, tr, tk, s, c in itertools.product(
            data_options,
            model_options,
            train_options,
            tracking_options,
            storage_options,
            compute_options,
        ):
            overrides = [
                f"data={d}",
                f"model={m}",
                f"train={tr}",
                f"tracking={tk}",
                f"storage={s}",
                f"compute={c}",
            ]
            cfg = hydra.compose(config_name="config", overrides=overrides)
            assert cfg.data.dataset_name in ("mordor_tactics", "beth_tactics")
            assert cfg.model.architecture in model_options
            assert cfg.train.env in ("local_smoke", "kaggle", "colab")
            assert cfg.tracking.backend in ("vertex_ai", "local_json")
            assert cfg.storage.backend in ("garage_s3", "local")
            assert cfg.compute.provider in ("kaggle", "colab", "local")

            # Resolve container and validate against RootConfig schema
            resolved_dict = OmegaConf.to_container(cfg, resolve=True)
            validated = RootConfig.model_validate(resolved_dict)
            assert validated.project_name == "nlp_soc_agent"


def test_r02_no_hardcoded_paths_or_uris():
    root = Path(__file__).resolve().parent.parent
    configs_dir = root / "configs"
    yaml_files = list(configs_dir.rglob("*.yaml"))
    assert len(yaml_files) >= 17, "All expected Hydra YAML files must exist"

    forbidden_absolute_patterns = [
        re.compile(r"/home/"),
        re.compile(r"/Users/"),
        re.compile(r"/root/"),
        re.compile(r"/tmp/"),
        re.compile(r"/var/"),
        re.compile(r"[A-Z]:\\"),
    ]

    uri_pattern = re.compile(r"(https?://|s3://|gs://)")

    for yaml_path in yaml_files:
        content = yaml_path.read_text(encoding="utf-8")

        # Assert no hardcoded developer absolute filesystem paths
        for pattern in forbidden_absolute_patterns:
            assert not pattern.search(content), (
                f"Hardcoded absolute path found in {yaml_path.name}: {pattern.pattern}"
            )

        # Assert that any network or cloud URI is strictly interpolated via oc.env, never raw
        for line_num, line in enumerate(content.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if uri_pattern.search(line):
                assert "${oc.env:" in line, (
                    f"Un-interpolated raw URI detected in {yaml_path.name}:{line_num}: {line}"
                )


def test_r02_env_interpolation_syntax():
    root = Path(__file__).resolve().parent.parent
    configs_dir = root / "configs"
    yaml_files = list(configs_dir.rglob("*.yaml"))

    # Pattern for interpolation: ${...}
    interpolation_pattern = re.compile(r"\$\{([^}]+)\}")
    # Pattern for raw bash style $VAR
    bash_var_pattern = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*")

    for yaml_path in yaml_files:
        content = yaml_path.read_text(encoding="utf-8")
        for line_num, line in enumerate(content.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue

            # Ensure no unescaped bash variables like $VAR outside ${...}
            non_interp = interpolation_pattern.sub("", line)
            assert not bash_var_pattern.search(non_interp), (
                f"Bash-style variable expansion $VAR not allowed in {yaml_path.name}:{line_num}: {line}"
            )

            # Ensure all environment interpolations use oc.env: prefix
            for match in interpolation_pattern.finditer(line):
                expr = match.group(1).strip()
                # If it refers to another config key like experiment_name, that's fine
                # If it references environment variables, it must start with oc.env:
                if "env:" in expr or "ENV" in expr or expr.isupper():
                    assert expr.startswith("oc.env:"), (
                        f"Environment interpolation must use 'oc.env:' syntax in "
                        f"{yaml_path.name}:{line_num}: {line}"
                    )
