"""Tests for R04: Secret protection standards and detect-secrets baseline."""

import json
import re
from pathlib import Path


def test_r04_secrets_baseline_and_no_literals():
    root = Path(__file__).resolve().parent.parent

    # 1. Assert .secrets.baseline exists and is valid
    baseline_file = root / ".secrets.baseline"
    assert baseline_file.exists(), ".secrets.baseline must exist"

    with open(baseline_file, "r", encoding="utf-8") as f:
        baseline = json.load(f)

    assert "version" in baseline, ".secrets.baseline must define version"
    assert "plugins_used" in baseline, ".secrets.baseline must define plugins_used"
    assert len(baseline["plugins_used"]) > 0

    # 2. Assert no hardcoded secrets or credentials matching *_KEY, *_SECRET, *_TOKEN literals
    # We scan all python, yaml, toml, and script files, excluding .venv, .git, and baseline itself
    scanned_extensions = {".py", ".yaml", ".yml", ".toml", ".sh"}
    excluded_dirs = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        "outputs",
        "mlruns",
        "wandb",
    }

    # Pattern detecting literal assignments to secret variables:
    # e.g., FOO_KEY = "actual_secret_value" or secret_token: "secret_value"
    # Exempts: ${oc.env:...}, env var references like os.environ["..."], or empty string defaults ""
    secret_var_pattern = re.compile(
        r"""(?i)(?:[A-Z0-9_]*(?:KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL)[A-Z0-9_]*)\s*[:=]\s*["']([^"'$]+)["']"""
    )

    # Patterns for known API key formats (OpenAI sk-, HuggingFace hf_, GitHub ghp_, AWS AKIA)
    live_token_patterns = [
        re.compile(r"sk-[a-zA-Z0-9]{20,}"),
        re.compile(r"hf_[a-zA-Z0-9]{30,}"),
        re.compile(r"ghp_[a-zA-Z0-9]{30,}"),
        re.compile(r"AKIA[0-9A-Z]{16}"),
    ]

    for path in root.rglob("*"):
        if path.is_file() and path.suffix in scanned_extensions:
            # Skip excluded directories
            if any(part in excluded_dirs for part in path.parts):
                continue
            if path.name == ".secrets.baseline":
                continue

            content = path.read_text(encoding="utf-8")

            # Check known token signatures
            for tok_pat in live_token_patterns:
                assert not tok_pat.search(content), (
                    f"Live token signature pattern matched in {path.name}"
                )

            # Check literal variable assignments
            for line_no, line in enumerate(content.splitlines(), start=1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue

                match = secret_var_pattern.search(line)
                if match:
                    val = match.group(1).strip()
                    # Allow variable names (like credentials_env_var: "GCP_SA_KEY_JSON")
                    # or environment variable names, but disallow actual credential literals (> 8 chars, high entropy)
                    is_env_name = val in (
                        "GCP_SA_KEY_JSON",
                        "GARAGE_ACCESS_KEY",
                        "GARAGE_SECRET_KEY",
                        "HF_TOKEN",
                    )
                    is_empty_or_placeholder = val in ("", "dummy", "test", "none")
                    assert is_env_name or is_empty_or_placeholder or len(val) < 6, (
                        f"Potential hardcoded secret literal in {path.name}:{line_no}: {line}"
                    )
