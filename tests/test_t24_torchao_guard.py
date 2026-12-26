"""Regression tests for T24 Kaggle LoRA kernel torchao incompatibility guard (F1/F2).

Zero-network, no real torchao, no real pip subprocesses.
"""

from __future__ import annotations

import importlib.util
import logging
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNEL_MAIN = REPO_ROOT / "outputs" / "kaggle" / "securebert2-lora-all-folds" / "main.py"


def _load_kernel_module() -> Any:
    spec = importlib.util.spec_from_file_location("t24_kernel_main_torchao_test", KERNEL_MAIN)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _broken_is_torchao_available() -> bool:
    raise ImportError(
        "Found an incompatible version of torchao. Found version 0.10.0, "
        "but only versions above 0.16.0 are supported"
    )


def _install_stub_peft_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    include_lora_torchao: bool = True,
) -> tuple[types.ModuleType, types.ModuleType | None]:
    peft_pkg = types.ModuleType("peft")
    peft_pkg.__path__ = []  # type: ignore[attr-defined]

    import_utils = types.ModuleType("peft.import_utils")
    import_utils.is_torchao_available = _broken_is_torchao_available  # type: ignore[attr-defined]
    peft_pkg.import_utils = import_utils  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "peft", peft_pkg)
    monkeypatch.setitem(sys.modules, "peft.import_utils", import_utils)

    if include_lora_torchao:
        tuners_pkg = types.ModuleType("peft.tuners")
        tuners_pkg.__path__ = []  # type: ignore[attr-defined]
        lora_pkg = types.ModuleType("peft.tuners.lora")
        lora_pkg.__path__ = []  # type: ignore[attr-defined]
        lora_torchao = types.ModuleType("peft.tuners.lora.torchao")
        lora_torchao.is_torchao_available = _broken_is_torchao_available  # type: ignore[attr-defined]

        peft_pkg.tuners = tuners_pkg  # type: ignore[attr-defined]
        tuners_pkg.lora = lora_pkg  # type: ignore[attr-defined]
        lora_pkg.torchao = lora_torchao  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "peft.tuners", tuners_pkg)
        monkeypatch.setitem(sys.modules, "peft.tuners.lora", lora_pkg)
        monkeypatch.setitem(sys.modules, "peft.tuners.lora.torchao", lora_torchao)
        return import_utils, lora_torchao

    monkeypatch.setitem(sys.modules, "peft.tuners.lora.torchao", None)
    return import_utils, None


def test_disable_torchao_check_pip_uninstall_and_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    k_mod = _load_kernel_module()
    import_utils, lora_torchao = _install_stub_peft_modules(monkeypatch)
    assert lora_torchao is not None

    with pytest.raises(ImportError, match="incompatible version of torchao"):
        import_utils.is_torchao_available()
    with pytest.raises(ImportError, match="incompatible version of torchao"):
        lora_torchao.is_torchao_available()

    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(k_mod.subprocess, "run", _fake_run)

    with caplog.at_level(logging.INFO, logger=k_mod.logger.name):
        method = k_mod.disable_torchao_check(allow_pip_uninstall=True)

    assert calls == [[sys.executable, "-m", "pip", "uninstall", "-y", "torchao"]]
    assert method == "pip_uninstall+monkeypatch"
    assert import_utils.is_torchao_available() is False
    assert lora_torchao.is_torchao_available() is False
    assert "torchao_check_disabled:pip_uninstall+monkeypatch" in caplog.text


def test_disable_torchao_check_tolerates_pip_failure_and_monkeypatches(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    k_mod = _load_kernel_module()
    import_utils, lora_torchao = _install_stub_peft_modules(monkeypatch)
    assert lora_torchao is not None

    def _failing_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise OSError("pip unavailable")

    monkeypatch.setattr(k_mod.subprocess, "run", _failing_run)

    with caplog.at_level(logging.INFO, logger=k_mod.logger.name):
        method = k_mod.disable_torchao_check(allow_pip_uninstall=True)

    assert method == "monkeypatch"
    assert import_utils.is_torchao_available() is False
    assert lora_torchao.is_torchao_available() is False
    assert "torchao_check_disabled:monkeypatch" in caplog.text


def test_disable_torchao_check_tolerates_missing_lora_torchao_submodule(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    k_mod = _load_kernel_module()
    import_utils, _ = _install_stub_peft_modules(monkeypatch, include_lora_torchao=False)

    def _nonzero_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="failed")

    monkeypatch.setattr(k_mod.subprocess, "run", _nonzero_run)

    with caplog.at_level(logging.INFO, logger=k_mod.logger.name):
        method = k_mod.disable_torchao_check(allow_pip_uninstall=True)

    assert method == "monkeypatch"
    assert import_utils.is_torchao_available() is False
    assert "torchao_check_disabled:monkeypatch" in caplog.text


def test_ensure_runtime_dependencies_runs_torchao_guard(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    k_mod = _load_kernel_module()
    import_utils, lora_torchao = _install_stub_peft_modules(monkeypatch)
    assert lora_torchao is not None

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.__version__ = "5.20.2"  # type: ignore[attr-defined]
    fake_transformers.ModernBertForSequenceClassification = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(k_mod.subprocess, "run", _fake_run)

    with caplog.at_level(logging.INFO, logger=k_mod.logger.name):
        k_mod.ensure_runtime_dependencies(allow_pip_install=True)

    assert calls == [[sys.executable, "-m", "pip", "uninstall", "-y", "torchao"]]
    assert import_utils.is_torchao_available() is False
    assert lora_torchao.is_torchao_available() is False
    assert "torchao_check_disabled:pip_uninstall+monkeypatch" in caplog.text
