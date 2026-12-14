"""The OpenAI adapter's default deploy path must point at the packaged YAML."""

from __future__ import annotations

from pathlib import Path

from nanovllm_omni import __file__ as package_file
from nanovllm_omni.serving.openai_adapter import DEFAULT_CONFIG


def test_default_deploy_config_is_packaged() -> None:
    assert DEFAULT_CONFIG.name == "minimind_omni.yaml"
    assert DEFAULT_CONFIG.is_file()
    assert DEFAULT_CONFIG.parent == Path(package_file).resolve().parent / "deploy"
