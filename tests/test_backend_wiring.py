"""Backend registry and stage-wiring contracts (no GPU / triton needed).

The registry must stay importable without either array framework: the
torch backend pulls in the fork's triton kernels and the MLX backend
pulls in ``mlx``, so both load inside their own module's methods.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from nanovllm_omni.backend import StageRunner as StageRunnerProtocol
from nanovllm_omni.backend import available_backends, get_backend

REPO = Path(__file__).resolve().parents[1]


def test_registry_lists_both_backends() -> None:
    assert {"torch", "mlx"} <= set(available_backends())


def test_torch_capabilities() -> None:
    caps = get_backend("torch").capabilities

    assert caps.dense_kv is False


def test_mlx_capabilities() -> None:
    caps = get_backend("mlx").capabilities

    assert caps.dense_kv is True


def test_unknown_backend_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend("does-not-exist")


def test_default_backend_is_torch() -> None:
    assert get_backend().name == "torch"


def test_registry_import_does_not_load_a_framework() -> None:
    code = (
        "import sys\n"
        "import nanovllm_omni.backend\n"
        "print('torch' in sys.modules, 'mlx' in sys.modules)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO,
    )

    assert result.stdout.split() == ["False", "False"]


def test_mlx_vlm_is_not_a_registered_backend() -> None:
    """SmolVLM reuses the MLX hardware backend; the pseudo-backend is gone."""
    code = (
        "from nanovllm_omni.backend import available_backends\n"
        "assert 'mlx-vlm' not in available_backends(), available_backends()\n"
        "from nanovllm_omni.config.params import OmniEngineArgs\n"
        "try:\n"
        "    OmniEngineArgs('smolvlm', backend='mlx-vlm')\n"
        "except ValueError as exc:\n"
        "    assert \"use 'mlx'\" in str(exc), exc\n"
        "else:\n"
        "    raise SystemExit('expected ValueError')\n"
    )

    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO)


def test_engine_stage_runner_satisfies_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model_runner = mock.MagicMock(name="ModelRunner")
    monkeypatch.setitem(
        sys.modules,
        "nanovllm.engine.model_runner",
        mock.MagicMock(ModelRunner=fake_model_runner),
    )
    monkeypatch.setitem(
        sys.modules,
        "nanovllm.layers.sampler",
        mock.MagicMock(Sampler=mock.MagicMock()),
    )

    from nanovllm_omni.engine.stage_runner import StageRunner

    runner = StageRunner(model_class=object, config=object())

    assert isinstance(runner, StageRunnerProtocol)


def test_stage_runner_protocol_is_structural() -> None:
    required = {
        "set_context",
        "reset_context",
        "prepare_prefill",
        "prepare_decode",
        "prepare_sample",
        "forward",
        "sample",
    }
    assert required <= set(dir(StageRunnerProtocol))
    assert "model" in dir(StageRunnerProtocol)
    assert "config" in StageRunnerProtocol.__annotations__
    assert "model_runner" not in dir(StageRunnerProtocol)


def test_decode_minimind_passes_the_vendor_sampler_per_call() -> None:
    source = (REPO / "nanovllm_omni/models/minimind_omni/stage_runner.py").read_text(
        encoding="utf-8"
    )

    assert "sampler=_sampler_with_rp" in source
    assert ".sampler =" not in source
