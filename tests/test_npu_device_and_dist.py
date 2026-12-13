"""NPU device resolution and process-group backend selection (CPU-only).

No NPU, no ``torch_npu``, and no real ``init_process_group`` call: the
tests pin the decision logic that the real card exercises later.
"""

from __future__ import annotations

import sys
import types

import pytest

from nanovllm_omni.backend.device import default_torch_device
from nanovllm_omni.backend.torch_backend import TorchBackend
from nanovllm_omni.engine import stage_runner


@pytest.fixture
def fake_npu(monkeypatch):
    """Make ``torch.npu`` live without installing torch_npu."""
    import torch

    npu = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    return npu


def test_default_device_prefers_cuda_over_npu(monkeypatch, fake_npu):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert default_torch_device() == "cuda"


def test_default_device_falls_back_to_npu(monkeypatch, fake_npu):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert default_torch_device() == "npu"


def test_default_device_is_cpu_without_npu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    mps = getattr(torch.backends, "mps", None)
    if mps is not None:
        monkeypatch.setattr(mps, "is_available", lambda: False)

    assert default_torch_device() == "cpu"


def test_npu_capabilities_disable_graph_only_for_npu():
    npu_caps = TorchBackend(device="npu").capabilities
    cuda_caps = TorchBackend(device="cuda").capabilities

    assert npu_caps.varlen is True
    assert npu_caps.graph is False
    assert cuda_caps.varlen is True
    assert cuda_caps.graph is True


class _FakeRunner:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


def test_npu_stage_runner_forces_eager_and_forwards_device(monkeypatch):
    monkeypatch.setattr(stage_runner, "StageRunner", _FakeRunner)
    config = types.SimpleNamespace(enforce_eager=False)

    runner = TorchBackend(device="npu").make_stage_runner(object, config)

    assert config.enforce_eager is True
    assert runner.kwargs["device"] == "npu"


def test_cuda_stage_runner_keeps_previous_arguments(monkeypatch):
    monkeypatch.setattr(stage_runner, "StageRunner", _FakeRunner)
    config = types.SimpleNamespace(enforce_eager=False)

    runner = TorchBackend(device="cuda").make_stage_runner(object, config)

    assert config.enforce_eager is False
    assert "device" not in runner.kwargs


def _capture_dist_init(monkeypatch, device: str) -> dict:
    import torch.distributed as dist

    calls: dict = {}
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    def fake_init(backend, url, **kwargs):
        calls["backend"] = backend
        calls["url"] = url
        calls["kwargs"] = kwargs

    monkeypatch.setattr(dist, "init_process_group", fake_init)
    monkeypatch.setattr(stage_runner, "_dist_device", lambda: device)
    monkeypatch.setattr(stage_runner, "_DIST_PATCHED", False)
    return calls


@pytest.mark.parametrize(
    ("device", "backend"),
    [("cuda", "nccl"), ("npu", "hccl"), ("cpu", "gloo"), ("mps", "gloo")],
)
def test_ensure_dist_picks_the_device_backend(monkeypatch, device, backend):
    calls = _capture_dist_init(monkeypatch, device)

    stage_runner._ensure_dist()

    assert calls["backend"] == backend
    assert calls["url"] == "tcp://localhost:2333"
    assert calls["kwargs"] == {"world_size": 1, "rank": 0}


def test_ensure_dist_honors_the_rendezvous_override(monkeypatch):
    monkeypatch.setenv("NANOVLLM_RENDEZVOUS_URL", "tcp://127.0.0.1:2444")
    calls = _capture_dist_init(monkeypatch, "cuda")

    stage_runner._ensure_dist()

    assert calls["url"] == "tcp://127.0.0.1:2444"


def test_the_fork_uses_the_same_helper(monkeypatch):
    from nanovllm.utils import dist_env

    assert dist_env.dist_backend_for_device("cuda") == "nccl"
    assert dist_env.dist_backend_for_device("npu") == "hccl"
    assert dist_env.dist_backend_for_device("cpu") == "gloo"
    monkeypatch.setenv("NANOVLLM_RENDEZVOUS_URL", "tcp://127.0.0.1:2555")
    assert dist_env.rendezvous_url() == "tcp://127.0.0.1:2555"
