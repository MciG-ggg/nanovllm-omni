"""NPU device resolution and process-group backend selection (CPU-only).

No NPU, no ``torch_npu``, and no real ``init_process_group`` call: the
tests pin the decision logic that the real card exercises later.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from nanovllm_omni.backend import torch_runner as stage_runner
from nanovllm_omni.backend.device import default_torch_device, disable_dynamo_for_device
from nanovllm_omni.backend.torch_backend import TorchBackend

REPO = Path(__file__).resolve().parents[1]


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


def test_default_device_mps_follows_include_mps_flag(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    mps = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setattr(torch.backends, "mps", mps, raising=False)

    assert default_torch_device(include_mps=False) == "cpu"
    assert default_torch_device(include_mps=True) == "mps"


def test_disable_dynamo_only_applies_to_npu():
    import torch

    with torch._dynamo.config.patch(disable=False):
        disable_dynamo_for_device("cuda")
        assert torch._dynamo.config.disable is False

        disable_dynamo_for_device("npu")
        assert torch._dynamo.config.disable is True


def test_npu_dynamo_disable_skips_the_compile_backend():
    import torch

    with torch._dynamo.config.patch(disable=False):
        disable_dynamo_for_device("npu")

        def exploding_backend(gm, example_inputs):
            raise AssertionError("inductor ran despite dynamo being disabled")

        @torch.compile(backend=exploding_backend)
        def add_one(x):
            return x + 1

        assert add_one(torch.tensor(1)).item() == 2


class _FakeRunner:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


def test_npu_stage_runner_forces_eager_and_forwards_device(monkeypatch, fake_npu):
    import torch

    monkeypatch.setattr(stage_runner, "StageRunner", _FakeRunner)
    monkeypatch.setattr(stage_runner, "_ensure_dist", lambda: None)
    config = types.SimpleNamespace(
        enforce_eager=False,
        max_num_seqs=1,
        max_model_len=256,
        kvcache_block_size=256,
    )

    with torch._dynamo.config.patch(disable=False):
        backend = TorchBackend(device="npu")
        backend.prepare_stage(config)
        runner = backend.make_stage_runner(object, config)

        assert backend.dtype == "bfloat16"
        assert config.enforce_eager is True
        assert runner.kwargs["device"] == "npu"
        assert torch._dynamo.config.disable is True


def test_cuda_stage_runner_keeps_previous_arguments(monkeypatch):
    monkeypatch.setattr(stage_runner, "_ensure_dist", lambda: None)
    monkeypatch.setattr(stage_runner, "StageRunner", _FakeRunner)
    config = types.SimpleNamespace(enforce_eager=False)

    runner = TorchBackend(device="cuda").make_stage_runner(object, config)

    assert config.enforce_eager is False
    assert "device" not in runner.kwargs


def test_torch_npu_delegates_every_protocol_method_to_ascend(monkeypatch, fake_npu):
    import functools

    import torch

    from nanovllm_omni.backend import ascend_backend

    monkeypatch.setattr(stage_runner, "_ensure_dist", lambda: None)
    monkeypatch.setattr(stage_runner, "StageRunner", _FakeRunner)

    def fake_config(*args, **kwargs):
        return types.SimpleNamespace(
            max_model_len=4096,
            kvcache_block_size=256,
            max_num_seqs=4,
            num_blocks=None,
            enforce_eager=False,
        )

    monkeypatch.setattr(stage_runner, "get_stage_config", fake_config)
    torch_npu = TorchBackend(device="npu", dtype="bfloat16")
    ascend = ascend_backend.AscendBackend(dtype="bfloat16")

    assert torch_npu.make_config("m").num_blocks == ascend.make_config("m").num_blocks

    torch_cfg = fake_config()
    ascend_cfg = fake_config()
    with torch._dynamo.config.patch(disable=False):
        torch_npu.prepare_stage(torch_cfg)
        assert torch._dynamo.config.disable is True
    with torch._dynamo.config.patch(disable=False):
        ascend.prepare_stage(ascend_cfg)
        assert torch._dynamo.config.disable is True
    assert torch_cfg.enforce_eager is ascend_cfg.enforce_eager is True

    with torch._dynamo.config.patch(disable=False):
        torch_runner = torch_npu.make_stage_runner(object, torch_cfg)
        ascend_runner = ascend.make_stage_runner(object, ascend_cfg)
    assert torch_runner.kwargs["device"] == ascend_runner.kwargs["device"] == "npu"
    torch_bound = torch_runner.kwargs["model_class"]
    ascend_bound = ascend_runner.kwargs["model_class"]
    assert isinstance(torch_bound, functools.partial)
    assert isinstance(ascend_bound, functools.partial)
    assert (
        torch_bound.keywords["attention_cls"].keywords
        == ascend_bound.keywords["attention_cls"].keywords
    )

    torch_exec = torch_npu.make_ar_execution(torch_runner)
    ascend_exec = ascend.make_ar_execution(ascend_runner)
    assert type(torch_exec) is type(ascend_exec)
    assert torch_exec.scheduler_mixed_batch is ascend_exec.scheduler_mixed_batch is False


def test_npu_make_config_derives_num_blocks(monkeypatch):
    fake = types.SimpleNamespace(
        max_model_len=4096,
        kvcache_block_size=256,
        max_num_seqs=4,
        num_blocks=None,
    )
    monkeypatch.setattr(stage_runner, "get_stage_config", lambda *a, **k: fake)

    config = TorchBackend(device="npu").make_config("model")

    assert config.num_blocks == (4096 // 256) * 4


def test_cuda_make_config_keeps_automatic_sizing(monkeypatch):
    fake = types.SimpleNamespace(
        max_model_len=4096,
        kvcache_block_size=256,
        max_num_seqs=4,
        num_blocks=None,
    )
    monkeypatch.setattr(stage_runner, "get_stage_config", lambda *a, **k: fake)

    config = TorchBackend(device="cuda").make_config("model")

    assert config.num_blocks is None


def test_ascend_stage_runner_disables_dynamo(monkeypatch):
    import torch

    from nanovllm_omni.backend import ascend_backend

    monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    monkeypatch.setattr(stage_runner, "StageRunner", _FakeRunner)
    monkeypatch.setattr(stage_runner, "_ensure_dist", lambda: None)
    config = types.SimpleNamespace(
        max_num_seqs=1,
        max_model_len=256,
        kvcache_block_size=256,
        enforce_eager=False,
    )

    with torch._dynamo.config.patch(disable=False):
        backend = ascend_backend.AscendBackend()
        backend.prepare_stage(config)
        runner = backend.make_stage_runner(object, config)

        assert torch._dynamo.config.disable is True
        assert config.enforce_eager is True
        assert runner.kwargs["device"] == "npu"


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


def test_end2end_example_exposes_a_backend_switch():
    import subprocess

    result = subprocess.run(
        [sys.executable, "examples/offline_inference/minimind_o/end2end.py", "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "--backend" in result.stdout
