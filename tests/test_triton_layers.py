"""Triton + PyTorch fallback layer tests for RMSNorm, SiluAndMul, and RotaryEmbedding."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as functional  # noqa: E402
from nanovllm.layers import layernorm  # noqa: E402
from nanovllm.layers.activation import SiluAndMul  # noqa: E402
from nanovllm.layers.layernorm import RMSNorm  # noqa: E402
from nanovllm.layers.rotary_embedding import RotaryEmbedding  # noqa: E402

FORK_ROOT = Path(__file__).resolve().parents[1] / "third_party/nano-vllm/nanovllm"
DTYPES = (torch.float32, torch.float16, torch.bfloat16)
TOLERANCES = {
    torch.float32: (1e-5, 1e-5),
    torch.float16: (1e-2, 1e-2),
    torch.bfloat16: (2e-2, 2e-2),
}


def _devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available() and layernorm._HAS_TRITON:
        devices.append("cuda")
    return devices


def test_model_forward_layers_have_no_torch_compile_or_dynamo_patch() -> None:
    for rel in (
        "layers/layernorm.py",
        "layers/activation.py",
        "layers/rotary_embedding.py",
    ):
        src = (FORK_ROOT / rel).read_text(encoding="utf-8")
        assert "@torch.compile" not in src, f"unexpected @torch.compile in {rel}"
    runner_src = (FORK_ROOT / "engine/model_runner.py").read_text(encoding="utf-8")
    assert "cache_size_limit" not in runner_src


def test_layers_import_cleanly_without_triton() -> None:
    code = (
        "import builtins\n"
        "real_import = builtins.__import__\n"
        "def block_triton(name, *args, **kwargs):\n"
        "    if name == 'triton' or name.startswith('triton.'):\n"
        "        raise ImportError('no triton')\n"
        "    return real_import(name, *args, **kwargs)\n"
        "builtins.__import__ = block_triton\n"
        "from nanovllm.layers import layernorm, activation, rotary_embedding\n"
        "print(layernorm._HAS_TRITON, activation._HAS_TRITON, rotary_embedding._HAS_TRITON)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False False False"


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("hidden_size", (576, 768))
@pytest.mark.parametrize("bs", (1, 2, 4, 8, 64))
def test_rms_norm_values_and_non_mutation(
    device: str, dtype: torch.dtype, hidden_size: int, bs: int
) -> None:
    torch.manual_seed(0)
    norm = RMSNorm(hidden_size, eps=1e-5).to(device=device, dtype=dtype)
    norm.weight.data.copy_(torch.randn(hidden_size, device=device, dtype=dtype))
    x = torch.randn(bs, hidden_size, device=device, dtype=dtype)
    x_before = x.clone()

    out = norm.rms_forward(x)
    ref = norm._rms_forward_torch(x_before)

    rtol, atol = TOLERANCES[dtype]
    assert out.shape == x.shape
    assert out.dtype == dtype
    assert torch.equal(x, x_before)
    assert out.data_ptr() != x.data_ptr()
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("hidden_size", (576, 768))
@pytest.mark.parametrize("bs", (1, 2, 4, 8, 64))
def test_add_rms_norm_values_and_no_aliasing(
    device: str, dtype: torch.dtype, hidden_size: int, bs: int
) -> None:
    torch.manual_seed(1)
    norm = RMSNorm(hidden_size, eps=1e-5).to(device=device, dtype=dtype)
    norm.weight.data.copy_(torch.randn(hidden_size, device=device, dtype=dtype))
    x = torch.randn(bs, hidden_size, device=device, dtype=dtype)
    residual = torch.randn(bs, hidden_size, device=device, dtype=dtype)
    x_before = x.clone()
    res_before = residual.clone()

    out, res_out = norm.add_rms_forward(x, residual)
    ref_out, ref_res = norm._add_rms_forward_torch(x_before, res_before)

    rtol, atol = TOLERANCES[dtype]
    assert out.shape == x.shape and res_out.shape == x.shape
    assert torch.equal(x, x_before)
    assert torch.equal(residual, res_before)
    assert out.data_ptr() != res_out.data_ptr()
    assert res_out.data_ptr() != x.data_ptr()
    assert res_out.data_ptr() != residual.data_ptr()
    torch.testing.assert_close(res_out, ref_res, rtol=rtol, atol=atol)
    torch.testing.assert_close(out, ref_out, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
def test_rms_norm_handles_3d_and_non_contiguous_inputs(device: str, dtype: torch.dtype) -> None:
    torch.manual_seed(2)
    hidden_size = 576
    norm = RMSNorm(hidden_size, eps=1e-6).to(device=device, dtype=dtype)
    norm.weight.data.copy_(torch.randn(hidden_size, device=device, dtype=dtype))
    raw = torch.randn(2, 6, hidden_size, device=device, dtype=dtype)
    x_3d = raw[:, ::2, :]
    res_3d = torch.randn_like(raw)[:, ::2, :]

    out_rms = norm(x_3d)
    out_add, res_add = norm(x_3d, res_3d)
    ref_rms = norm._rms_forward_torch(x_3d)
    ref_add, ref_res = norm._add_rms_forward_torch(x_3d, res_3d)

    rtol, atol = TOLERANCES[dtype]
    assert out_rms.shape == (2, 3, hidden_size)
    assert out_add.shape == (2, 3, hidden_size)
    torch.testing.assert_close(out_rms, ref_rms, rtol=rtol, atol=atol)
    torch.testing.assert_close(out_add, ref_add, rtol=rtol, atol=atol)
    torch.testing.assert_close(res_add, ref_res, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", ((1, 3072), (8, 3072), (2, 3, 1536)))
def test_silu_and_mul_matches_reference(
    device: str, dtype: torch.dtype, shape: tuple[int, ...]
) -> None:
    torch.manual_seed(3)
    act = SiluAndMul()
    x = torch.randn(*shape, device=device, dtype=dtype)
    a, b = x.chunk(2, -1)

    out = act(x)
    ref = functional.silu(a) * b

    rtol, atol = TOLERANCES[dtype]
    assert out.shape == (*shape[:-1], shape[-1] // 2)
    assert out.dtype == dtype
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim,num_q,num_k", ((64, 9, 3), (96, 8, 4)))
def test_rotary_embedding_matches_reference_on_strided_qkv_views(
    device: str, dtype: torch.dtype, head_dim: int, num_q: int, num_k: int
) -> None:
    torch.manual_seed(4)
    num_tokens = 12
    rope = RotaryEmbedding(head_dim, head_dim, max_position_embeddings=64, base=100000.0).to(
        device=device
    )
    q_size = num_q * head_dim
    kv_size = num_k * head_dim
    qkv = torch.randn(num_tokens, q_size + 2 * kv_size, device=device, dtype=dtype)
    q, k, _ = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = q.view(num_tokens, num_q, head_dim)
    k = k.view(num_tokens, num_k, head_dim)
    q_before, k_before = q.clone(), k.clone()
    positions = torch.arange(num_tokens, device=device, dtype=torch.int64)

    out_q, out_k = rope(positions, q, k)
    ref_q, ref_k = rope._forward_torch(positions, q_before, k_before)

    rtol, atol = TOLERANCES[dtype]
    assert torch.equal(q, q_before)
    assert torch.equal(k, k_before)
    assert out_q.data_ptr() != q.data_ptr()
    assert out_k.data_ptr() != k.data_ptr()
    torch.testing.assert_close(out_q, ref_q, rtol=rtol, atol=atol)
    torch.testing.assert_close(out_k, ref_k, rtol=rtol, atol=atol)
