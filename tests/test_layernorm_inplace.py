"""RMSNorm must not mutate or alias its caller's tensors (all dtypes)."""

from __future__ import annotations

import pytest
import torch
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import apply_rotary_emb

DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rms_forward_does_not_mutate_input(dtype):
    norm = RMSNorm(8, eps=1e-5)
    x = torch.randn(4, 8, dtype=dtype)
    before = x.clone()

    out = norm(x)

    assert out.dtype == dtype
    assert torch.equal(x, before)


@pytest.mark.parametrize("dtype", DTYPES)
def test_add_rms_does_not_mutate_or_alias(dtype):
    norm = RMSNorm(8, eps=1e-5)
    x = torch.randn(4, 8, dtype=dtype)
    residual = torch.randn(4, 8, dtype=dtype)
    x_before = x.clone()
    residual_before = residual.clone()

    out, new_residual = norm(x, residual)

    assert torch.equal(x, x_before)
    assert torch.equal(residual, residual_before)
    assert torch.equal(new_residual, (x_before.float() + residual_before.float()).to(dtype))
    assert out.data_ptr() != new_residual.data_ptr()
    assert new_residual.data_ptr() != x.data_ptr()


@pytest.mark.parametrize("dtype", DTYPES)
def test_add_rms_with_aliased_residual_does_not_mutate(dtype):
    norm = RMSNorm(8, eps=1e-5)
    x = torch.randn(4, 8, dtype=dtype)
    before = x.clone()

    out, new_residual = norm(x, x)

    assert torch.equal(x, before)
    assert out.data_ptr() != new_residual.data_ptr()


@pytest.mark.parametrize("dtype", DTYPES)
def test_rotary_embedding_does_not_mutate_input(dtype):
    x = torch.randn(3, 2, 8, dtype=dtype)
    cos = torch.randn(3, 1, 4, dtype=dtype)
    sin = torch.randn(3, 1, 4, dtype=dtype)
    before = x.clone()

    apply_rotary_emb(x, cos, sin)

    assert torch.equal(x, before)
