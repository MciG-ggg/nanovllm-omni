"""Sampler behaviour on inference tensors (NPU exposes the fp32 case)."""

from __future__ import annotations

import torch
from nanovllm.layers.sampler import Sampler


def test_inference_fp32_logits_are_cloned_and_not_mutated():
    with torch.inference_mode():
        logits = torch.randn(2, 16, dtype=torch.float32)
    before = logits.clone()

    token_ids = Sampler()(logits, torch.tensor([0.5, 0.5]))

    assert token_ids.shape == (2,)
    assert torch.equal(logits, before)


def test_inference_bf16_logits_keep_the_cuda_copy_path():
    with torch.inference_mode():
        logits = torch.randn(2, 16, dtype=torch.bfloat16)
    before = logits.clone()

    token_ids = Sampler()(logits, torch.tensor([0.5, 0.5]))

    assert token_ids.shape == (2,)
    assert torch.equal(logits, before)


def test_inference_logits_with_repetition_penalty_do_not_raise():
    with torch.inference_mode():
        logits = torch.randn(2, 16, dtype=torch.float32)
    before = logits.clone()

    token_ids = Sampler()(
        logits,
        torch.tensor([1.0, 1.0]),
        history=torch.tensor([0, 1]),
        repetition_penalty=1.5,
    )

    assert token_ids.shape == (2,)
    assert torch.equal(logits, before)


def test_normal_fp32_logits_keep_the_existing_inplace_semantics():
    logits = torch.randn(2, 16, dtype=torch.float32)
    before = logits.clone()

    Sampler()(logits, torch.tensor([0.5, 0.5]))

    assert not torch.equal(logits, before)
