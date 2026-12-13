"""Greedy requests in SmolVLMStage must not touch the RNG."""

from __future__ import annotations

import pytest
import torch

from nanovllm_omni.models.smolvlm.stage import _next_token_ids


def _unexpected(*args, **kwargs):
    raise AssertionError("sampler must not run for a greedy request")


def test_greedy_tie_is_deterministic() -> None:
    """bf16 can round two logits to an exact tie; argmax must stay fixed."""
    logits = torch.tensor([[0.0, 5.0, 5.0, -1.0]])
    temperatures = torch.tensor([1e-5])
    tokens = {int(_next_token_ids(logits, temperatures, 0.0, _unexpected)) for _ in range(50)}
    assert tokens == {1}


def test_temperature_at_the_fork_floor_is_greedy() -> None:
    logits = torch.tensor([[1.0, 2.0, -3.0]])
    temperatures = torch.tensor([1e-5])
    token = _next_token_ids(logits, temperatures, 1e-10, _unexpected)
    assert int(token) == 1


def test_positive_temperature_still_samples() -> None:
    """The old 1e-5 proxy must not be treated as greedy."""
    logits = torch.tensor([[0.0, 5.0, 5.0]])
    calls = []

    def fake_sample(logits, temperatures):
        calls.append(1)
        return torch.tensor([2])

    token = _next_token_ids(logits, torch.tensor([1e-5]), 1e-5, fake_sample)
    assert int(token) == 2
    assert calls == [1]


def test_greedy_accepts_mlx_arrays() -> None:
    """The MLX track shares __call__ but uses ``axis`` for reductions."""
    mx = pytest.importorskip("mlx.core")
    logits = mx.array([[0.0, 5.0, 5.0]])
    token = _next_token_ids(logits, mx.array([1e-5]), 0.0, _unexpected)
    assert int(token[0]) == 1
