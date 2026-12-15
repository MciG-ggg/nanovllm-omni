"""Production AR samplers: greedy must not touch the RNG; top_p must apply."""

from __future__ import annotations

import pytest
import torch

from nanovllm_omni.backend.sampling import (
    _sample_mlx_default,
    _sample_torch_default,
)
from nanovllm_omni.engine.ar_stage import ARRequest, _ARSeqState


class _Seq:
    """Hashable stand-in for a fork ``Sequence``."""


def _request(temperature: float, top_p: float = 1.0) -> ARRequest:
    return ARRequest(token_ids=[1], max_tokens=1, temperature=temperature, top_p=top_p)


def _state(temperature: float, top_p: float = 1.0) -> tuple[object, dict[object, _ARSeqState]]:
    sequence = _Seq()
    return sequence, {sequence: _ARSeqState(request=_request(temperature, top_p))}


def _unexpected(*args, **kwargs):
    raise AssertionError("multinomial must not run for a greedy request")


def test_greedy_tie_is_deterministic(monkeypatch) -> None:
    """bf16 can round two logits to an exact tie; argmax must stay fixed."""
    sequence, states = _state(0.0)
    monkeypatch.setattr(torch, "multinomial", _unexpected)
    logits = torch.tensor([[0.0, 5.0, 5.0, -1.0]])
    temperatures = torch.tensor([1e-5])
    tokens = {
        int(_sample_torch_default([sequence], states, logits, temperatures)[0]) for _ in range(50)
    }
    assert tokens == {1}


def test_temperature_at_the_fork_floor_is_greedy(monkeypatch) -> None:
    sequence, states = _state(1e-10)
    monkeypatch.setattr(torch, "multinomial", _unexpected)
    logits = torch.tensor([[1.0, 2.0, -3.0]])
    token = _sample_torch_default([sequence], states, logits, torch.tensor([1e-5]))
    assert int(token[0]) == 1


def test_positive_temperature_still_samples(monkeypatch) -> None:
    """The old 1e-5 proxy must not be treated as greedy."""
    sequence, states = _state(1.0)
    calls = []

    def fake_multinomial(probs, *args, **kwargs):
        calls.append(probs)
        return torch.tensor([2])

    monkeypatch.setattr(torch, "multinomial", fake_multinomial)
    logits = torch.tensor([[0.0, 5.0, 5.0]])
    token = _sample_torch_default([sequence], states, logits, torch.tensor([1.0]))
    assert int(token[0]) == 2
    assert calls


def test_top_p_filters_low_probability_tokens(monkeypatch) -> None:
    sequence, states = _state(1.0, top_p=0.5)
    captured = {}

    def fake_multinomial(probs, *args, **kwargs):
        captured["probs"] = probs.clone()
        return torch.tensor([1])

    monkeypatch.setattr(torch, "multinomial", fake_multinomial)
    logits = torch.tensor([[0.0, 10.0, 0.0]])
    token = _sample_torch_default([sequence], states, logits, torch.tensor([1.0]))
    assert int(token[0]) == 1
    assert float(captured["probs"][2]) == 0.0


def test_greedy_accepts_mlx_arrays() -> None:
    mx = pytest.importorskip("mlx.core")
    sequence, states = _state(0.0)
    logits = mx.array([[0.0, 5.0, 5.0]])
    temperatures = mx.array([1e-5], dtype=mx.float32)
    tokens = {
        int(_sample_mlx_default(mx, [sequence], states, logits, temperatures)[0]) for _ in range(50)
    }
    assert tokens == {1}


def test_positive_temperature_still_samples_mlx(monkeypatch) -> None:
    mx = pytest.importorskip("mlx.core")
    sequence, states = _state(1.0)
    calls = []

    def fake_categorical(scaled, axis=-1, key=None):
        calls.append(scaled)
        return mx.array([2])

    monkeypatch.setattr(mx.random, "categorical", fake_categorical)
    logits = mx.array([[0.0, 5.0, 5.0]])
    token = _sample_mlx_default(mx, [sequence], states, logits, mx.array([1.0]))
    assert int(token[0]) == 2
    assert calls


def test_top_p_filters_low_probability_tokens_mlx(monkeypatch) -> None:
    mx = pytest.importorskip("mlx.core")
    sequence, states = _state(1.0, top_p=0.5)
    captured = {}

    def fake_categorical(scaled, axis=-1, key=None):
        captured["scaled"] = scaled
        return mx.array([1])

    monkeypatch.setattr(mx.random, "categorical", fake_categorical)
    logits = mx.array([[0.0, 10.0, 0.0]])
    token = _sample_mlx_default(mx, [sequence], states, logits, mx.array([1.0]))
    assert int(token[0]) == 1
    assert float(captured["scaled"][2].item()) == float("-inf")


def test_smolvlm_prepare_ar_request_forwards_top_p() -> None:
    from types import SimpleNamespace

    from nanovllm_omni.config.params import SamplingParams
    from nanovllm_omni.models.smolvlm.stage import SmolVLMStage

    class _Vlm:
        def encode(self, prompt, images):
            return torch.tensor([[1, 2, 3]]), None

    fake = SimpleNamespace(
        vlm=_Vlm(),
        processor=SimpleNamespace(batch_decode=lambda *args, **kwargs: [""]),
        _build_merged_embeddings=lambda input_ids, pixel_values: None,
    )
    request = SmolVLMStage.prepare_ar_request(
        fake, "hi", SamplingParams(temperature=0.0, top_p=0.85)
    )
    assert request.top_p == 0.85
