"""Production AR samplers: greedy is deterministic and never touches the RNG."""

from __future__ import annotations

import pytest
import torch

from nanovllm_omni.backend.sampling import MlxSampler, TorchSampler
from nanovllm_omni.engine.sampling import SamplingSpec


class _Seq:
    """Minimal sequence stand-in carrying the history the sampler reads."""

    def __init__(self, token_ids: list[int] | None = None) -> None:
        self.token_ids = list(token_ids or [])


def _unexpected(*args, **kwargs):
    raise AssertionError("multinomial must not run for a greedy request")


def test_greedy_tie_is_deterministic(monkeypatch) -> None:
    """bf16 can round two logits to an exact tie; argmax must stay fixed."""
    sequence = _Seq()
    sampler = TorchSampler()
    sampler.track(sequence, SamplingSpec(temperature=0.0))
    monkeypatch.setattr(torch, "multinomial", _unexpected)
    logits = torch.tensor([[0.0, 5.0, 5.0, -1.0]])
    tokens = {int(sampler.sample(logits, [sequence])[0]) for _ in range(50)}
    assert tokens == {1}
    assert len(sampler._rng) == 0


@pytest.mark.parametrize("temperature", [0.0, 1e-10])
def test_temperature_at_the_greedy_floor_uses_argmax(temperature, monkeypatch) -> None:
    sequence = _Seq()
    sampler = TorchSampler()
    sampler.track(sequence, SamplingSpec(temperature=temperature))
    monkeypatch.setattr(torch, "multinomial", _unexpected)
    logits = torch.tensor([[1.0, 2.0, -3.0]])
    token = sampler.sample(logits, [sequence])
    assert int(token[0]) == 1
    assert len(sampler._rng) == 0


@pytest.mark.parametrize("temperature", [1.0, 1e-5])
def test_positive_temperature_still_samples(temperature, monkeypatch) -> None:
    """The old 1e-5 proxy must not be treated as greedy."""
    sequence = _Seq()
    sampler = TorchSampler()
    sampler.track(sequence, SamplingSpec(temperature=temperature))
    calls = []

    def fake_multinomial(probs, *args, **kwargs):
        calls.append(probs)
        return torch.tensor([2])

    monkeypatch.setattr(torch, "multinomial", fake_multinomial)
    logits = torch.tensor([[0.0, 5.0, 5.0]])
    token = sampler.sample(logits, [sequence])
    assert int(token[0]) == 2
    assert calls


def test_greedy_applies_repetition_penalty_without_rng(monkeypatch) -> None:
    sequence = _Seq([0])
    sampler = TorchSampler()
    sampler.track(sequence, SamplingSpec(temperature=0.0, repetition_penalty=2.0))
    monkeypatch.setattr(torch, "multinomial", _unexpected)
    logits = torch.tensor([[10.0, 9.0, 0.0]])
    token = sampler.sample(logits, [sequence])
    assert int(token[0]) == 1
    assert len(sampler._rng) == 0


def test_top_p_filters_low_probability_tokens(monkeypatch) -> None:
    sequence = _Seq()
    sampler = TorchSampler()
    sampler.track(sequence, SamplingSpec(temperature=1.0, top_p=0.5))
    captured = {}

    def fake_multinomial(probs, *args, **kwargs):
        captured["probs"] = probs.clone()
        return torch.tensor([1])

    monkeypatch.setattr(torch, "multinomial", fake_multinomial)
    logits = torch.tensor([[0.0, 10.0, 0.0]])
    token = sampler.sample(logits, [sequence])
    assert int(token[0]) == 1
    assert float(captured["probs"][2]) == 0.0


def test_greedy_accepts_mlx_arrays(monkeypatch) -> None:
    mx = pytest.importorskip("mlx.core")
    sequence = _Seq()
    sampler = MlxSampler()
    sampler.track(sequence, SamplingSpec(temperature=0.0))

    def fail_categorical(*args, **kwargs):
        raise AssertionError("categorical must not run for a greedy request")

    monkeypatch.setattr(mx.random, "categorical", fail_categorical)
    logits = mx.array([[0.0, 5.0, 5.0]])
    tokens = {int(sampler.sample(logits, [sequence])[0]) for _ in range(50)}
    assert tokens == {1}
    assert len(sampler._keys) == 0


def test_positive_temperature_still_samples_mlx(monkeypatch) -> None:
    mx = pytest.importorskip("mlx.core")
    sequence = _Seq()
    sampler = MlxSampler()
    sampler.track(sequence, SamplingSpec(temperature=1.0))
    calls = []

    def fake_categorical(scaled, axis=-1, key=None):
        calls.append(scaled)
        return mx.array(2)

    monkeypatch.setattr(mx.random, "categorical", fake_categorical)
    logits = mx.array([[0.0, 5.0, 5.0]])
    token = sampler.sample(logits, [sequence])
    assert int(token[0]) == 2
    assert calls


def test_top_p_filters_low_probability_tokens_mlx(monkeypatch) -> None:
    mx = pytest.importorskip("mlx.core")
    sequence = _Seq()
    sampler = MlxSampler()
    sampler.track(sequence, SamplingSpec(temperature=1.0, top_p=0.5))
    captured = {}

    def fake_categorical(scaled, axis=-1, key=None):
        captured["scaled"] = scaled
        return mx.array(1)

    monkeypatch.setattr(mx.random, "categorical", fake_categorical)
    logits = mx.array([[0.0, 10.0, 0.0]])
    token = sampler.sample(logits, [sequence])
    assert int(token[0]) == 1
    assert float(captured["scaled"][2].item()) == float("-inf")


def test_smolvlm_prepare_ar_request_forwards_top_p_and_top_k() -> None:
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
        fake, "hi", SamplingParams(temperature=0.0, top_p=0.85, top_k=50)
    )
    assert request.top_p == 0.85
    assert request.top_k == 50
