"""Unified sampler semantics: top-k, isolation, RNG release, and Talker codes."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nanovllm_omni.backend.sampling import (
    MlxSampler,
    TorchSampler,
    filter_logits,
    filter_logits_mlx,
    filter_logits_torch,
    mlx_stable_descending,
)
from nanovllm_omni.engine.sampling import SamplingSpec
from nanovllm_omni.models.minimind_omni.talker_recipe import (
    AUDIO_PAD_TOKEN,
)
from nanovllm_omni.models.minimind_omni.talker_sampling import (
    sample_audio_code_mlx,
    sample_audio_code_torch,
)
from nanovllm_omni.models.minimind_omni.talker_stage import TalkerStage


class _Seq:
    def __init__(self, token_ids: list[int] | None = None) -> None:
        self.token_ids = list(token_ids or [])


def _unexpected(*args, **kwargs):
    raise AssertionError("greedy must not draw from the RNG")


@pytest.mark.parametrize("top_k", [-1, 0, 1, 4, 8, 100])
def test_top_k_boundaries_across_tracks(top_k: int) -> None:
    logits = np.array([0.1, 0.9, 0.9, 0.2, -1.0, 0.3, 0.4, 0.5], dtype=np.float32)
    kwargs = {
        "temperature": 1.0,
        "repetition_penalty": 1.0,
        "top_p": 1.0,
        "top_k": top_k,
    }
    outputs = [np.array(filter_logits(logits, [], **kwargs))]
    outputs.append(filter_logits_torch(torch.tensor(logits), [], **kwargs).numpy())
    mx = pytest.importorskip("mlx.core")
    outputs.append(np.array(filter_logits_mlx(mx.array(logits), [], **kwargs)))

    for actual in outputs:
        finite = np.isfinite(actual)
        if top_k <= 0 or top_k >= logits.size:
            assert int(finite.sum()) == logits.size
        else:
            assert int(finite.sum()) == top_k
            if top_k == 1:
                assert bool(finite[1])


def test_deploy_top_k_top_p_penalty_has_no_cross_track_flips() -> None:
    mx = pytest.importorskip("mlx.core")
    rng = np.random.default_rng(0)
    logits = rng.standard_normal(49280).astype(np.float32) * np.float32(8)
    token_ids = [3, 7, 11, 60, 0]
    kwargs = {
        "temperature": 0.7,
        "repetition_penalty": 1.05,
        "top_p": 0.85,
        "top_k": 50,
    }

    torch_out = filter_logits_torch(torch.tensor(logits), token_ids, **kwargs).numpy()
    mlx_out = np.array(filter_logits_mlx(mx.array(logits), token_ids, **kwargs))

    assert int(np.sum(np.isneginf(torch_out) ^ np.isneginf(mlx_out))) == 0
    finite = np.isfinite(torch_out) & np.isfinite(mlx_out)
    assert np.array_equal(torch_out[finite], mlx_out[finite])
    assert 1 <= int(np.isfinite(torch_out).sum()) <= 50


def test_torch_sampler_batch_isolation_and_rng_release() -> None:
    row = torch.tensor([0.1, -0.2, 0.5, 0.0, 0.3, -0.5, 0.2, 0.9])
    solo_seq = _Seq()
    solo = TorchSampler()
    solo.track(solo_seq, SamplingSpec(temperature=1.0, seed=123))
    expected = []
    for _ in range(6):
        token = int(solo.sample(row.unsqueeze(0), [solo_seq])[0])
        expected.append(token)
        solo_seq.token_ids.append(token)

    seq_a = _Seq()
    seq_b = _Seq()
    mixed = TorchSampler()
    mixed.track(seq_a, SamplingSpec(temperature=1.0, seed=123))
    mixed.track(seq_b, SamplingSpec(temperature=1.0, seed=999))
    actual = []
    for _ in range(6):
        logits = torch.stack([row, row])
        tokens = mixed.sample(logits, [seq_a, seq_b])
        actual.append(int(tokens[0]))
        seq_a.token_ids.append(int(tokens[0]))
        seq_b.token_ids.append(int(tokens[1]))

    assert actual == expected
    mixed.release(seq_a)
    mixed.release(seq_b)
    assert len(mixed) == 0
    assert mixed._rng == {}


def test_mlx_sampler_batch_isolation_and_rng_release() -> None:
    mx = pytest.importorskip("mlx.core")
    row = mx.array([0.1, -0.2, 0.5, 0.0, 0.3, -0.5, 0.2, 0.9])
    solo_seq = _Seq()
    solo = MlxSampler()
    solo.track(solo_seq, SamplingSpec(temperature=1.0, seed=123))
    expected = []
    for _ in range(6):
        token = int(solo.sample(mx.expand_dims(row, 0), [solo_seq])[0])
        expected.append(token)
        solo_seq.token_ids.append(token)

    seq_a = _Seq()
    seq_b = _Seq()
    mixed = MlxSampler()
    mixed.track(seq_a, SamplingSpec(temperature=1.0, seed=123))
    mixed.track(seq_b, SamplingSpec(temperature=1.0, seed=999))
    actual = []
    for _ in range(6):
        logits = mx.stack([row, row], axis=0)
        tokens = mixed.sample(logits, [seq_a, seq_b])
        actual.append(int(tokens[0]))
        seq_a.token_ids.append(int(tokens[0]))
        seq_b.token_ids.append(int(tokens[1]))

    assert actual == expected
    mixed.release(seq_a)
    mixed.release(seq_b)
    assert len(mixed) == 0
    assert mixed._keys == {}


def test_talker_greedy_is_deterministic_and_keeps_rng(monkeypatch) -> None:
    generator = torch.Generator().manual_seed(7)
    state = generator.get_state().clone()
    logits = torch.tensor([0.0, 5.0, 5.0, -1.0])
    monkeypatch.setattr(torch, "multinomial", _unexpected)
    codes = {
        sample_audio_code_torch(
            logits,
            [],
            temperature=0.0,
            repetition_penalty=1.05,
            generator=generator,
        )
        for _ in range(20)
    }
    assert codes == {1}
    assert torch.equal(generator.get_state(), state)
    assert (
        sample_audio_code_torch(
            torch.tensor([10.0, 9.0, 0.0]),
            [0],
            temperature=0.0,
            repetition_penalty=2.0,
            generator=generator,
        )
        == 1
    )


def test_talker_greedy_mlx_keeps_key() -> None:
    mx = pytest.importorskip("mlx.core")
    key = mx.random.key(7)
    code, next_key = sample_audio_code_mlx(
        mx.array([0.0, 5.0, 5.0, -1.0]),
        [],
        temperature=0.0,
        repetition_penalty=1.05,
        key=key,
    )
    assert code == 1
    assert next_key is key
    penalised_code, touched_key = sample_audio_code_mlx(
        mx.array([10.0, 9.0, 0.0]),
        [0],
        temperature=0.0,
        repetition_penalty=2.0,
        key=key,
    )
    assert penalised_code == 1
    assert touched_key is key


def test_talker_torch_sampling_matches_vendor_top_k_penalty() -> None:
    logits = torch.linspace(2.0, -2.0, 4096)
    previous = [0, 1, 2]
    actual_generator = torch.Generator().manual_seed(11)
    actual = sample_audio_code_torch(
        logits,
        previous,
        temperature=0.2,
        repetition_penalty=1.05,
        generator=actual_generator,
    )

    vendor_generator = torch.Generator().manual_seed(11)
    vendor_logits = logits.clone() / 0.2
    for previous_code in previous:
        vendor_logits[previous_code] /= 1.05
    top_value, top_index = vendor_logits.topk(50)
    sampled = torch.multinomial(torch.softmax(top_value, dim=-1), 1, generator=vendor_generator)
    assert actual == int(top_index[sampled].item())


def test_talker_mlx_margin_sampling_prefers_argmax() -> None:
    """``categorical`` takes logits; the old double softmax made this ~1/50."""
    mx = pytest.importorskip("mlx.core")
    logits = mx.array([10.0] + [0.0] * 49)
    key = mx.random.key(0)
    hits = 0
    samples = 200
    for _ in range(samples):
        code, key = sample_audio_code_mlx(
            logits,
            [],
            temperature=1.0,
            repetition_penalty=1.0,
            key=key,
        )
        hits += int(code == 0)
    assert hits >= 180, f"argmax hit rate {hits}/{samples} looks like double softmax"


def test_talker_mlx_top_k_tie_keeps_lower_indices() -> None:
    mx = pytest.importorskip("mlx.core")
    logits = mx.full((51,), 5.0)
    key = mx.random.key(7)
    seen = set()
    for _ in range(100):
        code, key = sample_audio_code_mlx(
            logits,
            [],
            temperature=1.0,
            repetition_penalty=1.0,
            key=key,
        )
        seen.add(code)
    assert seen <= set(range(50))


def test_talker_mlx_sampling_matches_top_k_penalty_recipe() -> None:
    mx = pytest.importorskip("mlx.core")
    logits = mx.linspace(2.0, -2.0, 4096)
    previous = [0, 1, 2]
    code, _ = sample_audio_code_mlx(
        logits,
        previous,
        temperature=0.2,
        repetition_penalty=1.05,
        key=mx.random.key(11),
    )

    key = mx.random.key(11)
    vendor_logits = logits / 0.2
    for previous_code in previous:
        vendor_logits[previous_code] = vendor_logits[previous_code] / 1.05
    order = mlx_stable_descending(vendor_logits.astype(mx.float32))[:50]
    key, step_key = mx.random.split(key)
    sampled = mx.random.categorical(vendor_logits[order].astype(mx.float32), key=step_key)
    assert code == int(order[sampled].item())


def test_talker_stage_greedy_advance_does_not_touch_generator(monkeypatch) -> None:
    generator = torch.Generator().manual_seed(3)
    state_before = generator.get_state().clone()
    state = SimpleNamespace(
        request_id="r",
        cursor=1,
        temperature=0.0,
        penalty=1.05,
        generator=generator,
        codes=[[] for _ in range(8)],
        stop_pos=[None] * 8,
        frames=[],
        num_steps=10,
    )
    logits = torch.tensor([0.0, 5.0, 5.0, -1.0])
    result = [logits.view(1, 1, -1) for _ in range(8)]
    monkeypatch.setattr(torch, "multinomial", _unexpected)

    TalkerStage.advance(None, [state], result)

    assert state.codes[0] == [1]
    assert state.codes[1] == [AUDIO_PAD_TOKEN]
    assert torch.equal(generator.get_state(), state_before)
