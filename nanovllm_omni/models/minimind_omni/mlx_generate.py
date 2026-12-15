"""One-shot MiniMind MLX decode loops used by the MLX bench.

The engine path is ``ThinkerDecodeSession``; these helpers keep the
driver-style prefill/decode timing the bench reports. They are family code,
not backend code, so the backend keeps a single step implementation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ...backend.mlx_runner import MlxStageRunner
from ...backend.sampling import MlxSampler
from ...engine.sampling import SamplingSpec, fork_temperature


@dataclass
class MlxGeneration:
    """One MLX decode: the token ids plus the two wall-clock phases."""

    token_ids: list[int]
    ttft_s: float
    decode_s: float


@dataclass
class MlxBatchGeneration:
    """A static dense batch: one token list per sequence plus the timings."""

    token_ids: list[list[int]]
    ttft_s: float
    decode_s: float
    steps: int


def _sequence(prompt_token_ids: list[int], sampling: Any) -> Any:
    """Build the fork ``Sequence`` that ``prepare_*`` reads."""
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams as ForkSamplingParams

    return Sequence(
        prompt_token_ids,
        ForkSamplingParams(
            temperature=fork_temperature(float(sampling.temperature)),
            max_tokens=sampling.max_tokens,
            ignore_eos=True,
        ),
    )


def _sampling_spec(sampling: Any) -> SamplingSpec:
    extra = getattr(sampling, "extra", None) or {}
    return SamplingSpec(
        temperature=float(sampling.temperature),
        top_p=float(getattr(sampling, "top_p", 1.0) or 1.0),
        top_k=int(getattr(sampling, "top_k", -1) or -1),
        repetition_penalty=float(extra.get("repetition_penalty", 1.05) or 1.05),
        seed=getattr(sampling, "seed", None),
    )


def generate_mlx(
    runner: MlxStageRunner,
    prompt_token_ids: list[int],
    sampling: Any,
    eos_id: int | None = None,
) -> MlxGeneration:
    """Prefill then decode one sequence with the CUDA thinker's sampling recipe."""
    sequence = _sequence(prompt_token_ids, sampling)
    sampler = MlxSampler()
    sampler.track(sequence, _sampling_spec(sampling))

    runner.set_context(is_prefill=True)
    started = time.perf_counter()
    input_ids, positions = runner.prepare_prefill([sequence])
    logits = runner.forward(input_ids, positions, True)
    token = int(sampler.sample(logits, [sequence])[0].item())
    ttft_s = time.perf_counter() - started
    sequence.append_token(token)
    generated = [token]

    decode_started = time.perf_counter()
    while len(generated) < sampling.max_tokens and (eos_id is None or generated[-1] != eos_id):
        runner.set_context(is_prefill=False)
        input_ids, positions = runner.prepare_decode([sequence])
        logits = runner.forward(input_ids, positions, False)
        token = int(sampler.sample(logits, [sequence])[0].item())
        sequence.append_token(token)
        generated.append(token)
    decode_s = time.perf_counter() - decode_started
    runner.reset_context()
    sampler.release(sequence)
    return MlxGeneration(token_ids=generated, ttft_s=ttft_s, decode_s=decode_s)


def generate_mlx_batch(
    runner: MlxStageRunner,
    prompt_token_ids_list: list[list[int]],
    samplings: list[Any],
    eos_ids: list[int | None] | None = None,
) -> MlxBatchGeneration:
    """Prefill then decode a static dense batch, each row to its own stop."""
    if len(prompt_token_ids_list) != len(samplings):
        raise ValueError("one sampling config per prompt is required")
    if eos_ids is None:
        eos_ids = [None] * len(prompt_token_ids_list)
    sequences = [
        _sequence(prompt, sampling)
        for prompt, sampling in zip(prompt_token_ids_list, samplings, strict=True)
    ]
    sampler = MlxSampler()
    for sequence, sampling in zip(sequences, samplings, strict=True):
        sampler.track(sequence, _sampling_spec(sampling))

    runner.set_context(is_prefill=True)
    started = time.perf_counter()
    input_ids, positions = runner.prepare_prefill(sequences)
    logits = runner.forward(input_ids, positions, True)
    first = sampler.sample(logits, sequences).tolist()
    ttft_s = time.perf_counter() - started
    generated = [[token] for token in first]
    finished = [eos is not None and token == eos for token, eos in zip(first, eos_ids, strict=True)]
    # The first decode step reads ``last_token``; without this the prompt's
    # last token would be fed twice and every later token would shift by one.
    for sequence, token in zip(sequences, first, strict=True):
        sequence.append_token(token)

    steps = 1
    decode_started = time.perf_counter()
    while True:
        active = {
            index
            for index in range(len(sequences))
            if not finished[index] and len(generated[index]) < samplings[index].max_tokens
        }
        if not active:
            break
        # A finished row keeps feeding its last token so the dense batch
        # stays rectangular; its cache grows but nothing reads that row.
        input_ids, positions = runner.prepare_decode(sequences)
        logits = runner.forward(input_ids, positions, False)
        tokens = sampler.sample(logits, sequences).tolist()
        steps += 1
        for index, token in enumerate(tokens):
            if index not in active:
                continue
            sequences[index].append_token(token)
            generated[index].append(token)
            if eos_ids[index] is not None and token == eos_ids[index]:
                finished[index] = True
    decode_s = time.perf_counter() - decode_started
    runner.reset_context()
    for sequence in sequences:
        sampler.release(sequence)
    return MlxBatchGeneration(token_ids=generated, ttft_s=ttft_s, decode_s=decode_s, steps=steps)


__all__ = ["MlxBatchGeneration", "MlxGeneration", "generate_mlx", "generate_mlx_batch"]
