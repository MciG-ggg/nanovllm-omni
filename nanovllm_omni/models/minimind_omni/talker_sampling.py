"""Shared vendor audio-codebook sampling primitive for torch and MLX.

The vendor recipe applies the last-three-code penalty, keeps the top 50
logits per codebook, and draws with the framework's multinomial/categorical
sampler. Greedy requests take a deterministic argmax without advancing RNG.
"""

from __future__ import annotations

from typing import Any

from nanovllm_omni.backend.sampling import mlx_stable_descending
from nanovllm_omni.engine.sampling import GREEDY_TEMPERATURE

AUDIO_TOP_K = 50


def sample_audio_code_torch(
    logits_row: Any,
    previous_codes: list[int],
    *,
    temperature: float,
    repetition_penalty: float,
    generator: Any,
) -> int:
    """Sample one audio codebook token with torch ops."""
    import torch

    if temperature <= GREEDY_TEMPERATURE:
        penalised = logits_row.clone()
        for previous_code in previous_codes:
            penalised[previous_code] /= repetition_penalty
        return int(penalised.argmax().item())
    logits_i = logits_row.clone() / temperature
    for previous_code in previous_codes:
        logits_i[previous_code] /= repetition_penalty
    top_value, top_index = logits_i.topk(50)
    sampled = torch.multinomial(torch.softmax(top_value, dim=-1), 1, generator=generator)
    return int(top_index[sampled].item())


def sample_audio_code_mlx(
    logits_row: Any,
    previous_codes: list[int],
    *,
    temperature: float,
    repetition_penalty: float,
    key: Any,
) -> tuple[int, Any]:
    """Sample one audio codebook token with MLX ops, returning the next key."""
    import mlx.core as mx

    if temperature <= GREEDY_TEMPERATURE:
        if not previous_codes:
            return int(mx.argmax(logits_row, axis=-1).item()), key
        penalised = logits_row / 1.0
        for previous_code in previous_codes:
            penalised[previous_code] = penalised[previous_code] / repetition_penalty
        return int(mx.argmax(penalised, axis=-1).item()), key
    logits_i = logits_row / temperature
    for previous_code in previous_codes:
        logits_i[previous_code] = logits_i[previous_code] / repetition_penalty
    order = mlx_stable_descending(logits_i.astype(mx.float32))[:AUDIO_TOP_K]
    key, step_key = mx.random.split(key)
    # ``mx.random.categorical`` takes unnormalized logits, not probabilities.
    sampled = mx.random.categorical(logits_i[order].astype(mx.float32), key=step_key)
    return int(order[sampled].item()), key


__all__ = ["AUDIO_TOP_K", "sample_audio_code_mlx", "sample_audio_code_torch"]
