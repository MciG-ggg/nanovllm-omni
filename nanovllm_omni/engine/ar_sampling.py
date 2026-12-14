"""Default per-sequence samplers for ``ARStage``."""

from __future__ import annotations

import time
from typing import Any

from nanovllm_omni.engine.ar_state import _ARSeqState

# The fork rejects temperature <= 1e-10. Below this threshold a request is
# greedy and must not touch the RNG (bf16 ties would otherwise flip at random).
_GREEDY_TEMPERATURE = 1e-10


def _sample_torch_default(
    seqs: list[Any],
    states: dict[Any, _ARSeqState],
    logits: Any,
    temperatures: Any,
) -> Any:
    """Per-sequence greedy argmax or isolated-generator multinomial sampling.

    ``top_p`` is applied through ``filter_logits_torch`` for temperature > 0.
    ``top_k`` is not implemented on this path.
    """
    import torch

    from nanovllm_omni.engine.sampling import filter_logits_torch

    chosen = []
    for position, sequence in enumerate(seqs):
        state = states[sequence]
        if state.request.temperature <= _GREEDY_TEMPERATURE:
            chosen.append(logits[position : position + 1].argmax(dim=-1))
            continue
        if state.generator is None:
            state.generator = torch.Generator(device=logits.device)
            if state.request.seed is not None:
                state.generator.manual_seed(int(state.request.seed))
            else:
                state.generator.manual_seed(
                    int(torch.empty((), dtype=torch.int64).random_().item())
                )
        scaled = filter_logits_torch(
            logits[position],
            [],
            temperature=float(temperatures[position]),
            repetition_penalty=1.0,
            top_p=float(getattr(state.request, "top_p", 1.0)),
        )
        probs = torch.softmax(scaled, dim=-1)
        chosen.append(torch.multinomial(probs, 1, generator=state.generator).view(-1))
    return torch.cat(chosen)


def _sample_mlx_default(
    mx: Any,
    seqs: list[Any],
    states: dict[Any, _ARSeqState],
    logits: Any,
    temperatures: Any,
) -> Any:
    """Per-sequence greedy argmax or isolated-key categorical sampling on MLX.

    ``top_p`` is applied through ``filter_logits_mlx`` for temperature > 0.
    ``top_k`` is not implemented on this path.
    """
    from nanovllm_omni.engine.sampling import filter_logits_mlx

    chosen: list[int] = []
    for position, sequence in enumerate(seqs):
        state = states[sequence]
        if state.request.temperature <= _GREEDY_TEMPERATURE:
            chosen.append(int(mx.argmax(logits[position], axis=-1).item()))
            continue
        if state.mlx_key is None:
            seed = (
                int(state.request.seed)
                if state.request.seed is not None
                else time.time_ns() % (2**31)
            )
            state.mlx_key = mx.random.key(seed)
        state.mlx_key, subkey = mx.random.split(state.mlx_key)
        scaled = filter_logits_mlx(
            logits[position],
            [],
            temperature=float(temperatures[position]),
            repetition_penalty=1.0,
            top_p=float(getattr(state.request, "top_p", 1.0)),
        )
        chosen.append(int(mx.random.categorical(scaled, axis=-1, key=subkey).item()))
    return mx.array(chosen, dtype=mx.int32)


__all__ = ["_GREEDY_TEMPERATURE", "_sample_mlx_default", "_sample_torch_default"]
