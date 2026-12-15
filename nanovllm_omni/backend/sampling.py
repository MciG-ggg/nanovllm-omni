"""Shared text-token logit filters and default AR samplers for both frameworks.

``filter_logits`` is a float64 numpy reference, not the device contract.
Torch and MLX run ``exp`` / ``sum`` / ``cumsum`` in float32 on the logit
device. A float32 reduction over about 49k logits can mask a different tail
than that reference when ``top_p`` is near 1, because the add order differs.
One row, N(0, 8), width 49280, temperature 2, penalty 1.5: ``top_p`` 0.85
and 0.95 have 0 mask flips across CPU, MPS, and MLX. ``top_p`` 0.9999:
MPS keeps 8 tail tokens the reference drops, mass 1.7277381051690014e-07;
CPU keeps 1, mass 2.1631203202618687e-08; MLX drops the same tail as the
reference on that row. MPS and MLX differ by those 8 tokens. Finite logits
that both paths keep are identical. ``top_p`` 1.0 skips the filter. Deploy
uses 0.85. The device sort follows ``np.argsort(-x, kind="stable")``.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

# The fork rejects temperature <= 1e-10. Below this threshold a request is
# greedy and must not touch the RNG (bf16 ties would otherwise flip at random).
_GREEDY_TEMPERATURE = 1e-10


def apply_repetition_penalty(
    logits: np.ndarray, token_ids: list[int], penalty: float
) -> np.ndarray:
    """Divide each already-seen token's logit by ``penalty`` exactly once."""
    penalised = np.array(logits, dtype=np.float32, copy=True)
    if token_ids:
        seen = np.array(list(set(token_ids)), dtype=np.int64)
        penalised[seen] /= np.float32(penalty)
    return penalised


def apply_top_p(logits: np.ndarray, top_p: float) -> np.ndarray:
    """Drop nucleus tail logits to -inf; the highest token is always kept."""
    filtered = np.array(logits, dtype=np.float32, copy=True)
    if not top_p < 1.0:
        return filtered
    order = np.argsort(-filtered, kind="stable")
    # Float32 cumsum drifts across top_p on a 49k vocabulary. See the module docstring.
    ordered = filtered[order].astype(np.float64)
    shifted = ordered - ordered.max()
    exp = np.exp(shifted)
    cumulative = np.cumsum(exp / exp.sum())
    # Shift right by one so a token is removed only after the mass ahead of it
    # already exceeds top_p. Index 0 stays; that is the vendor recipe.
    removed = np.concatenate((np.array([False]), cumulative[:-1] > top_p))
    filtered[order[removed]] = -np.inf
    return filtered


def filter_logits(
    logits: np.ndarray,
    token_ids: list[int],
    *,
    temperature: float,
    repetition_penalty: float,
    top_p: float,
) -> np.ndarray:
    """Return float32 logits after temperature, repetition penalty, and top-p."""
    scaled = np.array(logits, dtype=np.float32, copy=True)
    scaled /= np.float32(temperature) + np.float32(1e-9)
    scaled = apply_repetition_penalty(scaled, token_ids, repetition_penalty)
    if top_p < 1.0:
        scaled = apply_top_p(scaled, top_p)
    return scaled


def _float32_scale(temperature: float, penalty: float) -> tuple[float, float]:
    """The numpy reference's ``np.float32`` temperature scale and penalty."""
    scale = float(np.float32(temperature) + np.float32(1e-9))
    return scale, float(np.float32(penalty))


def _torch_stable_descending(values: Any) -> Any:
    """Index order of ``np.argsort(-values, kind='stable')``.

    ``+0`` and ``-0`` share one key, matching negation. A descending bit key
    plus the original index fits in a signed int64 only after scaling by the
    row length, so the sort stays stable.
    """
    import torch

    width = values.shape[0]
    canonical = torch.where(
        values == 0, torch.zeros((), dtype=values.dtype, device=values.device), values
    )
    bits = canonical.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (bits & 0x80000000) != 0
    sortable = torch.where(sign, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
    descending = sortable ^ 0xFFFFFFFF
    index = torch.arange(width, device=values.device, dtype=torch.int64)
    return torch.argsort(descending * width + index)


def _mlx_stable_descending(values: Any) -> Any:
    """Index order of ``np.argsort(-values, kind='stable')``."""
    import mlx.core as mx

    width = values.shape[0]
    canonical = mx.where(values == 0, mx.zeros((), dtype=values.dtype), values)
    bits = canonical.view(mx.int32).astype(mx.int64) & mx.array(0xFFFFFFFF, dtype=mx.int64)
    sign = (bits & 0x80000000) != 0
    sortable = mx.where(sign, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
    descending = sortable ^ 0xFFFFFFFF
    index = mx.arange(width, dtype=mx.int64)
    return mx.argsort(descending * width + index)


def filter_logits_torch(
    logits_row: Any,
    token_ids: list[int],
    *,
    temperature: float,
    repetition_penalty: float,
    top_p: float,
) -> Any:
    """Filter one torch logit row. The cumulative stays float32 on its device."""
    import torch

    scale, penalty = _float32_scale(temperature, repetition_penalty)
    values = logits_row.detach().to(dtype=torch.float32)
    values = values / torch.tensor(scale, dtype=torch.float32, device=values.device)
    if token_ids:
        seen = torch.tensor(list(set(token_ids)), dtype=torch.int64, device=values.device)
        values = values.clone()
        values[seen] = values[seen] / torch.tensor(
            penalty, dtype=torch.float32, device=values.device
        )
    if not top_p < 1.0:
        return values
    order = _torch_stable_descending(values)
    ordered = values[order]
    shifted = ordered - ordered.max()
    exponent = torch.exp(shifted)
    cumulative = torch.cumsum(exponent / exponent.sum(), dim=0)
    limit = torch.tensor(top_p, dtype=torch.float32, device=values.device)
    removed = torch.cat(
        (
            torch.zeros(1, dtype=torch.bool, device=values.device),
            cumulative[:-1] > limit,
        )
    )
    filtered = values.clone()
    filtered[order[removed]] = -torch.inf
    return filtered


def filter_logits_mlx(
    logits_row: Any,
    token_ids: list[int],
    *,
    temperature: float,
    repetition_penalty: float,
    top_p: float,
) -> Any:
    """Filter one MLX logit row. The cumulative stays float32."""
    import mlx.core as mx

    scale, penalty = _float32_scale(temperature, repetition_penalty)
    values = logits_row.astype(mx.float32) / mx.array(scale, dtype=mx.float32)
    if token_ids:
        # ``at[seen].divide`` rounds differently from an in-place ``/=``.
        seen = mx.array(list(set(token_ids)), dtype=mx.int32)
        values[seen] = values[seen] / mx.array(penalty, dtype=mx.float32)
    if not top_p < 1.0:
        return values
    order = _mlx_stable_descending(values)
    ordered = values[order]
    shifted = ordered - mx.max(ordered)
    exponent = mx.exp(shifted)
    cumulative = mx.cumsum(exponent / mx.sum(exponent))
    limit = mx.array(top_p, dtype=mx.float32)
    removed = mx.concatenate([mx.array([False]), cumulative[:-1] > limit])
    kept = mx.where(removed, mx.array(-mx.inf, dtype=mx.float32), ordered)
    return mx.put_along_axis(values, order, kept, axis=-1)


def _sample_torch_default(
    seqs: list[Any],
    states: dict[Any, Any],
    logits: Any,
    temperatures: Any,
) -> Any:
    """Per-sequence greedy argmax or isolated-generator multinomial sampling."""
    import torch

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
    states: dict[Any, Any],
    logits: Any,
    temperatures: Any,
) -> Any:
    """Per-sequence greedy argmax or isolated-key categorical sampling on MLX."""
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
