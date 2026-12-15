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

from nanovllm_omni.engine.sampling import GREEDY_TEMPERATURE, SamplingSpec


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


def apply_top_k(logits: np.ndarray, top_k: int) -> np.ndarray:
    """Keep the ``top_k`` largest logits (stable descending order)."""
    filtered = np.array(logits, dtype=np.float32, copy=True)
    if top_k <= 0 or top_k >= filtered.shape[0]:
        return filtered
    order = np.argsort(-filtered, kind="stable")
    filtered[order[top_k:]] = -np.inf
    return filtered


def filter_logits(
    logits: np.ndarray,
    token_ids: list[int],
    *,
    temperature: float,
    repetition_penalty: float,
    top_p: float,
    top_k: int = -1,
) -> np.ndarray:
    """Return float32 logits after temperature, penalty, top-k and top-p."""
    scaled = np.array(logits, dtype=np.float32, copy=True)
    scaled /= np.float32(temperature) + np.float32(1e-9)
    scaled = apply_repetition_penalty(scaled, token_ids, repetition_penalty)
    if top_k > 0:
        scaled = apply_top_k(scaled, top_k)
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


def mlx_stable_descending(values: Any) -> Any:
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
    top_k: int = -1,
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
    order = None
    if top_k > 0 and top_k < values.shape[0]:
        order = _torch_stable_descending(values)
        keep = torch.zeros(values.shape[0], dtype=torch.bool, device=values.device)
        keep[order[:top_k]] = True
        values = torch.where(
            keep, values, torch.tensor(-torch.inf, dtype=torch.float32, device=values.device)
        )
    if not top_p < 1.0:
        return values
    if order is None:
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
    top_k: int = -1,
) -> Any:
    """Filter one MLX logit row. The cumulative stays float32."""
    import mlx.core as mx

    scale, penalty = _float32_scale(temperature, repetition_penalty)
    values = logits_row.astype(mx.float32) / mx.array(scale, dtype=mx.float32)
    if token_ids:
        # ``at[seen].divide`` rounds differently from an in-place ``/=``.
        seen = mx.array(list(set(token_ids)), dtype=mx.int32)
        values[seen] = values[seen] / mx.array(penalty, dtype=mx.float32)
    order = None
    if top_k > 0 and top_k < values.shape[0]:
        order = mlx_stable_descending(values)
        marks = mx.zeros((values.shape[0],), dtype=mx.int32)
        marks[order[:top_k]] = 1
        values = mx.where(marks == 1, values, mx.array(-mx.inf, dtype=mx.float32))
    if not top_p < 1.0:
        return values
    if order is None:
        order = mlx_stable_descending(values)
    ordered = values[order]
    shifted = ordered - mx.max(ordered)
    exponent = mx.exp(shifted)
    cumulative = mx.cumsum(exponent / mx.sum(exponent))
    limit = mx.array(top_p, dtype=mx.float32)
    removed = mx.concatenate([mx.array([False]), cumulative[:-1] > limit])
    kept = mx.where(removed, mx.array(-mx.inf, dtype=mx.float32), ordered)
    return mx.put_along_axis(values, order, kept, axis=-1)


class TorchSampler:
    """One per-sequence torch sampler: greedy argmax or isolated generators."""

    def __init__(self) -> None:
        self._specs: dict[Any, SamplingSpec] = {}
        self._rng: dict[Any, Any] = {}

    def track(self, sequence: Any, spec: SamplingSpec) -> None:
        self._specs[sequence] = spec

    def release(self, sequence: Any) -> None:
        self._specs.pop(sequence, None)
        self._rng.pop(sequence, None)

    def __len__(self) -> int:
        return len(self._specs)

    def sample(self, logits: Any, sequences: list[Any]) -> Any:
        import torch

        chosen = []
        for position, sequence in enumerate(sequences):
            spec = self._specs[sequence]
            history = list(getattr(sequence, "token_ids", []) or [])
            if spec.temperature <= GREEDY_TEMPERATURE:
                row = logits[position]
                if spec.repetition_penalty != 1.0 and history:
                    row = filter_logits_torch(
                        row,
                        history,
                        temperature=1.0,
                        repetition_penalty=spec.repetition_penalty,
                        top_p=1.0,
                        top_k=-1,
                    )
                chosen.append(row.argmax(dim=-1).view(1))
                continue
            scaled = filter_logits_torch(
                logits[position],
                history if spec.repetition_penalty != 1.0 else [],
                temperature=spec.temperature,
                repetition_penalty=spec.repetition_penalty,
                top_p=spec.top_p,
                top_k=spec.top_k,
            )
            probs = torch.softmax(scaled, dim=-1)
            generator = self._rng.get(sequence)
            if generator is None:
                generator = torch.Generator(device=logits.device)
                if spec.seed is not None:
                    generator.manual_seed(int(spec.seed))
                else:
                    generator.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
                self._rng[sequence] = generator
            chosen.append(torch.multinomial(probs, 1, generator=generator).view(-1))
        return torch.cat(chosen)


class MlxSampler:
    """One per-sequence MLX sampler: greedy argmax or isolated RNG keys."""

    def __init__(self) -> None:
        self._specs: dict[Any, SamplingSpec] = {}
        self._keys: dict[Any, Any] = {}

    def track(self, sequence: Any, spec: SamplingSpec) -> None:
        self._specs[sequence] = spec

    def release(self, sequence: Any) -> None:
        self._specs.pop(sequence, None)
        self._keys.pop(sequence, None)

    def __len__(self) -> int:
        return len(self._specs)

    def sample(self, logits: Any, sequences: list[Any]) -> Any:
        import mlx.core as mx

        chosen: list[int] = []
        for position, sequence in enumerate(sequences):
            spec = self._specs[sequence]
            history = list(getattr(sequence, "token_ids", []) or [])
            if spec.temperature <= GREEDY_TEMPERATURE:
                row = logits[position]
                if spec.repetition_penalty != 1.0 and history:
                    row = filter_logits_mlx(
                        row,
                        history,
                        temperature=1.0,
                        repetition_penalty=spec.repetition_penalty,
                        top_p=1.0,
                        top_k=-1,
                    )
                chosen.append(int(mx.argmax(row, axis=-1).item()))
                continue
            key = self._keys.get(sequence)
            if key is None:
                seed = int(spec.seed) if spec.seed is not None else time.time_ns() % (2**31)
                key = mx.random.key(seed)
            key, subkey = mx.random.split(key)
            self._keys[sequence] = key
            scaled = filter_logits_mlx(
                logits[position],
                history if spec.repetition_penalty != 1.0 else [],
                temperature=spec.temperature,
                repetition_penalty=spec.repetition_penalty,
                top_p=spec.top_p,
                top_k=spec.top_k,
            )
            chosen.append(int(mx.random.categorical(scaled, axis=-1, key=subkey).item()))
        return mx.array(chosen, dtype=mx.int32)


__all__ = [
    "MlxSampler",
    "TorchSampler",
    "apply_repetition_penalty",
    "apply_top_k",
    "apply_top_p",
    "filter_logits",
    "filter_logits_mlx",
    "filter_logits_torch",
    "mlx_stable_descending",
]
