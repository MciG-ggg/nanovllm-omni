"""Shared AR step of the two MLX runners.

Subclasses load their own model and run their own cache. Padding, positions,
temperatures, sampling and the empty context hooks are the same on both.
"""

from __future__ import annotations

import time
from typing import Any


class MlxRunnerBase:
    """One dense MLX AR step, minus model load and cache type."""

    _mx: Any
    _rng: Any = None
    _owns_sample_key: bool = True

    def __init__(self, model: Any, config: Any) -> None:
        self._model = model
        self.config = config
        self._cache: Any = None
        self._left_padding: list[int] = [0]

    def _batch_cache_cls(self) -> Any:
        """The framework's ``BatchKVCache`` class."""
        raise NotImplementedError

    def _cache_layer_count(self) -> int:
        """How many layers the dense cache spans."""
        raise NotImplementedError

    def _new_batch_cache(self, left_padding: list[int] | None = None) -> list[Any]:
        cache_cls = self._batch_cache_cls()
        padding = self._left_padding if left_padding is None else left_padding
        return [cache_cls(padding) for _ in range(self._cache_layer_count())]

    def _adopt_prefill_cache(self, new_cache: list[Any]) -> None:
        """Keep the first prefill; later prefills append their rows."""
        if self._cache is None:
            self._cache = new_cache
            return
        for cached_layer, new_layer in zip(self._cache, new_cache, strict=True):
            cached_layer.extend(new_layer)

    def filter_cache_rows(self, batch_indices: list[int]) -> None:
        """Keep the cache rows for the still-running sequences."""
        if self._cache is None:
            return
        if not batch_indices:
            self._cache = None
            return
        for cache in self._cache:
            cache.filter(batch_indices)

    def prepare_prefill(self, seqs: list[Any]) -> tuple[Any, Any]:
        """Left-padded prompt ids for the batch, plus their positions."""
        lengths = [len(seq.token_ids) for seq in seqs]
        max_len = max(lengths)
        self._left_padding = [max_len - length for length in lengths]
        padded = [
            [0] * pad + list(seq.token_ids)
            for pad, seq in zip(self._left_padding, seqs, strict=True)
        ]
        ids = self._mx.array(padded, dtype=self._mx.int32)
        positions = self._mx.arange(max_len, dtype=self._mx.int32)[None, :]
        return ids, positions

    def prepare_decode(self, seqs: list[Any]) -> tuple[Any, Any]:
        """The last token of every sequence, plus its position."""
        ids = self._mx.array([[seq.last_token] for seq in seqs], dtype=self._mx.int32)
        positions = self._mx.array([[len(seq.token_ids) - 1] for seq in seqs], dtype=self._mx.int32)
        return ids, positions

    def prepare_step(self, seqs: list[Any]) -> tuple[Any, Any, bool]:
        """Build one homogeneous prefill or decode batch."""
        is_prefill = seqs[0].is_prefill
        input_ids, positions = (
            self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        )
        return input_ids, positions, is_prefill

    def select_sample_logits(self, seqs: list[Any], logits: Any) -> Any:
        """MLX dense steps already return one last-position logit row per sequence."""
        return logits

    def prepare_sample(self, seqs: list[Any]) -> Any:
        """Per-sequence temperatures."""
        return self._mx.array([seq.temperature for seq in seqs], dtype=self._mx.float32)

    def set_context(self, is_prefill: bool, **kwargs: Any) -> None:
        """MLX keeps the per-step state in the cache object, not in globals."""

    def reset_context(self) -> None:
        """The cache spans the whole decode, so there is nothing per-step to clear."""

    def sample(self, logits: Any, temperatures: Any, sampler: Any = None) -> Any:
        """Draw one token per sequence."""
        if sampler is not None:
            return sampler(logits, temperatures)
        scaled = logits.astype(self._mx.float32) / (temperatures[:, None] + 1e-9)
        if not self._owns_sample_key:
            return self._mx.random.categorical(scaled, axis=-1)
        if self._rng is None:
            self._rng = self._mx.random.key(time.time_ns() % (2**31))
        self._rng, key = self._mx.random.split(self._rng)
        return self._mx.random.categorical(scaled, axis=-1, key=key)

    def bridge_hidden(self) -> Any:
        """Families without a second stage return ``None``."""
        return None

    @property
    def model(self) -> Any:
        """The model object behind this runner."""
        return self._model
