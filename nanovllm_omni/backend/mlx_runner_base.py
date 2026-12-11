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
