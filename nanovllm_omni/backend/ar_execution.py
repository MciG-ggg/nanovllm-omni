"""Concrete AR step implementations, one per KV layout.

Each execution holds its runner and is driven only by ``ARStepData``; it
returns ``ARStepResult`` and never calls back into the stage.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from nanovllm_omni.backend.sampling import MlxSampler, TorchSampler
from nanovllm_omni.engine.ar_execution import ARStepData, ARStepResult


def _forward(
    runner: Any,
    input_ids: Any,
    positions: Any,
    is_prefill: bool,
    inputs_embeds: Any | None,
) -> Any:
    if inputs_embeds is None:
        return runner.forward(input_ids, positions, is_prefill)
    return runner.forward(input_ids, positions, is_prefill, inputs_embeds=inputs_embeds)


@dataclass(frozen=True)
class PagedARExecution:
    """The fork's paged attention, one scheduler step at a time."""

    runner: Any
    mixed_batch: bool = True
    sampler: Any = None

    def __post_init__(self) -> None:
        if self.sampler is None:
            object.__setattr__(self, "sampler", TorchSampler())

    @property
    def scheduler_mixed_batch(self) -> bool:
        return self.mixed_batch

    def _pack_embeds(self, data: ARStepData, input_ids: Any) -> Any | None:
        import torch

        seqs = data.seqs
        needs_embeds = any(
            (embeds := data.request_embeds[seq]) is not None
            and seq.num_cached_tokens < embeds.shape[0]
            for seq in seqs
        )
        if not needs_embeds:
            return None
        pieces = []
        offset = 0
        for sequence in seqs:
            start = sequence.num_cached_tokens
            width = sequence.num_scheduled_tokens
            end = start + width
            embeds = data.request_embeds[sequence]
            if embeds is None or start >= embeds.shape[0]:
                pieces.append(data.embed_tokens(input_ids[offset : offset + width]))
            elif end <= embeds.shape[0]:
                pieces.append(embeds[start:end])
            else:
                prompt_end = embeds.shape[0]
                tail_offset = offset + (prompt_end - start)
                pieces.append(embeds[start:prompt_end])
                pieces.append(data.embed_tokens(input_ids[tail_offset : offset + width]))
            offset += width
        return torch.cat(pieces, dim=0)

    def step(self, data: ARStepData) -> ARStepResult:
        runner = self.runner
        if self.mixed_batch:
            input_ids, positions, is_prefill = runner.prepare_step(data.seqs)
        else:
            is_prefill = data.seqs[0].is_prefill
            input_ids, positions = (
                runner.prepare_prefill(data.seqs)
                if is_prefill
                else runner.prepare_decode(data.seqs)
            )
        inputs_embeds = self._pack_embeds(data, input_ids) if is_prefill else None
        logits = _forward(runner, input_ids, positions, is_prefill, inputs_embeds)
        sample_logits = (
            runner.select_sample_logits(data.seqs, logits) if self.mixed_batch else logits
        )
        token_ids = self.sampler.sample(sample_logits, data.seqs).tolist()
        runner.reset_context()
        return ARStepResult(
            seqs=data.seqs,
            token_ids=token_ids,
            logits=sample_logits,
            is_prefill=is_prefill,
            per_sequence_decode=self.mixed_batch,
        )

    def prune(self, running: Sequence[Any]) -> None:
        """The paged cache is owned by the scheduler; nothing to drop here."""
        del running

    def reset(self) -> None:
        """The paged cache is owned by the scheduler; nothing to reset here."""


@dataclass
class DenseARExecution:
    """One dense left-padded MLX batch, one scheduler step at a time."""

    runner: Any
    scheduler_mixed_batch: bool = False
    sampler: Any = None

    _cache_sequences: list[Any] = field(default_factory=list)
    _mx: Any = None

    def __post_init__(self) -> None:
        if self.sampler is None:
            self.sampler = MlxSampler()
        self.runner.filter_cache_rows([])

    def _ensure_mx(self) -> Any:
        if self._mx is None:
            import mlx.core as mx

            self._mx = mx
        return self._mx

    def _pack_embeds(self, data: ARStepData) -> Any | None:
        mx = self._ensure_mx()
        if all(data.request_embeds[seq] is None for seq in data.seqs):
            return None
        if len(data.seqs) == 1:
            return data.request_embeds[data.seqs[0]]
        max_len = max(len(sequence.token_ids) for sequence in data.seqs)
        rows = []
        for sequence in data.seqs:
            embeds = data.request_embeds[sequence]
            if embeds is None:
                ids = mx.array([list(sequence.token_ids)], dtype=mx.int32)
                row = data.embed_tokens(ids)[0]
            else:
                row = embeds
            pad = max_len - int(row.shape[0])
            if pad > 0:
                zeros = mx.zeros((pad, int(row.shape[1])), dtype=row.dtype)
                row = mx.concatenate([zeros, row], axis=0)
            rows.append(row)
        return mx.stack(rows, axis=0)

    def step(self, data: ARStepData) -> ARStepResult:
        runner = self.runner
        self._filter(data.running)
        is_prefill = data.seqs[0].is_prefill
        runner.set_context(is_prefill=is_prefill)
        input_ids, positions = (
            runner.prepare_prefill(data.seqs) if is_prefill else runner.prepare_decode(data.seqs)
        )
        inputs_embeds = self._pack_embeds(data) if is_prefill else None
        logits = _forward(runner, input_ids, positions, is_prefill, inputs_embeds)
        token_ids = self.sampler.sample(logits, data.seqs).tolist()
        if is_prefill:
            self._cache_sequences.extend(data.seqs)
        runner.reset_context()
        return ARStepResult(
            seqs=data.seqs,
            token_ids=token_ids,
            logits=logits,
            is_prefill=is_prefill,
            per_sequence_decode=False,
        )

    def prune(self, running: Sequence[Any]) -> None:
        self._filter(running)

    def reset(self) -> None:
        self._cache_sequences.clear()
        self.runner.filter_cache_rows([])

    def _filter(self, running: Sequence[Any]) -> None:
        if not self._cache_sequences:
            self.runner.filter_cache_rows([])
            return
        keep_indices = [
            index for index, sequence in enumerate(self._cache_sequences) if sequence in running
        ]
        if len(keep_indices) == len(self._cache_sequences):
            return
        self.runner.filter_cache_rows(keep_indices)
        self._cache_sequences = [self._cache_sequences[index] for index in keep_indices]


__all__ = ["DenseARExecution", "PagedARExecution"]
