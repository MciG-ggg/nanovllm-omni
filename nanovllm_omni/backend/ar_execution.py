"""Concrete AR step implementations, one per KV layout.

``PagedARExecution`` drives the fork's paged attention (torch / Ascend).
``DenseARExecution`` drives one dense left-padded MLX batch and keeps the
cache rows aligned with the scheduler's running set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from nanovllm_omni.backend.sampling import (
    _sample_mlx_default,
    _sample_torch_default,
)
from nanovllm_omni.engine.ar_execution import ARStepHost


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

    mixed_batch: bool = True

    @property
    def scheduler_mixed_batch(self) -> bool:
        return self.mixed_batch

    def _pack_embeds(self, host: ARStepHost, seqs: list[Any], input_ids: Any) -> Any | None:
        import torch

        needs_embeds = any(
            (embeds := host.request_embeds(seq)) is not None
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
            embeds = host.request_embeds(sequence)
            if embeds is None or start >= embeds.shape[0]:
                pieces.append(host.embed_tokens(input_ids[offset : offset + width]))
            elif end <= embeds.shape[0]:
                pieces.append(embeds[start:end])
            else:
                prompt_end = embeds.shape[0]
                tail_offset = offset + (prompt_end - start)
                pieces.append(embeds[start:prompt_end])
                pieces.append(host.embed_tokens(input_ids[tail_offset : offset + width]))
            offset += width
        return torch.cat(pieces, dim=0)

    def sample(
        self,
        host: ARStepHost,
        seqs: list[Any],
        logits: Any,
        temperatures: Any,
    ) -> list[int]:
        sampler = host.custom_sampler(seqs)
        if sampler is None:
            states = host.states

            def sampler(rows: Any, temps: Any) -> Any:
                return _sample_torch_default(seqs, states, rows, temps)

        return host.runner.sample(logits, temperatures, sampler=sampler).tolist()

    def step(self, host: ARStepHost, seqs: list[Any]) -> list[tuple[str, Any, Any]]:
        runner = host.runner
        if self.mixed_batch:
            input_ids, positions, is_prefill = runner.prepare_step(seqs)
        else:
            is_prefill = seqs[0].is_prefill
            input_ids, positions = (
                runner.prepare_prefill(seqs) if is_prefill else runner.prepare_decode(seqs)
            )
        inputs_embeds = self._pack_embeds(host, seqs, input_ids) if is_prefill else None
        temperatures = runner.prepare_sample(seqs)
        logits = _forward(runner, input_ids, positions, is_prefill, inputs_embeds)
        host.on_forward(seqs, is_prefill)
        sample_logits = runner.select_sample_logits(seqs, logits) if self.mixed_batch else logits
        token_ids = self.sample(host, seqs, sample_logits, temperatures)
        effective_ids = host.advance_states(
            seqs,
            token_ids,
            is_prefill,
            sample_logits,
            per_sequence_decode=self.mixed_batch,
        )
        host.scheduler.postprocess(seqs, effective_ids)
        runner.reset_context()
        return host.take_finished(seqs)

    def reset(self, host: ARStepHost) -> None:
        """The paged cache is owned by the scheduler; nothing to drop here."""


@dataclass
class DenseARExecution:
    """One dense left-padded MLX batch, one scheduler step at a time."""

    scheduler_mixed_batch: bool = False

    _cache_sequences: list[Any] = field(default_factory=list)
    _mx: Any = None

    def __post_init__(self) -> None:
        if self._mx is None:
            import mlx.core as mx

            self._mx = mx

    def _pack_embeds(self, host: ARStepHost, seqs: list[Any]) -> Any | None:
        mx = self._mx
        if all(host.request_embeds(seq) is None for seq in seqs):
            return None
        if len(seqs) == 1:
            return host.request_embeds(seqs[0])
        max_len = max(len(sequence.token_ids) for sequence in seqs)
        rows = []
        for sequence in seqs:
            embeds = host.request_embeds(sequence)
            if embeds is None:
                ids = mx.array([list(sequence.token_ids)], dtype=mx.int32)
                row = host.embed_tokens(ids)[0]
            else:
                row = embeds
            pad = max_len - int(row.shape[0])
            if pad > 0:
                zeros = mx.zeros((pad, int(row.shape[1])), dtype=row.dtype)
                row = mx.concatenate([zeros, row], axis=0)
            rows.append(row)
        return mx.stack(rows, axis=0)

    def sample(
        self,
        host: ARStepHost,
        seqs: list[Any],
        logits: Any,
        temperatures: Any,
    ) -> list[int]:
        sampler = host.custom_sampler(seqs)
        if sampler is None:
            states = host.states

            def sampler(rows: Any, temps: Any) -> Any:
                return _sample_mlx_default(self._mx, seqs, states, rows, temps)

        return host.runner.sample(logits, temperatures, sampler=sampler).tolist()

    def step(self, host: ARStepHost, seqs: list[Any]) -> list[tuple[str, Any, Any]]:
        runner = host.runner
        self._filter(host)
        is_prefill = seqs[0].is_prefill
        runner.set_context(is_prefill=is_prefill)
        input_ids, positions = (
            runner.prepare_prefill(seqs) if is_prefill else runner.prepare_decode(seqs)
        )
        inputs_embeds = self._pack_embeds(host, seqs) if is_prefill else None
        temperatures = runner.prepare_sample(seqs)
        logits = _forward(runner, input_ids, positions, is_prefill, inputs_embeds)
        host.on_forward(seqs, is_prefill)
        token_ids = self.sample(host, seqs, logits, temperatures)
        effective_ids = host.advance_states(
            seqs,
            token_ids,
            is_prefill,
            logits,
            per_sequence_decode=False,
        )
        if is_prefill:
            self._cache_sequences.extend(seqs)
        runner.reset_context()
        host.scheduler.postprocess(seqs, effective_ids)
        self._filter(host)
        return host.take_finished(seqs)

    def reset(self, host: ARStepHost) -> None:
        """Drop every cached row: the stage dropped its requests."""
        self._cache_sequences.clear()
        self._filter(host)

    def _filter(self, host: ARStepHost) -> None:
        runner = host.runner
        if not self._cache_sequences:
            runner.filter_cache_rows([])
            return
        keep_indices = [
            index
            for index, sequence in enumerate(self._cache_sequences)
            if sequence in host.scheduler.running
        ]
        if len(keep_indices) == len(self._cache_sequences):
            return
        runner.filter_cache_rows(keep_indices)
        self._cache_sequences = [self._cache_sequences[index] for index in keep_indices]


__all__ = ["DenseARExecution", "PagedARExecution"]
