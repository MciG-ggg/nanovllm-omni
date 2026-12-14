"""Generic autoregressive stage holding a persistent fork ``Scheduler`` and runner."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from nanovllm_omni.engine.stage_engine import StageEngine, StageRequest

# The fork rejects temperature <= 1e-10. Below this threshold a request is
# greedy and must not touch the RNG (bf16 ties would otherwise flip at random).
_GREEDY_TEMPERATURE = 1e-10


@dataclass(frozen=True)
class ARRequest:
    """Per-request inputs handed to ``ARStage``."""

    token_ids: list[int]
    max_tokens: int
    temperature: float
    # Only top_p is honored by the default samplers. top_k is not
    # implemented on this path, so it is deliberately absent instead of
    # being accepted and silently dropped.
    top_p: float = 1.0
    ignore_eos: bool = False
    seed: int | None = None
    stop_hit: Callable[[list[int]], bool] | None = None
    inputs_embeds: Any = None  # [T, hidden] for multimodal prompts, or None
    extra: Any = None


@dataclass
class _ARSeqState:
    """Mutable per-sequence state tracked across incremental steps."""

    request: Any
    generated: list[int] = field(default_factory=list)
    generator: Any = None
    mlx_key: Any = None
    bridge_hidden: Any = None
    text_state: Any = None
    text_finished: bool = False
    emitted_filler: bool = False
    content_len: int | None = None


def _install_image_cache_guard(block_manager: Any, image_sequences: set[Any]) -> None:
    """Skip prefix-cache hashing and hits for multimodal sequences."""
    orig_can_allocate = block_manager.can_allocate
    orig_hash_blocks = block_manager.hash_blocks

    def can_allocate(seq: Any) -> int:
        if seq in image_sequences:
            return 0 if len(block_manager.free_block_ids) >= seq.num_blocks else -1
        return orig_can_allocate(seq)

    def hash_blocks(seq: Any) -> None:
        if seq in image_sequences:
            return
        orig_hash_blocks(seq)

    block_manager.can_allocate = can_allocate
    block_manager.hash_blocks = hash_blocks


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


class ARStage(StageEngine):
    """Autoregressive stage with a persistent fork ``Scheduler`` and runner."""

    def _init_ar(
        self,
        stage_runner: Any,
        *,
        backend: str,
        eos_id: int | None = None,
    ) -> None:
        if backend not in ("torch", "ascend", "mlx", "mlx-vlm"):
            raise ValueError(
                f"unknown AR backend {backend!r}; expected 'torch', 'ascend', 'mlx', or 'mlx-vlm'"
            )
        self._runner = stage_runner
        self._ar_backend = backend
        self._is_mlx = backend in ("mlx", "mlx-vlm")
        self._mixed_batch = backend == "torch"
        self._eos_id = getattr(stage_runner.config, "eos", None) if eos_id is None else eos_id
        self._scheduler_inst: Any = None
        self._states: dict[Any, _ARSeqState] = {}
        self._ar_requests: dict[Any, ARRequest] = {}
        self._request_ids: dict[Any, str] = {}
        self._image_sequences: set[Any] = set()
        self._mlx_cache_sequences: list[Any] = []
        self._batch_sizes: Counter[int] = Counter()
        if self._is_mlx and hasattr(self._runner, "filter_cache_rows"):
            self._runner.filter_cache_rows([])

    @property
    def _scheduler(self) -> Any:
        if self._scheduler_inst is None:
            from nanovllm.engine.scheduler import Scheduler

            sched = Scheduler(self._runner.config, mixed_batch=self._mixed_batch)
            if not self._is_mlx:
                _install_image_cache_guard(sched.block_manager, self._image_sequences)
            self._scheduler_inst = sched
        return self._scheduler_inst

    @property
    def batch_size_histogram(self) -> Counter[int]:
        """How many scheduler steps ran at each batch size."""
        return self._batch_sizes

    def has_work(self) -> bool:
        """Whether the scheduler still holds waiting or running sequences."""
        return self._scheduler_inst is not None and not self._scheduler_inst.is_finished()

    def has_pending(self) -> bool:
        """Queued requests plus sequences already admitted into the scheduler."""
        return bool(self._pending) or self.has_work()

    def active_request_ids(self) -> list[str]:
        """Ids of every request currently waiting or running in the scheduler."""
        if self._scheduler_inst is None:
            return []
        sequences = (*self._scheduler_inst.waiting, *self._scheduler_inst.running)
        return [self._request_ids[sequence] for sequence in sequences]

    def enqueue_ar(
        self,
        request: ARRequest,
        request_id: str,
        *,
        state_request: Any = None,
    ) -> Any:
        """Admit one prepared ``ARRequest`` into the persistent scheduler."""
        from nanovllm.engine.sequence import Sequence
        from nanovllm.sampling_params import SamplingParams as ForkSamplingParams

        fork_temp = max(float(request.temperature), 1e-5)
        sequence = Sequence(
            request.token_ids,
            ForkSamplingParams(
                temperature=fork_temp,
                max_tokens=request.max_tokens,
                ignore_eos=True,
            ),
        )
        if request.inputs_embeds is not None:
            self._image_sequences.add(sequence)
        self._scheduler.add(sequence)
        self._ar_requests[sequence] = request
        self._states[sequence] = _ARSeqState(
            request=request if state_request is None else state_request
        )
        self._request_ids[sequence] = request_id
        self._on_sequence_added(sequence, request)
        return sequence

    def step_ar(self) -> list[tuple[str, Any, _ARSeqState]]:
        """Run one ``schedule()`` round and return finished ``(id, request, state)``."""
        if not self.has_work():
            return []
        seqs = self._scheduler.schedule()
        self._batch_sizes[len(seqs)] += 1
        if self._is_mlx:
            return self._step_mlx(seqs)
        return self._step_torch(seqs)

    def step(self) -> list[tuple[str, Any]]:
        """Admit queued requests, advance one scheduler step, format finished outputs."""
        while self._pending:
            request = self._pending[0]
            prepared = self.prepare_ar_request(request.payload, request.sampling)
            self._pending.popleft()
            self.enqueue_ar(prepared, request.request_id, state_request=prepared.extra or prepared)
        if not self.has_work():
            return []
        finished = self.step_ar()
        return [
            (request_id, self.format_ar_output(request, state))
            for request_id, request, state in finished
        ]

    def drop_pending(self) -> list[str]:
        """Drop queued and in-flight requests while keeping the scheduler alive."""
        request_ids = super().drop_pending()
        sched = self._scheduler_inst
        if sched is not None:
            for sequence in (*sched.running, *sched.waiting):
                request_id = self._request_ids.pop(sequence, None)
                if request_id is not None and request_id not in request_ids:
                    request_ids.append(request_id)
                if sequence.block_table:
                    sched.block_manager.deallocate(sequence)
                self._states.pop(sequence, None)
                self._ar_requests.pop(sequence, None)
                self._image_sequences.discard(sequence)
            sched.running.clear()
            sched.waiting.clear()
        self._mlx_cache_sequences.clear()
        if self._is_mlx and hasattr(self._runner, "filter_cache_rows"):
            self._runner.filter_cache_rows([])
        return request_ids

    def __call__(self, payload: Any, sampling: Any) -> Any:
        """Run one synchronous request on the persistent scheduler when idle."""
        if self.has_pending():
            raise RuntimeError("cannot run synchronous call while AR requests are in flight")
        self.add_request(StageRequest("__sync__", payload, sampling))
        result: Any = None
        while self.has_pending():
            for _request_id, output in self.step():
                result = output
        return result

    # -- execution paths ---------------------------------------------------

    def _forward_step(
        self, input_ids: Any, positions: Any, is_prefill: bool, inputs_embeds: Any | None
    ) -> Any:
        if inputs_embeds is None:
            return self._runner.forward(input_ids, positions, is_prefill)
        return self._runner.forward(input_ids, positions, is_prefill, inputs_embeds=inputs_embeds)

    def _step_torch(self, seqs: list[Any]) -> list[tuple[str, Any, _ARSeqState]]:
        if self._mixed_batch:
            input_ids, positions, is_prefill = self._runner.prepare_step(seqs)
        else:
            is_prefill = seqs[0].is_prefill
            input_ids, positions = (
                self._runner.prepare_prefill(seqs)
                if is_prefill
                else self._runner.prepare_decode(seqs)
            )
        inputs_embeds = self._pack_torch_embeds(seqs, input_ids) if is_prefill else None
        temperatures = self._runner.prepare_sample(seqs)
        logits = self._forward_step(input_ids, positions, is_prefill, inputs_embeds)
        self._on_forward_torch(seqs, is_prefill)
        sample_logits = (
            self._runner.select_sample_logits(seqs, logits) if self._mixed_batch else logits
        )
        token_ids = self._sample_torch(seqs, sample_logits, temperatures)
        effective_ids = self._advance_states(
            seqs, token_ids, is_prefill, sample_logits, per_sequence_decode=self._mixed_batch
        )
        self._scheduler.postprocess(seqs, effective_ids)
        self._runner.reset_context()
        return self._take_finished(seqs)

    def _pack_torch_embeds(self, seqs: list[Any], input_ids: Any) -> Any | None:
        """Pack ``[sum(width), hidden]`` embeds when any scheduled row needs multimodal embeds."""
        needs_embeds = any(
            (embeds := self._ar_requests[seq].inputs_embeds) is not None
            and seq.num_cached_tokens < embeds.shape[0]
            for seq in seqs
        )
        if not needs_embeds:
            return None

        import torch

        pieces = []
        offset = 0
        for sequence in seqs:
            start = sequence.num_cached_tokens
            width = sequence.num_scheduled_tokens
            end = start + width
            embeds = self._ar_requests[sequence].inputs_embeds
            if embeds is None or start >= embeds.shape[0]:
                pieces.append(self.embed_tokens_torch(input_ids[offset : offset + width]))
            elif end <= embeds.shape[0]:
                pieces.append(embeds[start:end])
            else:
                # A preempted multimodal sequence recomputes prompt embeds plus completion tokens.
                prompt_end = embeds.shape[0]
                tail_offset = offset + (prompt_end - start)
                pieces.append(embeds[start:prompt_end])
                pieces.append(self.embed_tokens_torch(input_ids[tail_offset : offset + width]))
            offset += width
        return torch.cat(pieces, dim=0)

    def _step_mlx(self, seqs: list[Any]) -> list[tuple[str, Any, _ARSeqState]]:
        import mlx.core as mx

        self._filter_mlx_cache()
        is_prefill = seqs[0].is_prefill
        self._runner.set_context(is_prefill=is_prefill)
        input_ids, positions = (
            self._runner.prepare_prefill(seqs) if is_prefill else self._runner.prepare_decode(seqs)
        )
        inputs_embeds = self._pack_mlx_embeds(mx, seqs) if is_prefill else None
        temperatures = self._runner.prepare_sample(seqs)
        logits = self._forward_step(input_ids, positions, is_prefill, inputs_embeds)
        self._on_forward_mlx(seqs, is_prefill)
        token_ids = self._sample_mlx(mx, seqs, logits, temperatures)
        effective_ids = self._advance_states(
            seqs, token_ids, is_prefill, logits, per_sequence_decode=False
        )
        if is_prefill:
            self._mlx_cache_sequences.extend(seqs)
        self._runner.reset_context()
        self._scheduler.postprocess(seqs, effective_ids)
        self._filter_mlx_cache()
        return self._take_finished(seqs)

    def _pack_mlx_embeds(self, mx: Any, seqs: list[Any]) -> Any | None:
        """Left-pad ``[B, max_len, hidden]`` embeds when any prefill row has multimodal embeds."""
        if all(self._ar_requests[seq].inputs_embeds is None for seq in seqs):
            return None
        if len(seqs) == 1:
            return self._ar_requests[seqs[0]].inputs_embeds

        max_len = max(len(sequence.token_ids) for sequence in seqs)
        rows = []
        for sequence in seqs:
            embeds = self._ar_requests[sequence].inputs_embeds
            if embeds is None:
                ids = mx.array([list(sequence.token_ids)], dtype=mx.int32)
                row = self.embed_tokens_mlx(ids)[0]
            else:
                row = embeds
            pad = max_len - int(row.shape[0])
            if pad > 0:
                zeros = mx.zeros((pad, int(row.shape[1])), dtype=row.dtype)
                row = mx.concatenate([zeros, row], axis=0)
            rows.append(row)
        return mx.stack(rows, axis=0)

    def _filter_mlx_cache(self) -> None:
        if not self._mlx_cache_sequences:
            self._runner.filter_cache_rows([])
            return
        keep_indices = [
            index
            for index, sequence in enumerate(self._mlx_cache_sequences)
            if sequence in self._scheduler.running
        ]
        if len(keep_indices) == len(self._mlx_cache_sequences):
            return
        self._runner.filter_cache_rows(keep_indices)
        self._mlx_cache_sequences = [self._mlx_cache_sequences[index] for index in keep_indices]

    def _advance_states(
        self,
        seqs: list[Any],
        token_ids: list[int],
        is_prefill: bool,
        logits: Any,
        *,
        per_sequence_decode: bool,
    ) -> list[int]:
        effective_ids: list[int] = []
        for position, (sequence, sampled_id) in enumerate(zip(seqs, token_ids, strict=True)):
            if sequence.num_cached_tokens + sequence.num_scheduled_tokens < sequence.num_tokens:
                effective_ids.append(self._partial_chunk_token())
                continue
            state = self._states[sequence]
            effective = self._advance_token(
                sequence,
                state,
                sampled_id,
                position,
                is_prefill,
                logits,
                per_sequence_decode,
            )
            effective_ids.append(effective)
        return effective_ids

    def _take_finished(self, seqs: list[Any]) -> list[tuple[str, Any, _ARSeqState]]:
        finished: list[tuple[str, Any, _ARSeqState]] = []
        for sequence in seqs:
            if not sequence.is_finished:
                continue
            request_id = self._request_ids.pop(sequence)
            state = self._states.pop(sequence)
            self._ar_requests.pop(sequence, None)
            self._image_sequences.discard(sequence)
            finished.append((request_id, state.request, state))
        return finished

    # -- subclass hooks ----------------------------------------------------

    def prepare_ar_request(self, payload: Any, sampling: Any) -> ARRequest:
        """Encode one stage request into an ``ARRequest``."""
        raise NotImplementedError

    def format_ar_output(self, request: Any, state: _ARSeqState) -> Any:
        """Convert one finished sequence state into the stage output."""
        raise NotImplementedError

    def embed_tokens_torch(self, token_ids: Any) -> Any:
        """Text embeddings ``[N, hidden]`` for mixed/preempted torch steps."""
        return self._runner.model.model.text_model.embed_tokens(token_ids)

    def embed_tokens_mlx(self, token_ids: Any) -> Any:
        """Text embeddings ``[1, T, hidden]`` for mixed MLX prefill steps."""
        return self._runner.model.language_model.embed_tokens(token_ids)

    def _on_sequence_added(self, sequence: Any, request: ARRequest) -> None:
        pass

    def _on_forward_torch(self, seqs: list[Any], is_prefill: bool) -> None:
        pass

    def _on_forward_mlx(self, seqs: list[Any], is_prefill: bool) -> None:
        pass

    def _sample_torch(self, seqs: list[Any], logits: Any, temperatures: Any) -> list[int]:
        return self._runner.sample(
            logits,
            temperatures,
            sampler=lambda rows, temps: _sample_torch_default(seqs, self._states, rows, temps),
        ).tolist()

    def _sample_mlx(self, mx: Any, seqs: list[Any], logits: Any, temperatures: Any) -> list[int]:
        return self._runner.sample(
            logits,
            temperatures,
            sampler=lambda rows, temps: _sample_mlx_default(mx, seqs, self._states, rows, temps),
        ).tolist()

    def _partial_chunk_token(self) -> int:
        return 0

    def _advance_token(
        self,
        sequence: Any,
        state: _ARSeqState,
        sampled_id: int,
        position: int,
        is_prefill: bool,
        logits: Any,
        per_sequence_decode: bool,
    ) -> int:
        state.generated.append(sampled_id)
        request = self._ar_requests[sequence]
        stopped = not request.ignore_eos and self._eos_id is not None and sampled_id == self._eos_id
        if not stopped and request.stop_hit is not None:
            stopped = request.stop_hit(state.generated)
        if stopped:
            sequence.max_tokens = sequence.num_completion_tokens + 1
        return sampled_id


__all__ = [
    "ARRequest",
    "ARStage",
    "_ARSeqState",
    "_GREEDY_TEMPERATURE",
]
