"""Generic autoregressive stage holding a persistent fork ``Scheduler`` and runner."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from nanovllm_omni.engine.ar_execution import ARExecution, ARStepData
from nanovllm_omni.engine.prefix_cache import install_multimodal_prefix_cache
from nanovllm_omni.engine.stage_engine import StageEngine, StageRequest


@dataclass
class _ARSeqState:
    """Mutable per-sequence state tracked across incremental steps."""

    request: Any
    generated: list[int] = field(default_factory=list)
    rng: Any = None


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


class ARStage(StageEngine):
    """Autoregressive stage with a persistent fork ``Scheduler`` and runner."""

    def _init_ar(
        self,
        stage_runner: Any,
        *,
        execution: ARExecution,
        eos_id: int | None = None,
    ) -> None:
        self._runner = stage_runner
        self._execution = execution
        self._eos_id = getattr(stage_runner.config, "eos", None) if eos_id is None else eos_id
        self._scheduler_inst: Any = None
        self._states: dict[Any, _ARSeqState] = {}
        self._ar_requests: dict[Any, ARRequest] = {}
        self._request_ids: dict[Any, str] = {}
        self._image_sequences: set[Any] = set()
        self._batch_sizes: Counter[int] = Counter()
        self._execution.reset()

    @property
    def runner(self) -> Any:
        """The backend runner this stage drives."""
        return self._runner

    @property
    def scheduler(self) -> Any:
        """The persistent fork scheduler (built on first use)."""
        return self._scheduler

    @property
    def _scheduler(self) -> Any:
        if self._scheduler_inst is None:
            from nanovllm.engine.scheduler import Scheduler

            sched = Scheduler(
                self._runner.config,
                mixed_batch=self._execution.scheduler_mixed_batch,
            )
            install_multimodal_prefix_cache(sched, self._image_sequences.__contains__)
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
        self._states[sequence] = self._make_state(
            request if state_request is None else state_request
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
        result = self._execution.step(
            ARStepData(
                seqs=seqs,
                request_embeds={
                    sequence: self._ar_requests[sequence].inputs_embeds for sequence in seqs
                },
                states=self._states,
                custom_sampler=self.custom_sampler(seqs),
                running=tuple(self._scheduler.running),
                embed_tokens=self.embed_tokens,
            )
        )
        self.on_forward(result.seqs, result.is_prefill)
        effective_ids = self.advance_states(
            result.seqs,
            result.token_ids,
            result.is_prefill,
            result.logits,
            per_sequence_decode=result.per_sequence_decode,
        )
        self._scheduler.postprocess(result.seqs, effective_ids)
        self._execution.prune(self._scheduler.running)
        return self.take_finished(result.seqs)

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
        self._execution.reset()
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

    # -- step collaborators ------------------------------------------------

    @property
    def states(self) -> dict[Any, _ARSeqState]:
        """Per-sequence state, read by the execution's default sampler."""
        return self._states

    def request_embeds(self, seq: Any) -> Any | None:
        """Per-request multimodal embeddings, or None for text-only."""
        return self._ar_requests[seq].inputs_embeds

    def embed_tokens(self, token_ids: Any) -> Any:
        """Text embeddings in the backend's array framework."""
        raise NotImplementedError("this model family does not embed text tokens on this path")

    def custom_sampler(self, seqs: list[Any]) -> Any | None:
        """Optional family sampler ``(logits, temperatures) -> token_ids``."""
        return None

    def _make_state(self, request: Any) -> _ARSeqState:
        """Per-sequence state object; families with extra fields override this."""
        return _ARSeqState(request=request)

    def advance_states(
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
                effective_ids.append(self.partial_chunk_token())
                continue
            state = self._states[sequence]
            effective = self.advance_token(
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

    def take_finished(self, seqs: list[Any]) -> list[tuple[str, Any, _ARSeqState]]:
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

    def _on_sequence_added(self, sequence: Any, request: ARRequest) -> None:
        pass

    def on_forward(self, seqs: list[Any], is_prefill: bool) -> None:
        pass

    def partial_chunk_token(self) -> int:
        return 0

    def advance_token(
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
]
