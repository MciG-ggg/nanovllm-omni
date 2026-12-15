"""Generic autoregressive stage holding a persistent fork ``Scheduler`` and runner."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from nanovllm_omni.config.params import ModalPayload
from nanovllm_omni.engine.admission import AdmissionScheduler, PrefillAdmissionPolicy
from nanovllm_omni.engine.ar_execution import ARExecution, ARStepData
from nanovllm_omni.engine.prefix_cache import install_multimodal_prefix_cache
from nanovllm_omni.engine.sampling import SamplingSpec, fork_temperature
from nanovllm_omni.engine.stage_engine import StageEngine, StageRequest


@dataclass
class _ARSeqState:
    """Mutable per-sequence state tracked across incremental steps."""

    request: Any
    generated: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class ARRequest:
    """Per-request inputs handed to ``ARStage``."""

    token_ids: list[int]
    max_tokens: int
    temperature: float
    top_p: float = 1.0
    top_k: int = -1
    repetition_penalty: float = 1.0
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
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        self._runner = stage_runner
        self._execution = execution
        self._sampler = execution.sampler
        self._admission_policy = PrefillAdmissionPolicy.from_extra(extra)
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
            sched = AdmissionScheduler(
                self._runner.config,
                mixed_batch=self._execution.scheduler_mixed_batch,
                policy=self._admission_policy,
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
        arrival_time: float | None = None,
    ) -> Any:
        """Admit one prepared ``ARRequest`` into the persistent scheduler."""
        from nanovllm.engine.sequence import Sequence
        from nanovllm.sampling_params import SamplingParams as ForkSamplingParams

        fork_temp = fork_temperature(request.temperature)
        sequence = Sequence(
            request.token_ids,
            ForkSamplingParams(
                temperature=fork_temp,
                max_tokens=request.max_tokens,
                ignore_eos=True,
            ),
        )
        if arrival_time is not None:
            sequence.arrival_time = arrival_time
        if request.inputs_embeds is not None:
            self._image_sequences.add(sequence)
        self._scheduler.add(sequence)
        self._sampler.track(
            sequence,
            SamplingSpec(
                temperature=float(request.temperature),
                top_p=float(request.top_p),
                top_k=int(request.top_k),
                repetition_penalty=float(request.repetition_penalty),
                seed=request.seed,
            ),
        )
        self._ar_requests[sequence] = request
        self._states[sequence] = self._make_state(
            request if state_request is None else state_request
        )
        self._request_ids[sequence] = request_id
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
            pending = self._normalize_request(self._pending[0])
            prepared = self.prepare_ar_request(
                pending.payload,
                pending.sampling,
                modal=pending.modal,
            )
            self._pending.popleft()
            self.enqueue_ar(
                prepared,
                pending.request_id,
                state_request=prepared.extra or prepared,
                arrival_time=pending.arrival_time,
            )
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
                self._sampler.release(sequence)
                self._image_sequences.discard(sequence)
            sched.running.clear()
            sched.waiting.clear()
        self._execution.reset()
        return request_ids

    def __call__(self, payload: Any, sampling: Any) -> Any:
        """Run one synchronous request on the persistent scheduler when idle."""
        if self.has_pending():
            raise RuntimeError("cannot run synchronous call while AR requests are in flight")
        try:
            self.add_request(StageRequest("__sync__", payload, sampling))
            result: Any = None
            while self.has_pending():
                for _request_id, output in self.step():
                    result = output
            return result
        except Exception:
            self.drop_pending()
            raise

    # -- step collaborators ------------------------------------------------

    def embed_tokens(self, token_ids: Any) -> Any:
        """Text embeddings in the backend's array framework."""
        raise NotImplementedError("this model family does not embed text tokens on this path")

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
            self._sampler.release(sequence)
            self._image_sequences.discard(sequence)
            finished.append((request_id, state.request, state))
        return finished

    # -- subclass hooks ----------------------------------------------------

    def prepare_ar_request(
        self,
        payload: Any,
        sampling: Any,
        *,
        modal: ModalPayload | None = None,
    ) -> ARRequest:
        """Encode one stage request into an ``ARRequest``."""
        raise NotImplementedError

    def format_ar_output(self, request: Any, state: _ARSeqState) -> Any:
        """Convert one finished sequence state into the stage output."""
        raise NotImplementedError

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
