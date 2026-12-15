"""MiniMind-O thinker hooks on ``ARStage`` and the ``ThinkerDecodeSession`` compatibility facade."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from nanovllm_omni.engine.ar_stage import ARRequest, ARStage, _ARSeqState

from .bridge import recapture_bridge_minimind


@dataclass
class ThinkerSeqState(_ARSeqState):
    """MiniMind-only per-sequence state on top of the engine's base fields."""

    bridge_hidden: Any = None
    text_state: Any = None
    text_finished: bool = False
    emitted_filler: bool = False
    content_len: int | None = None


@dataclass(frozen=True)
class ThinkerDecode:
    """Per-request inputs for one thinker decode."""

    token_ids: list[int]
    max_tokens: int
    temperature: float
    repetition_penalty: float = 1.05
    top_p: float = 1.0
    seed: int | None = None
    stop_hit: Callable[[list[int]], bool] | None = None


@dataclass
class ThinkerDecoded:
    """Per-request outputs of one thinker decode."""

    generated: list[int]
    bridge_hidden: Any
    text_state: Any


@dataclass(frozen=True)
class _MlxSampling:
    """The sampling fields the backend's MLX sampler reads."""

    top_p: float
    extra: dict[str, Any]
    seed: int | None = None


def sampler_with_rp(scheduled: list[Any], states: dict[Any, _ARSeqState]) -> Any:
    """Vendor sampler for one CUDA step: last row, penalty, top-p, multinomial."""

    def sampler(logits: Any, temperatures: Any) -> Any:
        import torch

        from nanovllm_omni.backend.sampling import filter_logits_torch

        sampled = []
        for position, sequence in enumerate(scheduled):
            state = states[sequence]
            logits_i = filter_logits_torch(
                logits[position, :],
                sequence.token_ids,
                temperature=float(temperatures[position]),
                repetition_penalty=state.request.repetition_penalty,
                top_p=state.request.top_p,
            )
            probs = torch.softmax(logits_i, dim=-1)
            if state.rng is None:
                state.rng = torch.Generator(device=logits.device)
                if state.request.seed is not None:
                    state.rng.manual_seed(int(state.request.seed))
                else:
                    state.rng.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
            sampled.append(torch.multinomial(probs, 1, generator=state.rng).view(-1))
        return torch.cat(sampled)

    return sampler


def collect_bridge_torch(runner: Any, seqs: list[Any], states: dict[Any, _ARSeqState]) -> None:
    """Append this step's packed bridge rows (``num_scheduled_tokens`` per sequence)."""
    import torch

    bridge = runner.bridge_hidden()
    offset = 0
    for sequence in seqs:
        width = sequence.num_scheduled_tokens
        if bridge is not None:
            rows = bridge[offset : offset + width].detach().clone()
            state = states[sequence]
            state.bridge_hidden = (
                rows if state.bridge_hidden is None else torch.cat([state.bridge_hidden, rows], 0)
            )
        offset += width


def advance_thinker_token(
    sequence: Any,
    state: _ARSeqState,
    sampled_id: int,
    position: int,
    is_prefill: bool,
    logits: Any,
    *,
    per_sequence_decode: bool,
    eos_id: int | None,
    enter_token: int,
    pad_token: int,
    talker_tail: int,
    mlx_helper: Any,
) -> int:
    """Apply vendor post-EOS filler clocking, text_state capture, and stop rules."""
    if state.text_finished:
        effective = pad_token if state.emitted_filler else enter_token
        state.emitted_filler = True
    else:
        effective = sampled_id
        if sampled_id == eos_id:
            state.text_finished = True
            state.content_len = len(state.generated)
    state.generated.append(effective)
    update_text_state = not sequence.is_prefill if per_sequence_decode else not is_prefill
    if update_text_state:
        state.text_state = (
            mlx_helper.text_state(logits, position)
            if mlx_helper is not None
            else logits[position].detach()
        )
    if state.request.stop_hit is not None and state.request.stop_hit(state.generated):
        sequence.max_tokens = sequence.num_completion_tokens + 1
    if (
        state.text_finished
        and state.content_len is not None
        and len(state.generated) >= state.content_len + talker_tail
    ):
        sequence.max_tokens = sequence.num_completion_tokens + 1
    return effective


def build_thinker_decoded(runner: Any, state: _ARSeqState, mlx_helper: Any) -> ThinkerDecoded:
    """Re-capture full-sequence bridge rows and package ``ThinkerDecoded``."""
    full_ids = list(state.request.token_ids) + list(state.generated)
    if mlx_helper is not None:
        bridge_hidden = mlx_helper.bridge(full_ids, state.bridge_hidden)
    else:
        bridge_hidden = recapture_bridge_minimind(runner, full_ids, state.bridge_hidden)
    return ThinkerDecoded(
        generated=state.generated,
        bridge_hidden=bridge_hidden,
        text_state=state.text_state,
    )


def as_ar_request(request: ThinkerDecode) -> ARRequest:
    return ARRequest(
        token_ids=request.token_ids,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        ignore_eos=True,
        seed=request.seed,
        stop_hit=request.stop_hit,
        extra=request,
    )


def track_mlx_thinker(mlx_helper: Any, sequence: Any, request: ThinkerDecode) -> None:
    if mlx_helper is None:
        return
    mlx_helper.track(
        sequence,
        _MlxSampling(
            top_p=request.top_p,
            extra={"repetition_penalty": request.repetition_penalty},
            seed=request.seed,
        ),
    )


class ThinkerStageHooks:
    """The MiniMind-specific hooks shared by the stage and the session facade."""

    _mlx: Any
    _enter_token: int
    _pad_token: int
    _talker_tail: int

    def _make_state(self, request: Any) -> ThinkerSeqState:
        return ThinkerSeqState(request=request)

    def _on_sequence_added(self, sequence: Any, request: ARRequest) -> None:
        track_mlx_thinker(self._mlx, sequence, request.extra)

    def on_forward(self, seqs: list[Any], is_prefill: bool) -> None:
        if self._mlx is not None:
            self._mlx.collect_bridge(seqs, is_prefill, self._states)
        else:
            collect_bridge_torch(self._runner, seqs, self._states)

    def custom_sampler(self, seqs: list[Any]) -> Any | None:
        if self._mlx is not None:
            return self._mlx.make_sampler(seqs)
        return sampler_with_rp(seqs, self._states)

    def partial_chunk_token(self) -> int:
        return self._pad_token

    def advance_token(
        self,
        sequence: Any,
        state: ThinkerSeqState,
        sampled_id: int,
        position: int,
        is_prefill: bool,
        logits: Any,
        per_sequence_decode: bool,
    ) -> int:
        return advance_thinker_token(
            sequence,
            state,
            sampled_id,
            position,
            is_prefill,
            logits,
            per_sequence_decode=per_sequence_decode,
            eos_id=self._eos_id,
            enter_token=self._enter_token,
            pad_token=self._pad_token,
            talker_tail=self._talker_tail,
            mlx_helper=self._mlx,
        )


class ThinkerDecodeSession(ThinkerStageHooks, ARStage):
    """Thin ``ARStage`` facade for direct session callers (benchmarks and tests)."""

    def __init__(
        self,
        stage_runner: Any,
        *,
        backend: str,
        eos_id: int | None = None,
        enter_token: int = 0,
        pad_token: int = 0,
        talker_tail: int = 8,
    ) -> None:
        super().__init__()
        self._enter_token = enter_token
        self._pad_token = pad_token
        self._talker_tail = talker_tail
        from nanovllm_omni.backend import get_backend

        from .mlx_decode import MiniMindMlxFamily

        backend_obj = get_backend(backend)
        family = MiniMindMlxFamily()
        self._mlx = backend_obj.make_decode_helper(stage_runner, family)
        if eos_id is None:
            eos_id = getattr(stage_runner.config, "eos", None)
        if eos_id is None and self._mlx is not None:
            eos_id = self._mlx.eos_id(stage_runner)

        self._init_ar(
            stage_runner,
            execution=backend_obj.make_ar_execution(stage_runner),
            eos_id=eos_id,
        )

    def add(self, request: ThinkerDecode, request_id: str) -> None:
        """Queue one ``ThinkerDecode``; it joins the batch on the next step."""
        self.enqueue_ar(as_ar_request(request), request_id, state_request=request)

    def step(self) -> list[tuple[str, ThinkerDecode, ThinkerDecoded]]:
        """Run one ``ARStage`` round and return finished ``(id, request, decoded)``."""
        if not self.has_work():
            return []
        if self._mlx is None:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        return [
            (request_id, request, build_thinker_decoded(self._runner, state, self._mlx))
            for request_id, request, state in self.step_ar()
        ]


def _drain_session(
    session: ThinkerDecodeSession, requests: list[ThinkerDecode]
) -> list[ThinkerDecoded]:
    request_ids = [str(index) for index in range(len(requests))]
    for request, request_id in zip(requests, request_ids, strict=True):
        session.add(request, request_id)
    results: dict[str, ThinkerDecoded] = {}
    while session.has_work():
        for request_id, _, decoded in session.step():
            results[request_id] = decoded
    return [results[request_id] for request_id in request_ids]


def decode_minimind(
    stage_runner: Any,
    requests: list[ThinkerDecode],
    *,
    eos_id: int | None = None,
    enter_token: int = 0,
    pad_token: int = 0,
    talker_tail: int = 8,
) -> list[ThinkerDecoded]:
    """Drain one isolated ``ThinkerDecodeSession`` for ``requests``."""
    if not requests:
        return []
    session = ThinkerDecodeSession(
        stage_runner,
        backend="torch",
        eos_id=eos_id,
        enter_token=enter_token,
        pad_token=pad_token,
        talker_tail=talker_tail,
    )
    return _drain_session(session, requests)
