"""The MiniMind talker stage: audio codes out of the thinker's bridge rows.

Split out of ``stage.py`` so both files stay under the size gate. The
thinker stage lives in ``stage.py``; the talker stage lives here, with the
family's talker contract in ``talker_recipe`` and the per-device runners in
``talker_torch`` / ``talker_mlx_runner``.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from nanovllm_omni.engine.stage_engine import StageEngine

from .stage import _stage_backend, resolve_model_path


@dataclass
class TalkerOutput:
    """Talker output: per-frame audio codes consumed by ``talker2code2wav``."""

    audio_codes: Any  # torch.Tensor [frames, 8]


@dataclass
class _TalkerRow:
    """One admitted talker request, stepped with its own RNG stream."""

    request_id: str
    bridge: Any  # [1, T, H]
    buf: Any  # [1, 8, start + steps]
    spk: Any
    start_pos: int
    num_steps: int
    temperature: float
    penalty: float
    generator: Any
    device: str
    codes: list[list[int]]
    stop_pos: list[int | None]
    frames: list[list[int]]
    cursor: int


class TalkerStage(StageEngine):
    """Stage 1 — dense steps share a batch; windowed KV still serves one request."""

    def __init__(self, deploy: Any, args: Any) -> None:
        super().__init__()
        cap = getattr(args, "max_num_seqs", None)
        self.max_num_seqs = 512 if cap is None else int(cap)
        if self.max_num_seqs < 1:
            raise ValueError(f"max_num_seqs must be >= 1, got {self.max_num_seqs}")
        self._active: deque[_TalkerRow] = deque()
        self._batch_sizes: Counter[int] = Counter()
        self.deploy = deploy
        self.args = args
        self._runner: Any = None
        # ADR 0020: the checkpoint stays as weights + parity reference. The
        # vendor class is the P1/P2 reference arm, not the default.
        extra = getattr(args, "extra", None) or {}
        self._impl = str(extra.get("talker_impl", "rewritten"))
        if self._impl not in ("rewritten", "vendor"):
            raise ValueError(
                f"unknown talker_impl {self._impl!r}; expected 'rewritten' or 'vendor'"
            )
        # ADR 0017 windowed KV stays opt-in until its parity gate is green on
        # CUDA (ADR 0022); the dense path is the one with a measured baseline.
        self._kv = str(extra.get("talker_kv", "dense"))
        if self._kv not in ("dense", "windowed"):
            raise ValueError(f"unknown talker_kv {self._kv!r}; expected 'dense' or 'windowed'")
        if self._kv == "windowed" and self._impl != "rewritten":
            raise ValueError("talker_kv='windowed' requires talker_impl='rewritten'")

    def _ensure_runner(self) -> Any:
        """Build the talker runner for the selected track."""
        if self._runner is not None:
            return self._runner

        from .bundle import _resolve_snapshot

        extra = getattr(self.args, "extra", None) or {}
        backend_name = _stage_backend(self.args, extra)
        dtype = getattr(self.args, "dtype", None) or "float16"
        from nanovllm_omni.backend import get_backend

        backend = get_backend(backend_name, dtype=dtype)
        if backend.capabilities.array_framework == "mlx":
            from .talker_mlx_runner import MlxTalkerRunner

            checkpoint = getattr(self.args, "model", None)
            if not checkpoint:
                raise ValueError("OmniEngineArgs.model is required to construct a StageRunner")
            model_path = resolve_model_path(backend, _resolve_snapshot(checkpoint), "talker")
            self._runner = MlxTalkerRunner(
                model_path,
                device="gpu",
                dtype=dtype,
                impl=self._impl,
                kv=self._kv,
            )
        elif backend.name == "torch":
            from ...backend.device import default_torch_device
            from .talker_torch import TorchTalkerRunner

            device = getattr(self.args, "device", None) or default_torch_device()
            model_path = resolve_model_path(
                backend,
                _resolve_snapshot(getattr(self.args, "model", None)),
                "talker",
            )
            self._runner = TorchTalkerRunner(
                model_path,
                device=device,
                dtype=dtype,
                impl=self._impl,
                kv=self._kv,
            )
        else:
            raise ValueError(f"no MiniMind talker runner for backend {backend_name!r}")
        return self._runner

    @property
    def batch_size_histogram(self) -> Counter[int]:
        """How many steps ran at each batch size."""
        return self._batch_sizes

    def has_pending(self) -> bool:
        """Queued requests plus the batch already in flight."""
        return bool(self._pending) or bool(self._active)

    def drop_pending(self) -> list[str]:
        """Forget queued and in-flight requests; returns their ids."""
        request_ids = super().drop_pending()
        request_ids.extend(state.request_id for state in self._active)
        self._active.clear()
        return request_ids

    def step(self) -> list[tuple[str, Any]]:
        """One dense token for the batch; windowed KV still runs one whole request."""
        runner = self._ensure_runner()
        if self._kv == "windowed" or not runner.supports_batched_dense:
            return super().step()
        room = self.max_num_seqs - len(self._active)
        while room > 0 and self._pending:
            state = self.begin(self._pending[0])
            self._pending.popleft()
            self._active.append(state)
            room -= 1
        if not self._active:
            return []
        states = list(self._active)
        self._batch_sizes[len(states)] += 1
        finished = set(self.advance(states, self.forward(self.build_batch(states))))
        done: list[tuple[str, Any]] = []
        staying: deque[_TalkerRow] = deque()
        for state in states:
            if state.request_id in finished:
                done.append((state.request_id, self.finish(state)))
            else:
                staying.append(state)
        self._active = staying
        return done

    def begin(self, request: Any) -> _TalkerRow:
        """Validate one payload and open its code buffer and generator."""
        import torch

        from .stage_processors import TalkerInputPayload
        from .talker_recipe import (
            AUDIO_PAD_TOKEN,
            AUDIO_REPETITION_PENALTY,
            AUDIO_VENDOR_TEMPERATURE,
            NUM_CODEBOOKS,
        )

        payload = request.payload
        sampling = request.sampling
        if not isinstance(payload, TalkerInputPayload):
            raise TypeError(
                f"TalkerStage expected TalkerInputPayload, got {type(payload).__name__}"
            )
        bridge = payload.bridge_states
        text_codes = list(payload.text_token_ids)
        if bridge is None or (isinstance(bridge, torch.Tensor) and bridge.numel() == 0):
            raise ValueError("TalkerStage received empty bridge hidden states")
        if not text_codes:
            raise ValueError("TalkerStage received empty text_token_ids")

        extra = getattr(sampling, "extra", None) or {}
        seed = getattr(sampling, "seed", None)
        temperature = float(extra.get("audio_temperature", AUDIO_VENDOR_TEMPERATURE))
        if temperature <= 1e-10:
            temperature = 1e-5
        watchdog_limit = int(extra["watchdog_limit"]) if extra.get("watchdog_limit") else None
        meta = dict(payload.metadata) if isinstance(payload.metadata, Mapping) else {}
        bridge_len = bridge.shape[-2]
        start_pos = int(meta.get("start_pos", len(payload.prompt_token_ids)))
        num_steps = int(meta.get("num_steps", bridge_len - start_pos))
        if watchdog_limit is not None:
            num_steps = min(num_steps, watchdog_limit)

        runner = self._ensure_runner()
        device = runner._device
        dtype = next(runner._model.parameters()).dtype
        generator = torch.Generator(device=device)
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(int(seed))
        return _TalkerRow(
            request_id=request.request_id,
            bridge=bridge.unsqueeze(0).to(device=device, dtype=dtype),
            buf=torch.full(
                (1, NUM_CODEBOOKS, start_pos + num_steps),
                AUDIO_PAD_TOKEN,
                dtype=torch.long,
                device=device,
            ),
            spk=payload.speaker_embedding,
            start_pos=start_pos,
            num_steps=num_steps,
            temperature=temperature,
            penalty=AUDIO_REPETITION_PENALTY,
            generator=generator,
            device=device,
            codes=[[] for _ in range(NUM_CODEBOOKS)],
            stop_pos=[None] * NUM_CODEBOOKS,
            frames=[],
            cursor=0,
        )

    def build_batch(self, states: list[Any]) -> tuple[Any, Any, Any]:
        """Stack this step's bridge and audio columns. Lengths must already match."""
        import torch

        from .talker_recipe import NUM_CODEBOOKS

        lengths = []
        for state in states:
            column = state.cursor - 1
            if column >= 0:
                filled = min(column, NUM_CODEBOOKS)
                if filled:
                    state.buf[0, :filled, state.start_pos + column] = torch.tensor(
                        [state.codes[index][column] for index in range(filled)],
                        dtype=torch.long,
                        device=state.device,
                    )
            lengths.append(state.start_pos + state.cursor)
        if len(set(lengths)) != 1:
            # Right-padding would move RoPE (``freqs_cos[:seq_len]``) and the mask.
            raise ValueError(f"talker batch rows have different sequence lengths: {lengths}")
        speakers = [state.spk for state in states]
        if len(states) > 1 and any(speaker is not None for speaker in speakers):
            raise ValueError("speaker embeddings are not stacked across a talker batch")
        seq_len = lengths[0]
        return (
            torch.cat([state.bridge[:, :seq_len, :] for state in states], dim=0),
            torch.cat([state.buf[:, :, :seq_len] for state in states], dim=0),
            speakers[0],
        )

    def forward(self, batch: Any) -> Any:
        """One dense talker forward for the stacked rows."""
        import torch

        bridge, codes, speaker = batch
        with torch.no_grad():
            return self._ensure_runner()._logits(bridge, codes, speaker, None)

    def advance(self, states: list[Any], result: Any) -> list[str]:
        """Sample each row from its own generator; return ids that stopped."""
        import torch

        from .talker_recipe import AUDIO_PAD_TOKEN, AUDIO_STOP_TOKEN, NUM_CODEBOOKS, can_emit_frame

        finished = []
        for row, state in enumerate(states):
            step = state.cursor
            audio_step = step - 1
            for index, logits in enumerate(result):
                if audio_step < index:
                    state.codes[index].append(AUDIO_PAD_TOKEN)
                    continue
                logits_i = logits[row, -1, :].clone() / state.temperature
                for previous in state.codes[index][-3:]:
                    logits_i[previous] /= state.penalty
                top_value, top_index = logits_i.topk(50)
                sampled = torch.multinomial(
                    torch.softmax(top_value, dim=-1), 1, generator=state.generator
                )
                code = top_index[sampled].item()
                state.codes[index].append(code)
                if state.stop_pos[index] is None and code >= 2048:
                    state.stop_pos[index] = len(state.codes[index]) - 1
            state.cursor += 1
            stopped = bool(state.codes[7]) and state.codes[7][-1] == AUDIO_STOP_TOKEN
            if not stopped and audio_step >= NUM_CODEBOOKS - 1:
                if can_emit_frame(state.stop_pos, step):
                    offset = step - (NUM_CODEBOOKS - 1)
                    state.frames.append(
                        [state.codes[index][offset + index] for index in range(NUM_CODEBOOKS)]
                    )
                else:
                    stopped = True
            if stopped or state.cursor >= state.num_steps:
                finished.append(state.request_id)
        return finished

    def finish(self, state: Any) -> TalkerOutput:
        """Pack the emitted frames into the stage output."""
        import torch

        from .talker_recipe import NUM_CODEBOOKS

        if not state.frames:
            codes = torch.zeros(0, NUM_CODEBOOKS, dtype=torch.long)
        else:
            codes = torch.tensor(state.frames, dtype=torch.long)
        return TalkerOutput(audio_codes=codes.cpu())

    def state_slice(self, request_id: str) -> Any:
        """This request's bridge, length ``T = bridge.shape[-2]``.

        The talker stores one bridge per request, one row per thinker position,
        so the slice is that whole bridge rather than a token-packed sub-range.
        """
        for state in self._active:
            if state.request_id == request_id:
                return state.bridge[0]
        raise KeyError(request_id)

    def __call__(self, payload: Any, sampling: Any) -> Any:
        """Run the Talker: AR decode audio codes from bridge hidden states.

        Mirrors ``MiniMindOmni.stream_generate`` (vendor model_omni.py):
        at each step we run one forward (full sequence), sample one
        code per codebook from the 8 returned logit tensors using the
        vendor's staggered schedule (``audio_codes[i]`` lags codebook
        ``i`` by one position), and stop once codebook 7 has emitted
        ``audio_stop_token``.

        Args:
            payload: TalkerInputPayload (from thinker2talker processor).
            sampling: SamplingParams with temperature, max_tokens.

        Returns:
            TalkerOutput with audio_codes [frames, 8] tensor.
        """
        import torch

        from .stage_processors import TalkerInputPayload
        from .talker_recipe import (
            AUDIO_REPETITION_PENALTY,
            AUDIO_VENDOR_TEMPERATURE,
            NUM_CODEBOOKS,
            TalkerRequest,
        )

        if not isinstance(payload, TalkerInputPayload):
            raise TypeError(
                f"TalkerStage expected TalkerInputPayload, got {type(payload).__name__}"
            )
        bridge = payload.bridge_states
        text_codes = list(payload.text_token_ids)
        if bridge is None or (isinstance(bridge, torch.Tensor) and bridge.numel() == 0):
            raise ValueError("TalkerStage received empty bridge hidden states")
        if not text_codes:
            raise ValueError("TalkerStage received empty text_token_ids")

        extra = getattr(sampling, "extra", None) or {}
        seed = getattr(sampling, "seed", None)
        # Audio temperature is taken from the vendor default (0.2); the
        # text ``sampling.temperature`` is for the thinker stage.
        temperature = float(extra.get("audio_temperature", AUDIO_VENDOR_TEMPERATURE))
        if temperature <= 1e-10:
            temperature = 1e-5
        # ``watchdog_limit`` caps the number of talker decode steps the
        # way upstream's ``talker_max_steps_after_last_thinker_token``
        # does; unset means "replay every generated thinker row".
        watchdog_limit = int(extra["watchdog_limit"]) if extra.get("watchdog_limit") else None

        # ``start_pos``/``num_steps`` arrive precomputed from thinker2talker
        # (prompt length / generated-row count); no second split here.
        meta = dict(payload.metadata) if isinstance(payload.metadata, Mapping) else {}
        bridge_len = bridge.shape[-2]
        start_pos = int(meta.get("start_pos", len(payload.prompt_token_ids)))
        num_steps = int(meta.get("num_steps", bridge_len - start_pos))
        if watchdog_limit is not None:
            num_steps = min(num_steps, watchdog_limit)

        runner = self._ensure_runner()
        frames = runner.generate(
            TalkerRequest(
                bridge=bridge,
                num_steps=num_steps,
                start_pos=start_pos,
                temperature=temperature,
                seed=seed,
                speaker_embedding=payload.speaker_embedding,
                repetition_penalty=AUDIO_REPETITION_PENALTY,
            )
        )

        # ``frames`` mirrors the vendor: one row per emitted frame, each row
        # is the diagonal ``audio_codes[i][step - 7 + i]``. Truncation is
        # not needed because only full 8-code rows are ever appended.
        if not frames:
            audio_codes_tensor = torch.zeros(0, NUM_CODEBOOKS, dtype=torch.long)
        else:
            audio_codes_tensor = torch.tensor(frames, dtype=torch.long)
        return TalkerOutput(audio_codes=audio_codes_tensor.cpu())


def _talker_stage(deploy: Any, args: Any) -> Any:
    """Stage 1 factory — the talker selected by ``extra["talker_impl"]``."""
    return TalkerStage(deploy, args)


__all__ = [
    "TalkerOutput",
    "TalkerStage",
    "_talker_stage",
]
