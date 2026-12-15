"""Module-level test factory functions for tuple-based StageConfig tests.

``StageConfig.stage_factory`` and ``process_input`` use module/attribute
tuples instead of direct callables. Tests therefore keep module-level
factory functions that can be resolved by ``resolve_stage_factory``.

Conventions:
  - Generic, stateless factories live alongside this docstring
    (``thinker_simple``, ``talker_simple``, ``code2wav_simple``,
    ``executor_simple``, ``diffusion_dit``).
  - Every stage factory returns a ``StageEngine``. The stubs below serve
    one request per step unless they say otherwise.
  - Per-test state observation uses a shared module-level slot keyed by
    string. Tests that share a slot MUST call its reset helper at the top
    of the test body so the captured state is fresh. Pytest runs tests
    sequentially by default, so the slot pattern is sufficient.
  - The ``identity_process_input`` and ``bridge_process_input`` are
    reusable tuple-registration targets for ``StageConfig.process_input``.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from nanovllm_omni.engine.stage_engine import StageEngine

# ---------------------------------------------------------------------------
# Generic (no-state) stage factories
# ---------------------------------------------------------------------------


class _FakeStage(StageEngine):
    """Stage stub: runs ``fn(payload, sampling)`` for one request."""

    def __init__(self, fn: Any) -> None:
        super().__init__()
        self._fn = fn

    def __call__(self, payload: Any, sampling: Any) -> Any:
        return self._fn(payload, sampling)


def thinker_simple(deploy: Any, args: Any) -> Any:
    """Stage 0 stub: returns ``f"th|{payload}"``."""
    return _FakeStage(lambda payload, sampling: f"th|{payload}")


def talker_simple(deploy: Any, args: Any) -> Any:
    """Stage 1 stub: returns ``f"tk|{payload}"``."""
    return _FakeStage(lambda payload, sampling: f"tk|{payload}")


def code2wav_simple(deploy: Any, args: Any) -> Any:
    """Stage 2 stub: identity pass-through (same shape as the real CODEC)."""
    return _FakeStage(lambda payload, sampling: payload)


class TextTerminal:
    text = "terminal text"


def model_aware_factory(deploy: Any, args: Any, model_class: Any = None) -> Any:
    """Factory that exposes the class supplied by the model registry."""
    return _FakeStage(lambda payload, sampling: model_class)


def text_terminal_factory(deploy: Any, args: Any) -> Any:
    """Factory returning a wrapper-shaped text terminal output."""
    return _FakeStage(lambda payload, sampling: TextTerminal())


def executor_simple(deploy: Any, args: Any) -> Any:
    """Single-stage async-executor stub: ``f"out({payload})"``."""
    return _FakeStage(lambda payload, sampling: f"out({payload})")


# ---------------------------------------------------------------------------
# Generic process_input hooks (tuple-registration targets)
# ---------------------------------------------------------------------------


def identity_process_input(payload: Any, prompt: str) -> Any:
    """Identity bridge hook used by ``StageConfig.process_input``."""
    return payload


def bridge_process_input(payload: Any, prompt: str) -> Any:
    """Bridge hook: prepends ``"br|"`` to ``payload`` for tests that
    want to observe that ``process_input`` ran between stages."""
    return f"br|{payload}"


def raising_process_input(payload: Any, prompt: str) -> Any:
    """Bridge hook that fails, to pin the failure path inside ``_advance``."""
    raise ValueError("bridge exploded")


# ---------------------------------------------------------------------------
# Capture slots: shared state holders for the tuple-registered factories below.
# Each slot is ``(list, reset, snapshot)`` -- the factories write to the list,
# tests call reset/snapshot around the operation under test.
# ---------------------------------------------------------------------------


def _make_slot():
    """Build one capture slot: a backing list plus paired reset/snapshot closures."""
    items: list = []

    def reset() -> None:
        items.clear()

    def snapshot() -> list:
        return list(items)

    return items, reset, snapshot


_captures, reset_captures, get_captures = _make_slot()
_factory_observations, reset_factory_observations, get_factory_observations = _make_slot()
_log, reset_log, get_log = _make_slot()
_diffusion_log, reset_diffusion_log, get_diffusion_log = _make_slot()
_batch_sizes, reset_batch_sizes, get_batch_sizes = _make_slot()


class _BatchingStage(StageEngine):
    """Stage stub that serves its whole queue in one step and records the size."""

    def step(self) -> list[tuple[str, Any]]:
        if not self._pending:
            return []
        batch = list(self._pending)
        self._pending.clear()
        _batch_sizes.append(len(batch))
        return [(request.request_id, f"b|{request.payload}") for request in batch]


def batching_simple(deploy: Any, args: Any) -> Any:
    """One-stage stub whose backend batches across requests."""
    return _BatchingStage()


class _IncrementalStage(StageEngine):
    """Stage stub that holds in-flight work across steps.

    Every step re-selects its batch from whatever is in flight, so a
    request added after the first step shows up in a later batch.
    """

    steps_per_request = 3

    def __init__(self) -> None:
        super().__init__()
        self._active: dict[str, int] = {}
        self._payloads: dict[str, Any] = {}
        self.batch_sizes: list[int] = []

    def has_pending(self) -> bool:
        return bool(self._pending) or bool(self._active)

    def step(self) -> list[tuple[str, Any]]:
        while self._pending:
            request = self._pending.popleft()
            self._active[request.request_id] = self.steps_per_request
            self._payloads[request.request_id] = request.payload
        if not self._active:
            return []
        self.batch_sizes.append(len(self._active))
        finished = []
        for request_id in list(self._active):
            self._active[request_id] -= 1
            if self._active[request_id] == 0:
                del self._active[request_id]
                finished.append((request_id, f"done|{self._payloads.pop(request_id)}"))
        return finished


def incremental_simple(deploy: Any, args: Any) -> Any:
    """One-stage stub that advances every in-flight request each step."""
    return _IncrementalStage()


class _StaggeredStage(StageEngine):
    """Finish ``fast`` in one step and every other payload after three steps."""

    def __init__(self) -> None:
        super().__init__()
        self._active: dict[str, tuple[int, Any]] = {}

    def has_pending(self) -> bool:
        return bool(self._pending) or bool(self._active)

    def step(self) -> list[tuple[str, Any]]:
        while self._pending:
            request = self._pending.popleft()
            steps = 1 if request.payload == "fast" else 3
            self._active[request.request_id] = (steps, request.payload)
        finished = []
        for request_id in list(self._active):
            remaining, payload = self._active[request_id]
            remaining -= 1
            if remaining <= 0:
                del self._active[request_id]
                finished.append((request_id, f"out({payload})"))
            else:
                self._active[request_id] = (remaining, payload)
        return finished


def staggered_simple(deploy: Any, args: Any) -> Any:
    """One-stage stub that lets a fast request finish before a slow one."""
    return _StaggeredStage()


_blocking_stages: list[Any] = []


def reset_blocking_stages() -> None:
    _blocking_stages.clear()


def get_blocking_stage() -> Any:
    return _blocking_stages[-1] if _blocking_stages else None


class _BlockingStage(StageEngine):
    """Stage stub that blocks until its test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, payload: Any, sampling: Any) -> Any:
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise RuntimeError("blocking stage timed out")
        return f"out({payload})"


def blocking_simple(deploy: Any, args: Any) -> Any:
    """One-stage stub whose in-flight step can be held for close tests."""
    stage = _BlockingStage()
    _blocking_stages.append(stage)
    return stage


class _OverlapStage(StageEngine):
    """Stage stub that records the deepest overlap it observed."""

    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.max_depth = 0
        self._guard = threading.Lock()

    def __call__(self, payload: Any, sampling: Any) -> Any:
        with self._guard:
            self.depth += 1
            self.max_depth = max(self.max_depth, self.depth)
        time.sleep(0.002)
        with self._guard:
            self.depth -= 1
        return f"out({payload})"


def overlap_stage(deploy: Any, args: Any) -> Any:
    """One-stage stub whose overlap is observable from the test."""
    return _OverlapStage()


class _RaisingStage(StageEngine):
    """Stage stub that fails while holding a request."""

    def __call__(self, payload: Any, sampling: Any) -> Any:
        raise RuntimeError("stage exploded")


def raising_simple(deploy: Any, args: Any) -> Any:
    """One-stage stub used to pin the failure path."""
    return _RaisingStage()


def observing_factory(deploy: Any, args: Any) -> Any:
    _factory_observations.append((deploy, args))
    return _FakeStage(lambda payload, sampling: payload)


def capturing_simple(deploy: Any, args: Any) -> Any:
    """Capturing factory: appends every ``sampling`` to a shared list.

    Tests that want to observe the ``SamplingParams`` seen by the runner
    call ``reset_captures()`` first and ``get_captures()`` after.
    """

    def capture(payload: Any, sampling: Any) -> Any:
        _captures.append(sampling)
        return payload

    return _FakeStage(capture)


def logged_thinker(deploy: Any, args: Any) -> Any:
    def forward(payload: Any, sampling: Any) -> Any:
        _log.append(("thinker", payload, sampling))
        return f"{payload}->thinker"

    return _FakeStage(forward)


def logged_talker(deploy: Any, args: Any) -> Any:
    def forward(payload: Any, sampling: Any) -> Any:
        _log.append(("talker", payload, sampling))
        return f"{payload}->talker"

    return _FakeStage(forward)


def logged_code2wav(deploy: Any, args: Any) -> Any:
    def forward(payload: Any, sampling: Any) -> Any:
        _log.append(("code2wav", payload, sampling))
        return f"{payload}->code2wav"

    return _FakeStage(forward)


class _LoggedDiffusionPipeline:
    """Fake DiffusionPipeline that logs calls and returns a constant."""

    supports_step_execution = True

    def __init__(self, log_target: list) -> None:
        self._log = log_target

    def prepare_encode(self, request: Any, sampling: Any = None) -> Any:
        from nanovllm_omni.diffusion.interface import StepState

        return StepState(
            request_id="test",
            latents=0.0,
            encoder_hidden_states=None,
            metadata={"num_steps": 1},
        )

    def denoise_step(self, state: Any, *, step: int, num_steps: int) -> Any:
        return 0.1

    def step_scheduler(self, state: Any, noise_pred: Any) -> None:
        state.latents = state.latents + noise_pred

    def post_decode(self, state: Any) -> Any:
        from nanovllm_omni.diffusion.interface import DiffusionOutput

        self._log.append(("dit", state.latents, None))
        return DiffusionOutput(images=["video"], finished=True)


def logged_diffusion(deploy: Any, args: Any) -> Any:
    """Diffusion (single-stage) factory: returns a ``DiffusionRunner``."""
    from nanovllm_omni.diffusion.runner import DiffusionRunner

    return DiffusionRunner(_LoggedDiffusionPipeline(_diffusion_log))
