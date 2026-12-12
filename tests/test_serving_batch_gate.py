"""HTTP admission is per request; one drain thread steps the engine."""

from __future__ import annotations

import threading
import time

from nanovllm_omni.config.params import SamplingParams
from nanovllm_omni.serving.batch_gate import BatchGate


class _Output:
    def __init__(self, prompt: str) -> None:
        self.prompt = prompt

    def to_dict(self) -> dict:
        return {
            "multimodal_output": {
                "audio": self.prompt,
                "audio_metadata": {"format": "wav"},
            }
        }


class _StepEngine:
    """Fake step engine: ``release`` decides when a step completes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, str] = {}
        self._next = 0
        self.step_sizes: list[int] = []
        self.step_times: list[float] = []
        self.max_pending = 0
        self.release = threading.Event()

    def submit(self, prompt, sampling=None) -> str:
        with self._lock:
            request_id = f"r{self._next}"
            self._next += 1
            self._pending[request_id] = prompt
            self.max_pending = max(self.max_pending, len(self._pending))
        return request_id

    def has_unfinished(self) -> bool:
        with self._lock:
            return bool(self._pending)

    def step(self) -> list[tuple[str, _Output]]:
        self.step_times.append(time.perf_counter())
        if not self.release.is_set():
            return []
        with self._lock:
            pending, self._pending = self._pending, {}
            self.step_sizes.append(len(pending))
        return [(request_id, _Output(prompt)) for request_id, prompt in pending.items()]


def test_concurrent_submits_share_the_engine_before_the_first_check() -> None:
    engine = _StepEngine()
    gate = BatchGate(engine, SamplingParams())
    results: dict[str, dict] = {}
    errors: list[BaseException] = []

    def _send(prompt: str) -> None:
        try:
            results[prompt] = gate.submit(prompt, "m", 1)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_send, args=(f"p{index}",)) for index in range(4)]
    for thread in threads:
        thread.start()
    deadline = time.perf_counter() + 2
    while engine.max_pending < 4 and time.perf_counter() < deadline:
        time.sleep(0.005)
    engine.release.set()
    for thread in threads:
        thread.join(timeout=3)
    gate.close()

    assert errors == []
    assert engine.max_pending == 4
    assert engine.step_sizes == [4]
    assert results["p0"]["choices"][0]["message"]["audio"]["data"] == "p0"
    assert results["p3"]["choices"][0]["message"]["audio"]["data"] == "p3"
    assert sum(gate.concurrency_histogram().values()) == 4


def test_each_request_gets_its_own_result() -> None:
    engine = _StepEngine()
    engine.release.set()
    gate = BatchGate(engine, SamplingParams())

    first = gate.submit("alpha", "m", 1)
    second = gate.submit("beta", "m", 7)
    gate.close()

    assert first["choices"][0]["message"]["audio"]["data"] == "alpha"
    assert second["choices"][0]["message"]["audio"]["data"] == "beta"
    assert first["usage"]["prompt_tokens"] == 1
    assert second["usage"]["prompt_tokens"] == 7


def test_default_window_is_zero_and_steps_immediately() -> None:
    engine = _StepEngine()
    engine.release.set()
    gate = BatchGate(engine, SamplingParams())

    started = time.perf_counter()
    gate.submit("now", "m", 1)
    delay = engine.step_times[0] - started
    gate.close()

    assert gate._window_s == 0.0
    # The idle wait is event-driven, so a submit must not sit out a poll
    # period: the next step starts well below the old 8 ms window.
    assert delay < 0.02


def test_explicit_window_delays_the_next_step() -> None:
    engine = _StepEngine()
    engine.release.set()
    gate = BatchGate(engine, SamplingParams(), window_ms=100)

    started = time.perf_counter()
    gate.submit("later", "m", 1)
    delay = engine.step_times[0] - started
    gate.close()

    assert delay >= 0.08
