"""The HTTP drain batches concurrent requests and serves them in order."""

from __future__ import annotations

import threading
import time

from nanovllm_omni.config.params import SamplingParams
from nanovllm_omni.serving.batch_gate import BatchGate


class _Output:
    def __init__(self, prompt: str) -> None:
        self.prompt = prompt

    def to_dict(self) -> dict:
        return {"multimodal_output": {"audio": "QQ==", "audio_metadata": {"format": "wav"}}}


class _Engine:
    def __init__(self) -> None:
        self.calls: list[list] = []
        self.release = threading.Event()

    def generate(self, prompts, sampling_params=None):
        self.calls.append(list(prompts))
        self.release.wait(timeout=2)
        return [_Output(prompt) for prompt in prompts]


def test_concurrent_submits_share_one_generate() -> None:
    engine = _Engine()
    gate = BatchGate(engine, SamplingParams(), window_ms=50, max_batch=8)
    errors: list[BaseException] = []
    bodies: list[dict] = []

    def _send(prompt: str) -> None:
        try:
            bodies.append(gate.submit(prompt, "m", 1))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_send, args=(f"p{index}",)) for index in range(4)]
    for thread in threads:
        thread.start()
    deadline = time.perf_counter() + 1
    while len(engine.calls) == 0 and time.perf_counter() < deadline:
        time.sleep(0.01)
    engine.release.set()
    for thread in threads:
        thread.join(timeout=2)
    gate.close()

    assert errors == []
    assert engine.calls == [["p0", "p1", "p2", "p3"]]
    assert len(bodies) == 4
    assert gate.histogram() == {4: 1}


def test_a_full_batch_does_not_wait_out_the_window() -> None:
    engine = _Engine()
    gate = BatchGate(engine, SamplingParams(), window_ms=500, max_batch=2)

    def _send(prompt: str) -> None:
        gate.submit(prompt, "m", 1)

    threads = [threading.Thread(target=_send, args=(prompt,)) for prompt in ("a", "b", "c")]
    for thread in threads:
        thread.start()
    deadline = time.perf_counter() + 0.3
    while len(engine.calls) == 0 and time.perf_counter() < deadline:
        time.sleep(0.005)
    assert engine.calls == [["a", "b"]]
    engine.release.set()
    for thread in threads:
        thread.join(timeout=2)
    gate.close()
    assert engine.calls == [["a", "b"], ["c"]]


def test_a_backlog_that_arrives_during_generate_is_one_batch() -> None:
    engine = _Engine()
    gate = BatchGate(engine, SamplingParams(), window_ms=30, max_batch=8)
    first = threading.Thread(target=gate.submit, args=("held", "m", 1))
    first.start()
    deadline = time.perf_counter() + 1
    while len(engine.calls) == 0 and time.perf_counter() < deadline:
        time.sleep(0.01)
    for prompt in ("a", "b", "c"):
        threading.Thread(target=gate.submit, args=(prompt, "m", 1)).start()
    time.sleep(0.05)
    engine.release.set()
    deadline = time.perf_counter() + 2
    while len(engine.calls) < 2 and time.perf_counter() < deadline:
        time.sleep(0.01)
    first.join(timeout=2)
    gate.close()

    assert engine.calls[0] == ["held"]
    assert engine.calls[1] == ["a", "b", "c"]
