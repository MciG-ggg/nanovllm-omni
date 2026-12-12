"""HTTP request queue drained by one thread that owns the engine."""

from __future__ import annotations

import json
import queue
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from nanovllm_omni.config.params import OmniPromptType, SamplingParams

from .openai_responses import chat_completion

# One thinker decode step is a few milliseconds. 8 ms is long enough for a
# second request that is already on the socket to land in the same
# ``generate`` call, and short enough that an idle request does not sit
# for a full step. 8 matches the CUDA-graph buckets 1/2/4/8.
DEFAULT_BATCH_WINDOW_MS = 8.0
DEFAULT_MAX_BATCH = 8


@dataclass
class QueuedRequest:
    """One parsed request waiting for the drain thread."""

    prompt: OmniPromptType
    model: str
    prompt_tokens: int
    enqueued_at: float
    done: threading.Event
    result: dict[str, Any] | None = None
    error: BaseException | None = None


def _stage_means(rows: list[dict]) -> str:
    """Mean per-stage residency, in pipeline order."""
    parts = []
    for name in ("thinker", "talker", "code2wav"):
        values = [float(row[name]) for row in rows if isinstance(row, dict) and name in row]
        if values:
            parts.append(f"{name}_ms={sum(values) / len(values):.3f}")
    return " ".join(parts)


class BatchGate:
    """HTTP threads enqueue; one drain thread owns ``engine.generate``."""

    def __init__(
        self,
        engine: Any,
        sampling: SamplingParams,
        *,
        window_ms: float = DEFAULT_BATCH_WINDOW_MS,
        max_batch: int = DEFAULT_MAX_BATCH,
        log_path: Path | None = None,
    ) -> None:
        if window_ms < 0:
            raise ValueError("window_ms must be >= 0")
        if max_batch < 1:
            raise ValueError("max_batch must be >= 1")
        self._engine = engine
        self._sampling = sampling
        self._window_s = window_ms / 1000.0
        self._max_batch = max_batch
        self._queue: queue.Queue[QueuedRequest | None] = queue.Queue()
        self._log_path = log_path
        self._log_lock = threading.Lock()
        self._step_idx = 0
        self._histogram: Counter[int] = Counter()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._drain, name="omni-drain", daemon=True)
        self._thread.start()

    def submit(self, prompt: OmniPromptType, model: str, prompt_tokens: int) -> dict[str, Any]:
        """Enqueue one request and wait for its ChatCompletion body."""
        item = QueuedRequest(prompt, model, prompt_tokens, perf_counter(), threading.Event())
        self._queue.put(item)
        item.done.wait()
        if item.error is not None:
            raise item.error
        assert item.result is not None
        return item.result

    def close(self) -> None:
        """Stop the drain thread. In-flight requests fail instead of hanging."""
        self._stop.set()
        self._queue.put(None)
        self._thread.join(timeout=5)

    def histogram(self) -> dict[int, int]:
        """How many ``generate`` calls ran at each batch size."""
        return dict(sorted(self._histogram.items()))

    def _write(self, line: str) -> None:
        print(line, flush=True)
        if self._log_path is None:
            return
        with self._log_lock, self._log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _take(self, block_s: float) -> QueuedRequest | None:
        """Pop one request. A stop sentinel returns None and latches stop."""
        try:
            nxt = self._queue.get_nowait() if block_s <= 0 else self._queue.get(timeout=block_s)
        except queue.Empty:
            return None
        if nxt is None:
            self._stop.set()
            return None
        return nxt

    def _collect(self, first: QueuedRequest) -> list[QueuedRequest]:
        """Batch the idle-drain backlog, then wait out the open window."""
        # Window starts at drain-idle; see nanovllm_omni/serving/README.md.
        batch = [first]
        while len(batch) < self._max_batch:
            nxt = self._take(0)
            if nxt is None:
                break
            batch.append(nxt)
        deadline = perf_counter() + self._window_s
        while len(batch) < self._max_batch and not self._stop.is_set():
            timeout = deadline - perf_counter()
            if timeout <= 0:
                break
            nxt = self._take(timeout)
            if nxt is None:
                break
            batch.append(nxt)
        return batch

    def _drain(self) -> None:
        while not self._stop.is_set():
            item = self._queue.get()
            if item is None:
                break
            self._run(self._collect(item))

    def _run(self, batch: list[QueuedRequest]) -> None:
        started = perf_counter()
        admit_wait_ms = (started - batch[0].enqueued_at) * 1000.0
        waiting = self._queue.qsize()
        try:
            outputs = self._engine.generate(
                [item.prompt for item in batch], sampling_params=self._sampling
            )
        except BaseException as exc:
            for item in batch:
                item.error = exc
                item.done.set()
            self._record(len(batch), waiting, (perf_counter() - started) * 1000.0, admit_wait_ms)
            return
        elapsed_ms = (perf_counter() - started) * 1000.0
        if len(outputs) != len(batch):
            error = RuntimeError(f"engine returned {len(outputs)} outputs for {len(batch)} prompts")
            for item in batch:
                item.error = error
                item.done.set()
        else:
            stage_rows = []
            for item, output in zip(batch, outputs, strict=True):
                try:
                    payload = output.to_dict()
                    custom = payload.get("custom_output") or {}
                    stage_rows.append(custom.get("stage_ms") or {})
                    item.result = chat_completion(payload, item.model, item.prompt_tokens)
                except BaseException as exc:
                    item.error = exc
                item.done.set()
            self._record(len(batch), waiting, elapsed_ms, admit_wait_ms, _stage_means(stage_rows))
            return
        self._record(len(batch), waiting, elapsed_ms, admit_wait_ms, "")

    def _record(
        self,
        batch_size: int,
        waiting: int,
        ttft_ms: float,
        admit_wait_ms: float,
        stage_ms: str = "",
    ) -> None:
        # ``running`` is this call. ``generate`` does not return until the
        # batch finishes, so the gate has no scheduler queue to read.
        # ``ttft_ms`` is that same wait: this server does not stream, so the
        # first byte it can write is the finished body.
        self._step_idx += 1
        self._histogram[batch_size] += 1
        line = (
            f"step_idx={self._step_idx} batch_size={batch_size} waiting={waiting} "
            f"running={batch_size} ttft_ms={ttft_ms:.3f} admit_wait_ms={admit_wait_ms:.3f}"
        )
        if stage_ms:
            line = f"{line} {stage_ms}"
        self._write(line)

    def write_histogram(self) -> None:
        """One closing line, same stream as the per-step records."""
        self._write("batch_size_histogram " + json.dumps(self.histogram()))
