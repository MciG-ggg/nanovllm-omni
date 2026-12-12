"""Per-request admission for the step-driven engine.

``submit`` admits a request straight into the pipeline engine and waits on
its own Future. One drain thread owns ``step()`` and resolves completed
requests; there is no gate-level "batch" to collect.

The optional window delays the next step after a new arrival. The default
is 0: a request is admitted by the next step, matching vLLM's engine loop.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from nanovllm_omni.config.params import OmniPromptType, SamplingParams

from .openai_responses import chat_completion

DEFAULT_BATCH_WINDOW_MS = 0.0
DEFAULT_MAX_BATCH = 8


@dataclass
class QueuedRequest:
    """One HTTP request, from admission to its Future result."""

    prompt: OmniPromptType
    model: str
    prompt_tokens: int
    enqueued_at: float
    admitted_at: float | None = None


def _stage_means(rows: list[dict]) -> str:
    """Mean per-stage residency, in pipeline order."""
    parts = []
    for name in ("thinker", "talker", "code2wav"):
        values = [float(row[name]) for row in rows if isinstance(row, dict) and name in row]
        if values:
            parts.append(f"{name}_ms={sum(values) / len(values):.3f}")
    return " ".join(parts)


class BatchGate:
    """HTTP threads submit; one drain thread steps the engine."""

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
        # Legacy cap: at most this many requests are in flight at once.
        # A step's size is the scheduler's ``max_num_seqs``, not this value.
        self._slots = threading.BoundedSemaphore(max_batch)
        self._lock = threading.Lock()
        self._pending: dict[str, tuple[QueuedRequest, Future[dict[str, Any]]]] = {}
        self._first_pending_at: float | None = None
        self._log_path = log_path
        self._log_lock = threading.Lock()
        self._step_idx = 0
        self._histogram: Counter[int] = Counter()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._drain, name="omni-drain", daemon=True)
        self._thread.start()

    def submit(self, prompt: OmniPromptType, model: str, prompt_tokens: int) -> dict[str, Any]:
        """Admit one request and wait for its ChatCompletion body."""
        item = QueuedRequest(prompt, model, prompt_tokens, perf_counter())
        future: Future[dict[str, Any]] = Future()
        self._slots.acquire()
        try:
            request_id = self._engine.submit(prompt, self._sampling)
        except BaseException:
            self._slots.release()
            raise
        item.admitted_at = perf_counter()
        with self._lock:
            self._pending[request_id] = (item, future)
            if self._first_pending_at is None:
                self._first_pending_at = perf_counter()
            stopped = self._stop.is_set()
        if stopped:
            with self._lock:
                self._pending.pop(request_id, None)
            self._slots.release()
            raise RuntimeError("batch gate closed")
        self._wake.set()
        return future.result()

    def close(self) -> None:
        """Stop the drain thread. In-flight requests fail instead of hanging."""
        self._stop.set()
        self._fail_pending(RuntimeError("batch gate closed"))
        self._wake.set()
        self._thread.join(timeout=5)

    def histogram(self) -> dict[int, int]:
        """Completed requests per in-flight concurrency, not per step size."""
        return self.concurrency_histogram()

    def concurrency_histogram(self) -> dict[int, int]:
        """How many completed requests saw each in-flight concurrency."""
        return dict(sorted(self._histogram.items()))

    def write_histogram(self) -> None:
        """One closing line, same stream as the per-request records."""
        self._write("concurrency_histogram " + json.dumps(self.concurrency_histogram()))

    def _write(self, line: str) -> None:
        print(line, flush=True)
        if self._log_path is None:
            return
        with self._log_lock, self._log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _drain(self) -> None:
        while not self._stop.is_set():
            if not self._engine.has_unfinished():
                with self._lock:
                    self._first_pending_at = None
                self._wake.wait(0.05)
                self._wake.clear()
                continue
            if self._window_s > 0:
                with self._lock:
                    since = self._first_pending_at
                if since is not None:
                    remaining = self._window_s - (perf_counter() - since)
                    if remaining > 0:
                        time.sleep(remaining)
                        continue
            try:
                finished = self._engine.step()
            except BaseException as exc:
                self._fail_pending(exc)
                continue
            for request_id, output in finished:
                self._finish(request_id, output, len(finished))
            if not finished:
                time.sleep(0.001)

    def _finish(self, request_id: str, output: Any, finished_count: int) -> None:
        with self._lock:
            entry = self._pending.pop(request_id, None)
            in_flight = len(self._pending)
            self._first_pending_at = None
        if entry is None:
            return
        item, future = entry
        stage: dict[str, float] = {}
        try:
            payload = output.to_dict()
            custom = payload.get("custom_output") or {}
            body = chat_completion(payload, item.model, item.prompt_tokens)
            stage = custom.get("stage_ms") or {}
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result(body)
        finally:
            self._slots.release()
        admit_wait_ms = (
            0.0 if item.admitted_at is None else (item.admitted_at - item.enqueued_at) * 1000.0
        )
        self._record(
            request_id,
            item,
            finished_count,
            in_flight,
            admit_wait_ms,
            _stage_means([stage]),
        )

    def _fail_pending(self, exc: BaseException) -> None:
        with self._lock:
            pending, self._pending = self._pending, {}
            self._first_pending_at = None
        for _item, future in pending.values():
            future.set_exception(exc)
            self._slots.release()

    def _record(
        self,
        request_id: str,
        item: QueuedRequest,
        finished_count: int,
        in_flight: int,
        admit_wait_ms: float,
        stage_ms: str = "",
    ) -> None:
        # ``ttft_ms`` is submission-to-body: this server does not stream, so
        # the first byte it can write is the finished body. ``batch_size``
        # is the number of requests *completed* in this step, not the step's
        # batch size (the ``sched`` lines carry that). ``running`` is the
        # requests still in flight right after this completion.
        self._step_idx += 1
        self._histogram[in_flight] += 1
        ttft_ms = (perf_counter() - item.enqueued_at) * 1000.0
        line = (
            f"step_idx={self._step_idx} request={request_id} "
            f"batch_size={finished_count} waiting=0 running={in_flight} "
            f"ttft_ms={ttft_ms:.3f} admit_wait_ms={admit_wait_ms:.3f}"
        )
        if stage_ms:
            line = f"{line} {stage_ms}"
        self._write(line)
