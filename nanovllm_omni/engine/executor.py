"""PipelineExecutor: one background engine loop around ``PipelineRunner``.

``PipelineRunner`` is deliberately synchronous and not reentrant. A single
daemon thread owns every call into it: callers enqueue requests, wait on
per-request ``Future`` objects, and the loop admits requests then advances
the pipeline one step at a time. This mirrors vllm-omni's single engine
event loop instead of having every caller poll a step method under a
coarse lock.

``run_many`` and ``submit_many`` enqueue their whole batch atomically before
waking the loop, so a batching stage sees every request in one step.
``stream_many`` enqueues the batch once and yields each completion as it
returns, which is the contract ``AsyncOmni.generate`` needs.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

from nanovllm_omni.config.params import OmniEngineArgs, SamplingParams
from nanovllm_omni.config.registry import DeployConfig, PipelineConfig
from nanovllm_omni.engine.runner import PipelineRunner


@dataclass
class _Submission:
    request_id: str
    prompt: Any
    sampling: SamplingParams | None
    modal: dict[str, Any] | None
    arrival_time: float
    future: Future[tuple[Any, dict[str, float]]]


def _fail(future: Future[tuple[Any, dict[str, float]]], exc: BaseException) -> None:
    if not future.done():
        future.set_exception(exc)


class PipelineExecutor:
    """Single-loop async wrapper around one ``PipelineRunner``."""

    def __init__(
        self,
        pipeline: PipelineConfig,
        deploy: DeployConfig,
        args: OmniEngineArgs,
    ) -> None:
        self._runner = PipelineRunner(pipeline, deploy, args)
        self._condition = threading.Condition()
        self._incoming: deque[_Submission] = deque()
        self._outstanding: dict[str, Future[tuple[Any, dict[str, float]]]] = {}
        self._closed = False
        self._thread = threading.Thread(
            target=self._engine_loop,
            name="pipeline-engine-loop",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        """Stop the engine loop; callers waiting on requests receive an error."""
        with self._condition:
            self._closed = True
            outstanding = list(self._outstanding.values())
            self._outstanding.clear()
            self._incoming.clear()
            self._condition.notify_all()
        error = RuntimeError("executor is closed")
        for future in outstanding:
            _fail(future, error)
        self._thread.join(timeout=5)

    # -- request submission -------------------------------------------------

    def _submit(
        self,
        prompt: Any,
        sampling: SamplingParams | None,
        modal: dict[str, Any] | None,
    ) -> Future[tuple[Any, dict[str, float]]]:
        return self._submit_batch([prompt], [sampling], [modal])[0]

    def _submit_batch(
        self,
        prompts: list[Any],
        samplings: list[SamplingParams | None],
        modals: list[dict[str, Any] | None] | None,
    ) -> list[Future[tuple[Any, dict[str, float]]]]:
        if modals is None:
            modals = [None] * len(prompts)
        pairs = list(zip(prompts, samplings, modals, strict=True))
        now = time.monotonic()
        submissions: list[_Submission] = []
        futures: list[Future[tuple[Any, dict[str, float]]]] = []
        for prompt, sampling, modal in pairs:
            request_id = uuid.uuid4().hex
            future: Future[tuple[Any, dict[str, float]]] = Future()
            submissions.append(_Submission(request_id, prompt, sampling, modal, now, future))
            futures.append(future)
        with self._condition:
            if self._closed:
                raise RuntimeError("executor is closed")
            for submission in submissions:
                self._incoming.append(submission)
                self._outstanding[submission.request_id] = submission.future
            if submissions:
                self._condition.notify_all()
        return futures

    # -- engine loop --------------------------------------------------------

    def _engine_loop(self) -> None:
        while True:
            with self._condition:
                while not self._incoming and not self._runner.has_unfinished() and not self._closed:
                    self._condition.wait()
                if self._closed:
                    batch: list[_Submission] = []
                    closed = True
                else:
                    closed = False
                    batch = list(self._incoming)
                    self._incoming.clear()
            if closed:
                self._shutdown_runner()
                return
            if batch:
                self._admit(batch)
            if not self._runner.has_unfinished():
                continue
            try:
                finished = self._runner.step()
            except BaseException as exc:  # noqa: BLE001 - fail every waiter
                self._fail_outstanding(exc)
                continue
            self._deliver(finished)

    def _shutdown_runner(self) -> None:
        with self._condition:
            outstanding = list(self._outstanding.values())
            self._outstanding.clear()
            self._incoming.clear()
        if self._runner.has_unfinished():
            self._runner.retire_all()
        error = RuntimeError("executor is closed")
        for future in outstanding:
            _fail(future, error)

    def _admit(self, batch: list[_Submission]) -> None:
        for submission in batch:
            try:
                self._runner.add_request(
                    submission.prompt,
                    submission.sampling,
                    request_id=submission.request_id,
                    modal=submission.modal,
                    arrival_time=submission.arrival_time,
                )
            except BaseException as exc:  # noqa: BLE001 - propagate to callers
                self._runner.retire_all()
                self._fail_outstanding(exc)
                return

    def _deliver(self, finished: list[Any]) -> None:
        for item in finished:
            with self._condition:
                future = self._outstanding.pop(item.request_id, None)
            if future is not None:
                future.set_result((item.payload, item.stage_ms))

    def _fail_outstanding(self, exc: BaseException) -> None:
        with self._condition:
            futures = list(self._outstanding.values())
            self._outstanding.clear()
            self._incoming.clear()
        for future in futures:
            _fail(future, exc)

    # -- caller APIs --------------------------------------------------------

    def run(
        self,
        prompt: str,
        sampling: SamplingParams | None = None,
        *,
        modal: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, float]]:
        """Submit one request and block until its result is ready."""
        return self._submit(prompt, sampling, modal).result()

    def run_many(
        self,
        prompts: list[Any],
        samplings: list[SamplingParams | None],
        modals: list[dict[str, Any] | None] | None = None,
    ) -> list[tuple[Any, dict[str, float]]]:
        """Submit the whole batch atomically and return results in order."""
        futures = self._submit_batch(prompts, samplings, modals)
        return [future.result() for future in futures]

    async def submit(
        self,
        prompt: str,
        sampling: SamplingParams | None = None,
        *,
        modal: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, float]]:
        """Submit one request and await its ``(payload, stage_ms)``."""
        future = self._submit(prompt, sampling, modal)
        return await asyncio.wrap_future(future)

    async def submit_many(
        self,
        prompts: list[Any],
        samplings: list[SamplingParams | None],
        modals: list[dict[str, Any] | None] | None = None,
    ) -> list[tuple[Any, dict[str, float]]]:
        """Submit several requests together and await all of them."""
        futures = self._submit_batch(prompts, samplings, modals)
        loop = asyncio.get_running_loop()
        return list(
            await asyncio.gather(*(asyncio.wrap_future(future, loop=loop) for future in futures))
        )

    async def stream_many(
        self,
        prompts: list[Any],
        samplings: list[SamplingParams | None],
        modals: list[dict[str, Any] | None] | None = None,
    ) -> AsyncIterator[tuple[Any, dict[str, float]]]:
        """Submit one batch and yield each request as it completes."""
        futures = self._submit_batch(prompts, samplings, modals)
        loop = asyncio.get_running_loop()
        waiters = [asyncio.wrap_future(future, loop=loop) for future in futures]
        for waiter in asyncio.as_completed(waiters):
            yield await waiter


__all__ = ["PipelineExecutor"]
