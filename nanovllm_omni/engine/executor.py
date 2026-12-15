"""PipelineExecutor: async wrapper around PipelineRunner.

Dispatches synchronous runner calls to a thread pool executor so that
multiple HTTP requests or ``AsyncOmni`` consumers can share a single GPU.
``max_concurrent=1`` by default (single GPU).

``submit_request`` / ``step_once`` expose the engine loop to the HTTP
layer: a request is admitted immediately and a single step advances
every request in flight. ``run_many`` is the batched convenience: it
puts every request in flight, then drains with one step at a time.

Design basis: 10-round grill session Q3 = (i). Sanity layer for HTTP and
AsyncOmni; the underlying model loading is synchronous.
"""

from __future__ import annotations

import asyncio
import functools
import threading
from collections.abc import AsyncIterator  # noqa: F401 (re-exported for callers)
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from nanovllm_omni.config.params import OmniEngineArgs, SamplingParams
from nanovllm_omni.config.registry import DeployConfig, PipelineConfig
from nanovllm_omni.engine.runner import PipelineRunner


class PipelineExecutor:
    """Async wrapper around a single ``PipelineRunner``."""

    def __init__(
        self,
        pipeline: PipelineConfig,
        deploy: DeployConfig,
        args: OmniEngineArgs,
        max_concurrent: int = 1,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        self._runner = PipelineRunner(pipeline, deploy, args)
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrent,
            thread_name_prefix="pipeline-runner",
        )
        # The runner keeps mutable in-flight state and is not reentrant, so
        # every entry point takes this lock. It is held per call, not across
        # a whole drain: requests submitted between steps are admitted by
        # the next step. ``max_concurrent`` bounds how many callers may
        # queue, not how many run at once.
        self._lock = threading.Lock()
        # Completions are buffered so the thread that owns a request can
        # collect it even when another caller's step finished it.
        self._completed: dict[str, Any] = {}

    def close(self) -> None:
        self._executor.shutdown(wait=False)

    def run(
        self,
        prompt: str,
        sampling: SamplingParams | None = None,
        *,
        modal: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, float]]:
        """Run one request on the calling thread (``Omni`` path)."""
        request_id = self.submit_request(prompt, sampling, modal=modal)
        while True:
            item, unfinished = self._take_completed_or_unfinished(request_id)
            if item is not None:
                return item.payload, item.stage_ms
            if not unfinished:
                raise RuntimeError(f"request {request_id!r} never finished")
            self.step_once()

    def submit_request(
        self,
        prompt: Any,
        sampling: SamplingParams | None = None,
        *,
        modal: dict[str, Any] | None = None,
    ) -> str:
        """Admit one request; returns its id. Safe to call between steps."""
        with self._lock:
            return self._runner.add_request(prompt, sampling, modal=modal)

    def step_once(self) -> list[Any]:
        """Advance the engine by one step; only one stepper at a time."""
        with self._lock:
            if not self._runner.has_unfinished():
                return []
            finished = self._runner.step()
            for item in finished:
                self._completed[item.request_id] = item
            return finished

    def take_completed(self, request_id: str) -> Any | None:
        with self._lock:
            return self._completed.pop(request_id, None)

    def _take_many_or_unfinished(self, request_ids: list[str]) -> tuple[dict[str, Any], bool]:
        """Pop completions and report in-flight status under one lock.

        ``take_completed`` followed by ``has_unfinished`` is not atomic:
        another caller's step can finish this request between the two
        calls, so the caller sees "nothing in flight" and raises although
        its completion is already buffered. Keep both reads under the same
        lock so a request is either completed or still in flight.
        """
        with self._lock:
            found: dict[str, Any] = {}
            for request_id in request_ids:
                item = self._completed.pop(request_id, None)
                if item is not None:
                    found[request_id] = item
            return found, bool(self._runner.has_unfinished())

    def _take_completed_or_unfinished(self, request_id: str) -> tuple[Any | None, bool]:
        found, unfinished = self._take_many_or_unfinished([request_id])
        return found.get(request_id), unfinished

    def drain_completed(self) -> list[Any]:
        with self._lock:
            items = list(self._completed.values())
            self._completed.clear()
            return items

    def has_unfinished(self) -> bool:
        with self._lock:
            return self._runner.has_unfinished()

    def run_many(
        self,
        prompts: list[Any],
        samplings: list[SamplingParams | None],
        modals: list[dict[str, Any] | None] | None = None,
    ) -> list[tuple[Any, dict[str, float]]]:
        """Run several requests together, in submission order.

        Every request goes in flight before the first step, so a stage
        that batches sees them as one batch. If putting one of them in
        flight raises, the ones already queued are retired rather than
        left to be drained and discarded by the next caller.
        """
        if modals is None:
            modals = [None] * len(prompts)
        request_ids: list[str] = []
        try:
            for prompt, sampling, modal in zip(prompts, samplings, modals, strict=True):
                request_ids.append(self.submit_request(prompt, sampling, modal=modal))
        except BaseException:
            with self._lock:
                self._runner.retire_all()
            raise
        results: dict[str, tuple[Any, dict[str, float]]] = {}
        while len(results) < len(request_ids):
            missing = [rid for rid in request_ids if rid not in results]
            found, unfinished = self._take_many_or_unfinished(missing)
            for request_id, item in found.items():
                results[request_id] = (item.payload, item.stage_ms)
            if len(results) == len(request_ids):
                break
            if not unfinished:
                missing = [rid for rid in request_ids if rid not in results]
                raise RuntimeError(f"requests never finished: {missing}")
            self.step_once()
        return [results[request_id] for request_id in request_ids]

    async def submit(
        self,
        prompt: str,
        sampling: SamplingParams | None = None,
        *,
        modal: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, float]]:
        """Submit one request and await ``(payload, stage_ms)``."""
        async with self._semaphore:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                self._executor,
                functools.partial(self.run, prompt, sampling, modal=modal),
            )

    async def submit_many(
        self,
        prompts: list[Any],
        samplings: list[SamplingParams | None],
        modals: list[dict[str, Any] | None] | None = None,
    ) -> list[tuple[Any, dict[str, float]]]:
        """Submit several requests together and await all of them."""
        async with self._semaphore:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                self._executor,
                functools.partial(self.run_many, prompts, samplings, modals),
            )
