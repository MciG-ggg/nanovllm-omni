"""PipelineExecutor async tests with stub runners."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from nanovllm_omni.config.params import OmniEngineArgs
from nanovllm_omni.config.registry import (
    DeployConfig,
    PipelineConfig,
    StageConfig,
    StageExecutionType,
)
from nanovllm_omni.engine.executor import PipelineExecutor
from tests import _stage_factories as fac


def _make_executor() -> PipelineExecutor:
    pipeline = PipelineConfig(
        name="t",
        stages=(
            StageConfig(
                0,
                "s",
                StageExecutionType.LLM_AR,
                ("tests._stage_factories", "executor_simple"),
                is_terminal=True,
            ),
        ),
        default_deploy_config_name="t.yaml",
    )
    args = OmniEngineArgs(model="m", device="cpu")
    return PipelineExecutor(pipeline=pipeline, deploy=DeployConfig(), args=args)


def _make_overlap_executor() -> PipelineExecutor:
    pipeline = PipelineConfig(
        name="t",
        stages=(
            StageConfig(
                0,
                "s",
                StageExecutionType.LLM_AR,
                ("tests._stage_factories", "overlap_stage"),
                is_terminal=True,
            ),
        ),
        default_deploy_config_name="t.yaml",
    )
    args = OmniEngineArgs(model="m", device="cpu")
    return PipelineExecutor(pipeline=pipeline, deploy=DeployConfig(), args=args)


def _make_staggered_executor() -> PipelineExecutor:
    pipeline = PipelineConfig(
        name="staggered",
        stages=(
            StageConfig(
                0,
                "s",
                StageExecutionType.LLM_AR,
                ("tests._stage_factories", "staggered_simple"),
                is_terminal=True,
            ),
        ),
        default_deploy_config_name="t.yaml",
    )
    return PipelineExecutor(
        pipeline=pipeline, deploy=DeployConfig(), args=OmniEngineArgs(model="m", device="cpu")
    )


def _make_raising_executor() -> PipelineExecutor:
    pipeline = PipelineConfig(
        name="raising",
        stages=(
            StageConfig(
                0,
                "s",
                StageExecutionType.LLM_AR,
                ("tests._stage_factories", "raising_simple"),
                is_terminal=True,
            ),
        ),
        default_deploy_config_name="t.yaml",
    )
    return PipelineExecutor(
        pipeline=pipeline, deploy=DeployConfig(), args=OmniEngineArgs(model="m", device="cpu")
    )


def _make_blocking_executor() -> PipelineExecutor:
    pipeline = PipelineConfig(
        name="blocking",
        stages=(
            StageConfig(
                0,
                "s",
                StageExecutionType.LLM_AR,
                ("tests._stage_factories", "blocking_simple"),
                is_terminal=True,
            ),
        ),
        default_deploy_config_name="t.yaml",
    )
    return PipelineExecutor(
        pipeline=pipeline, deploy=DeployConfig(), args=OmniEngineArgs(model="m", device="cpu")
    )


def test_executor_submit_is_async():
    async def go() -> str:
        executor = _make_executor()
        try:
            payload, _ = await executor.submit("hello")
            return payload
        finally:
            executor.close()

    assert asyncio.run(go()) == "out(hello)"


def test_executor_submit_sequential():
    async def go() -> list[str]:
        executor = _make_executor()
        try:
            return [(await executor.submit(f"p{i}"))[0] for i in range(3)]
        finally:
            executor.close()

    assert asyncio.run(go()) == ["out(p0)", "out(p1)", "out(p2)"]


def test_executor_run_is_sync_and_returns_stage_ms():
    executor = _make_executor()
    try:
        payload, stage_ms = executor.run("hello")
    finally:
        executor.close()

    assert payload == "out(hello)"
    assert list(stage_ms) == ["s"]


def test_run_many_retires_earlier_requests_when_one_fails_to_enter(monkeypatch):
    """A mid-batch ``add_request`` failure must not leave the rest queued.

    They would otherwise be drained — and their results discarded — by
    whichever caller happens to come next.
    """
    executor = _make_executor()
    calls = {"n": 0}
    original = executor._runner.add_request

    def _fail_on_second(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("second request failed")
        return original(*args, **kwargs)

    try:
        monkeypatch.setattr(executor._runner, "add_request", _fail_on_second)
        with pytest.raises(OSError, match="second request failed"):
            executor.run_many(["a", "b", "c"], [None, None, None])
        assert not executor._runner.has_unfinished()
    finally:
        executor.close()


def test_executor_serialises_concurrent_sync_callers():
    """The single engine loop serialises concurrent callers' steps.

    Two threads inside ``step`` at once would both drive ``_in_flight`` and
    one would consume the other's finished request. ``overlap_stage``
    records the deepest overlap it saw, which makes the race very likely to
    show up rather than certain to; the single loop keeps it at 1.
    """
    executor = _make_overlap_executor()
    # White-box on purpose: the stage is where the overlap is observable.
    stage = executor._runner._ensure_stages()[0]
    results: list[str] = []
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            for _ in range(5):
                results.append(executor.run(f"p{index}")[0])
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)

    try:
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        executor.close()

    assert errors == []
    assert len(results) == 20
    assert stage.max_depth == 1


def test_stream_many_yields_fast_completion_before_slow_one():
    executor = _make_staggered_executor()

    async def collect() -> list[str]:
        return [
            payload async for payload, _ in executor.stream_many(["slow", "fast"], [None, None])
        ]

    try:
        assert asyncio.run(collect()) == ["out(fast)", "out(slow)"]
    finally:
        executor.close()


def test_stream_many_enqueues_the_whole_batch_before_first_step():
    fac.reset_batch_sizes()
    pipeline = PipelineConfig(
        name="batch",
        stages=(
            StageConfig(
                0,
                "s",
                StageExecutionType.LLM_AR,
                ("tests._stage_factories", "batching_simple"),
                is_terminal=True,
            ),
        ),
        default_deploy_config_name="t.yaml",
    )
    executor = PipelineExecutor(
        pipeline=pipeline,
        deploy=DeployConfig(),
        args=OmniEngineArgs(model="m", device="cpu"),
    )

    async def collect() -> list[str]:
        return [payload async for payload, _ in executor.stream_many(["a", "b"], [None, None])]

    try:
        assert sorted(asyncio.run(collect())) == ["b|a", "b|b"]
    finally:
        executor.close()
    assert fac.get_batch_sizes() == [2]


def test_concurrent_run_callers_never_raise_request_never_finished():
    executor = _make_executor()
    results: list[str] = []
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            for offset in range(5):
                results.append(executor.run(f"p{index}-{offset}")[0])
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)

    try:
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        executor.close()

    assert errors == []
    assert len(results) == 20


def test_executor_propagates_stage_error_and_clears_in_flight():
    executor = _make_raising_executor()
    try:
        with pytest.raises(RuntimeError, match="stage exploded"):
            executor.run("a")
        assert not executor._runner.has_unfinished()
    finally:
        executor.close()


def test_stream_many_propagates_stage_error_to_async_iterator():
    executor = _make_raising_executor()

    async def collect() -> None:
        async for _ in executor.stream_many(["a"], [None]):
            pass

    try:
        with pytest.raises(RuntimeError, match="stage exploded"):
            asyncio.run(collect())
    finally:
        executor.close()


def test_close_unblocks_in_flight_caller_and_retires_runner():
    fac.reset_blocking_stages()
    executor = _make_blocking_executor()
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            executor.run("a")
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)

    worker_thread = threading.Thread(target=worker)
    worker_thread.start()
    deadline = time.perf_counter() + 2
    stage = None
    while stage is None and time.perf_counter() < deadline:
        stage = fac.get_blocking_stage()
        if stage is None:
            time.sleep(0.005)
    assert stage is not None
    assert stage.entered.wait(timeout=2)

    close_thread = threading.Thread(target=executor.close)
    close_thread.start()
    worker_thread.join(timeout=2)
    assert not worker_thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "closed" in str(errors[0])

    stage.release.set()
    close_thread.join(timeout=2)
    assert not close_thread.is_alive()
    assert not executor._runner.has_unfinished()


def test_cold_start_concurrent_generate_creates_one_executor(monkeypatch):
    from nanovllm_omni.entrypoints.omni import Omni

    original = PipelineExecutor
    created: list[PipelineExecutor] = []

    class SlowCountingExecutor(original):
        def __init__(self, *args, **kwargs):
            time.sleep(0.05)
            created.append(self)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("nanovllm_omni.engine.executor.PipelineExecutor", SlowCountingExecutor)
    pipeline = PipelineConfig(
        name="cold-start",
        stages=(
            StageConfig(
                0,
                "s",
                StageExecutionType.LLM_AR,
                ("tests._stage_factories", "executor_simple"),
                is_terminal=True,
            ),
        ),
        default_deploy_config_name="t.yaml",
    )
    omni = Omni("stub")
    omni._pipeline = pipeline
    omni._deploy = DeployConfig()
    barrier = threading.Barrier(8)
    results: list[str] = []
    executor_ids: list[int] = []
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        barrier.wait()
        try:
            results.append(omni.generate([f"p{index}"])[0].outputs)
            executor_ids.append(id(omni._executor))
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        omni.close()

    assert errors == []
    assert len(created) == 1
    assert len(set(executor_ids)) == 1
    assert omni._executor is None
    assert sorted(results) == [f"out(p{i})" for i in range(8)]
