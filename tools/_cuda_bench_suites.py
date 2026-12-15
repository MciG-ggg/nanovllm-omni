"""Benchmark shapes for the CUDA-track scheduler.

Each shape drives one or more ``ThinkerDecodeSession`` runs and returns raw
per-run samples. The CLI in ``bench_cuda_scheduler`` formats them.
"""

from __future__ import annotations

import time
from typing import Any

if __package__:
    from ._cuda_bench_common import (
        _collect_intervals,
        _first_tokens,
        _generated_lengths,
        _has_generated,
        _install_schedule_log,
        _interval_state,
        _new_session,
        _request,
        _step,
        _step_bucket,
        _sync,
    )
else:
    from _cuda_bench_common import (
        _collect_intervals,
        _first_tokens,
        _generated_lengths,
        _has_generated,
        _install_schedule_log,
        _interval_state,
        _new_session,
        _request,
        _step,
        _step_bucket,
        _sync,
    )


def _bench_serial(
    runner: Any, request: Any, runs: int, warmup: int
) -> tuple[list[float], list[int], list[float], list[float]]:
    walls: list[float] = []
    lengths: list[int] = []
    steps: list[float] = []
    decode_steps: list[float] = []
    for index in range(warmup + runs):
        _sync()
        start = time.perf_counter()
        session = _new_session(runner)
        session.add(request, "s")
        run_steps: list[float] = []
        while session.has_work():
            _finished, step_ms = _step(session)
            run_steps.append(step_ms)
        wall = (time.perf_counter() - start) * 1000
        length = _generated_lengths(session)["s"]
        if index < warmup:
            continue
        walls.append(wall)
        lengths.append(length)
        steps.extend(run_steps)
        decode_steps.extend(run_steps[1:])
    return walls, lengths, steps, decode_steps


def _bench_join(
    runner: Any,
    request_a: Any,
    request_b: Any,
    runs: int,
    warmup: int,
    join_after: int,
) -> dict[str, list[float]]:
    b_latency: list[float] = []
    walls: list[float] = []
    a_lengths: list[float] = []
    b_lengths: list[float] = []
    join_steps: list[float] = []
    decode_steps: list[float] = []
    prefill_steps: list[float] = []
    a_inter: dict[str, list[float]] = {}
    b_inter: dict[str, list[float]] = {}
    join_a_emitted_runs: list[list[int]] = []
    for index in range(warmup + runs):
        _sync()
        start = time.perf_counter()
        session = _new_session(runner)
        rounds = _install_schedule_log(session)
        intervals = _interval_state()
        session.add(request_a, "a")
        step_rows: list[tuple[str, float, dict[str, int]]] = []
        for _ in range(join_after):
            if not session.has_work():
                raise SystemExit("A finished before the join point")
            before = len(rounds)
            _finished, _step_ms = _step(session)
            assert len(rounds) == before + 1, (len(rounds), before)
            now = time.perf_counter()
            bucket = _step_bucket(rounds[before])
            emitted = _collect_intervals(session, now, intervals, bucket)
            step_rows.append((bucket, _step_ms, emitted))
        arrived = time.perf_counter()
        session.add(request_b, "b")
        b_done = None
        while session.has_work():
            before = len(rounds)
            finished, _step_ms = _step(session)
            assert len(rounds) == before + 1, (len(rounds), before)
            now = time.perf_counter()
            rows = rounds[before]
            bucket = (
                "join"
                if any(row["admitted"] and row["request"] == "b" for row in rows)
                else _step_bucket(rows)
            )
            emitted = _collect_intervals(session, now, intervals, bucket)
            step_rows.append((bucket, _step_ms, emitted))
            for request_id, _, _ in finished:
                if request_id == "b":
                    b_done = time.perf_counter()
        if b_done is None:
            raise SystemExit("B did not finish")
        lengths = _generated_lengths(session)
        if index < warmup:
            continue
        b_latency.append((b_done - arrived) * 1000)
        walls.append((time.perf_counter() - start) * 1000)
        a_lengths.append(float(lengths["a"]))
        b_lengths.append(float(lengths["b"]))
        join_steps.extend(ms for bucket, ms, _ in step_rows if bucket == "join")
        decode_steps.extend(ms for bucket, ms, _ in step_rows if bucket == "decode")
        prefill_steps.extend(ms for bucket, ms, _ in step_rows if bucket == "prefill")
        join_a_emitted_runs.append(
            [emitted.get("a", 0) for bucket, _, emitted in step_rows if bucket == "join"]
        )
        for request_id, buckets in intervals["by_bucket"].items():
            target = a_inter if request_id == "a" else b_inter
            for bucket, values in buckets.items():
                target.setdefault(bucket, []).extend(values)
    return {
        "b": b_latency,
        "wall": walls,
        "a_len": a_lengths,
        "b_len": b_lengths,
        "join_step": join_steps,
        "decode_step": decode_steps,
        "prefill_step": prefill_steps,
        "a_inter": a_inter,
        "b_inter": b_inter,
        "join_a_emitted_runs": join_a_emitted_runs,
    }


def _bench_concurrent(
    runner: Any,
    token_ids: list[int],
    concurrency: int,
    max_tokens: int,
    runs: int,
    warmup: int,
) -> dict[str, list[float]]:
    walls: list[float] = []
    tok_s: list[float] = []
    ttfts: list[float] = []
    lengths: list[float] = []
    steps: list[float] = []
    decode_steps: list[float] = []
    inter: list[float] = []
    inter_prefill: list[float] = []
    inter_decode: list[float] = []
    requests = [_request(token_ids, max_tokens) for _ in range(concurrency)]
    for index in range(warmup + runs):
        session = _new_session(runner)
        rounds = _install_schedule_log(session)
        intervals = _interval_state()
        _sync()
        start = time.perf_counter()
        for slot, request in enumerate(requests):
            session.add(request, str(slot))
        seen: dict[str, float] = {}
        run_steps: list[float] = []
        while session.has_work():
            before = len(rounds)
            _finished, step_ms = _step(session)
            assert len(rounds) == before + 1, (len(rounds), before)
            now = time.perf_counter()
            run_steps.append(step_ms)
            bucket = _step_bucket(rounds[before])
            _collect_intervals(session, now, intervals, bucket)
            _first_tokens(session, start, seen)
        wall_ms = (time.perf_counter() - start) * 1000
        if len(seen) != concurrency:
            missing = concurrency - len(seen)
            raise SystemExit(f"n={concurrency} missing first token on {missing} requests")
        generated = _generated_lengths(session)
        if index < warmup:
            continue
        total_tokens = sum(generated[str(slot)] for slot in range(concurrency))
        walls.append(wall_ms)
        tok_s.append(total_tokens / (wall_ms / 1000))
        ttfts.extend(seen[str(slot)] for slot in range(concurrency))
        lengths.extend(float(generated[str(slot)]) for slot in range(concurrency))
        steps.extend(run_steps)
        decode_steps.extend(run_steps[1:])
        for buckets in intervals["by_bucket"].values():
            for bucket, values in buckets.items():
                inter.extend(values)
                if bucket == "prefill":
                    inter_prefill.extend(values)
                else:
                    inter_decode.extend(values)
    return {
        "wall": walls,
        "tok_s": tok_s,
        "ttft": ttfts,
        "lengths": lengths,
        "step": steps,
        "decode_step": decode_steps,
        "inter": inter,
        "inter_prefill": inter_prefill,
        "inter_decode": inter_decode,
    }


def _bench_chunk_join(
    runner: Any,
    request_a: Any,
    request_c: Any,
    runs: int,
    warmup: int,
    join_after: int,
) -> dict[str, Any]:
    """A decodes while C's long prefill is split into chunks."""
    chunk_widths: list[int] = []
    chunk_runs: list[list[int]] = []
    chunk_steps: list[float] = []
    decode_steps: list[float] = []
    a_chunk_inter: list[float] = []
    a_decode_inter: list[float] = []
    c_ttft: list[float] = []
    chunk_steps_count = 0
    a_tokens_in_chunk_steps = 0
    a_starved_chunk_steps = 0
    for index in range(warmup + runs):
        _sync()
        session = _new_session(runner)
        rounds = _install_schedule_log(session)
        intervals = _interval_state()
        session.add(request_a, "a")
        step_rows: list[tuple[str, float, dict[str, int]]] = []
        for _ in range(join_after):
            if not session.has_work():
                raise SystemExit("A finished before the join point")
            before = len(rounds)
            _finished, step_ms = _step(session)
            assert len(rounds) == before + 1, (len(rounds), before)
            now = time.perf_counter()
            bucket = _step_bucket(rounds[before])
            emitted = _collect_intervals(session, now, intervals, bucket)
            step_rows.append((bucket, step_ms, emitted))
        arrived = time.perf_counter()
        session.add(request_c, "c")
        c_first: float | None = None
        widths: list[int] = []
        while session.has_work():
            before = len(rounds)
            _finished, step_ms = _step(session)
            assert len(rounds) == before + 1, (len(rounds), before)
            now = time.perf_counter()
            rows = rounds[before]
            c_prefill = any(row["request"] == "c" and row["prefill"] for row in rows)
            bucket = "chunk" if c_prefill else _step_bucket(rows)
            emitted = _collect_intervals(session, now, intervals, bucket)
            step_rows.append((bucket, step_ms, emitted))
            widths.extend(
                row["scheduled"] for row in rows if row["request"] == "c" and row["prefill"]
            )
            if c_first is None and _has_generated(session, "c"):
                c_first = now
        if index < warmup:
            continue
        if c_first is None:
            raise SystemExit("C never produced a token")
        c_ttft.append((c_first - arrived) * 1000)
        chunk_widths.extend(widths)
        chunk_runs.append(widths)
        chunk_steps.extend(ms for bucket, ms, _ in step_rows if bucket == "chunk")
        decode_steps.extend(ms for bucket, ms, _ in step_rows if bucket == "decode")
        for bucket, _, emitted in step_rows:
            if bucket != "chunk":
                continue
            chunk_steps_count += 1
            produced = emitted.get("a", 0)
            a_tokens_in_chunk_steps += produced
            if produced == 0:
                a_starved_chunk_steps += 1
        for request_id, buckets in intervals["by_bucket"].items():
            if request_id != "a":
                continue
            for bucket, values in buckets.items():
                if bucket == "chunk":
                    a_chunk_inter.extend(values)
                elif bucket == "decode":
                    a_decode_inter.extend(values)
    return {
        "chunk_widths": chunk_widths,
        "chunk_runs": chunk_runs,
        "chunk_step": chunk_steps,
        "decode_step": decode_steps,
        "a_chunk_inter": a_chunk_inter,
        "a_decode_inter": a_decode_inter,
        "c_ttft": c_ttft,
        "chunk_steps_count": chunk_steps_count,
        "a_tokens_in_chunk_steps": a_tokens_in_chunk_steps,
        "a_starved_chunk_steps": a_starved_chunk_steps,
    }


__all__ = [
    "_bench_chunk_join",
    "_bench_concurrent",
    "_bench_join",
    "_bench_serial",
]
