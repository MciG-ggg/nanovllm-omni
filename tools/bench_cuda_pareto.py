#!/usr/bin/env python3
"""Concurrency scan for the CUDA Pareto: tok/s, TTFT, and per-request TPOT.

TPOT is the gap between adjacent generated-token completion times on one
request. It is not the wall clock of ``step()``. Decode-step time is printed
beside it. cap=1 and cap=8 are bench switches; the factory yaml is not read.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import time
from typing import Any

import bench_cuda_scheduler as bench


def _submodule() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=os.path.join(root, "third_party", "nano-vllm"),
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _stamp(
    session: Any,
    times: dict[str, list[tuple[int, float]]],
    counts: dict[str, int],
) -> int:
    """Record one completion time when this step appended exactly one token."""
    now = time.perf_counter()
    anomalies = 0
    for sequence, state in session._states.items():
        request_id = session._request_ids[sequence]
        produced = len(state.generated)
        previous = counts.get(request_id, 0)
        if produced == previous:
            continue
        counts[request_id] = produced
        if produced != previous + 1:
            anomalies += 1
            continue
        times.setdefault(request_id, []).append((produced, now))
    return anomalies


def _gaps(times: dict[str, list[tuple[int, float]]]) -> list[float]:
    gaps: list[float] = []
    for stamps in times.values():
        pairs = zip(stamps, stamps[1:], strict=False)
        for (left_index, left_time), (right_index, right_time) in pairs:
            if right_index == left_index + 1:
                gaps.append((right_time - left_time) * 1000)
    return gaps


def _once(
    runner: Any, requests: list[Any]
) -> tuple[float, dict[str, float], list[float], list[float], int]:
    session = bench._new_session(runner)
    bench._sync()
    start = time.perf_counter()
    for slot, request in enumerate(requests):
        session.add(request, str(slot))
    seen: dict[str, float] = {}
    times: dict[str, list[tuple[int, float]]] = {}
    counts: dict[str, int] = {}
    steps: list[float] = []
    anomalies = 0
    while session.has_work():
        _finished, step_ms = bench._step(session)
        steps.append(step_ms)
        anomalies += _stamp(session, times, counts)
        bench._first_tokens(session, start, seen)
    wall_ms = (time.perf_counter() - start) * 1000
    return wall_ms, seen, steps, _gaps(times), anomalies


def _scan(
    runner: Any,
    token_ids: list[int],
    concurrency: int,
    max_tokens: int,
    runs: int,
    warmup: int,
) -> dict[str, Any]:
    import torch

    requests = [bench._request(token_ids, max_tokens) for _ in range(concurrency)]
    for _ in range(warmup):
        wall_ms, seen, _steps, _gaps_ms, anomalies = _once(runner, requests)
        if len(seen) != concurrency:
            raise SystemExit(f"n={concurrency} warmup missing first token")
        if anomalies:
            raise SystemExit(f"n={concurrency} warmup appended more than one token")
        del wall_ms
    torch.cuda.reset_peak_memory_stats()
    walls: list[float] = []
    tok_s: list[float] = []
    ttfts: list[float] = []
    decode_steps: list[float] = []
    tpot: list[float] = []
    lengths: list[int] = []
    for _ in range(runs):
        session = bench._new_session(runner)
        bench._sync()
        start = time.perf_counter()
        for slot, request in enumerate(requests):
            session.add(request, str(slot))
        seen: dict[str, float] = {}
        times: dict[str, list[tuple[int, float]]] = {}
        counts: dict[str, int] = {}
        steps: list[float] = []
        anomalies = 0
        while session.has_work():
            _finished, step_ms = bench._step(session)
            steps.append(step_ms)
            anomalies += _stamp(session, times, counts)
            bench._first_tokens(session, start, seen)
        wall_ms = (time.perf_counter() - start) * 1000
        if len(seen) != concurrency or anomalies:
            raise SystemExit(
                f"n={concurrency} measured run incomplete seen={len(seen)} anomalies={anomalies}"
            )
        generated = bench._generated_lengths(session)
        total_tokens = sum(generated[str(slot)] for slot in range(concurrency))
        walls.append(wall_ms)
        tok_s.append(total_tokens / (wall_ms / 1000))
        ttfts.extend(seen[str(slot)] for slot in range(concurrency))
        decode_steps.extend(steps[1:])
        tpot.extend(_gaps(times))
        lengths.extend(int(generated[str(slot)]) for slot in range(concurrency))
    return {
        "wall": walls,
        "tok_s": tok_s,
        "ttft": ttfts,
        "decode_step": decode_steps,
        "tpot": tpot,
        "lengths": lengths,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


def _print_series(name: str, values: list[float]) -> None:
    if not values:
        print(f"{name} empty", flush=True)
        return
    print(
        f"{name} p50={statistics.median(values):.2f} "
        f"p99={bench._percentile(values, 0.99):.2f} "
        f"min={min(values):.2f} max={max(values):.2f} n={len(values)}",
        flush=True,
    )
    print(f"{name}_runs {bench._runs(values)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.path.expanduser("~/models/minimind-3o"))
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--caps", default="1,8")
    parser.add_argument("--concurrency", default="1,2,4,8")
    args = parser.parse_args()
    levels = [int(part) for part in args.concurrency.split(",") if part]
    caps = [int(part) for part in args.caps.split(",") if part]
    if any(level < 1 for level in levels) or any(cap < 1 for cap in caps):
        raise SystemExit(f"bad levels {levels} or caps {caps}")
    if args.runs < 7 or args.warmup < 1:
        raise SystemExit(f"runs/warmup must be >= 7/1, got {args.runs}/{args.warmup}")

    from nanovllm_omni.models.minimind_omni.stage import _load_tokenizer

    # Tokenizer does not need a captured runner. Load it once.
    # model path resolution matches _build_runner, which needs a cap.
    args.max_capture_bs = caps[0]
    print(f"commit {bench._git_commit()} submodule {_submodule()}", flush=True)
    print(
        "tpot_def per-request gap between adjacent generated-token "
        "completion times; not step wall clock",
        flush=True,
    )
    print(
        f"runs/warmup {args.runs}/{args.warmup} max_num_seqs {args.max_num_seqs} "
        f"max_num_batched_tokens {args.max_num_batched_tokens} "
        f"gpu_memory_utilization {args.gpu_memory_utilization}",
        flush=True,
    )

    for index, cap in enumerate(caps):
        args.max_capture_bs = cap
        print(f"cap {cap}", flush=True)
        print("loading thinker", flush=True)
        load_start = time.perf_counter()
        runner, model_path = bench._build_runner(args)
        load_s = time.perf_counter() - load_start
        bench._print_env(args, runner, model_path, load_s)
        if index == 0:
            tokenizer = _load_tokenizer(model_path)
            token_ids = bench._encode(tokenizer, bench.PROMPT_A)
            print(f"prompt_a_len {len(token_ids)} text={bench.PROMPT_A!r}", flush=True)
        for level in levels:
            print(f"shape concurrent_{level}", flush=True)
            result = _scan(
                runner,
                token_ids,
                level,
                args.max_tokens,
                args.runs,
                args.warmup,
            )
            _print_series(f"concurrent_{level}_wall", result["wall"])
            _print_series(f"concurrent_{level}_tok_s", result["tok_s"])
            _print_series(f"concurrent_{level}_ttft", result["ttft"])
            _print_series(f"concurrent_{level}_tpot", result["tpot"])
            _print_series(f"concurrent_{level}_decode_step", result["decode_step"])
            print(
                f"concurrent_{level}_peak_allocated_mib {result['peak_allocated_mib']:.1f}",
                flush=True,
            )
            print(
                f"concurrent_{level}_peak_reserved_mib {result['peak_reserved_mib']:.1f}",
                flush=True,
            )
            print(f"concurrent_{level}_tokens {result['lengths']}", flush=True)
        bench._print_graph_stats(runner)
        bench._drop_runner(runner)
        if index + 1 < len(caps):
            time.sleep(1)


if __name__ == "__main__":
    main()
