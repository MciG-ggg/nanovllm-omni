#!/usr/bin/env python3
"""Same-process alternating TTFT probe: budget 128 vs 640 on a 600-token prompt.

Read-only instrumentation. Each round runs both budgets in one process so
thermal drift cannot masquerade as a chunking effect.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path


def _repo_root() -> Path:
    for parent in [Path(__file__).resolve(), *Path(__file__).resolve().parents]:
        if (parent / "tools" / "bench_cuda_scheduler.py").exists():
            return parent
    raise SystemExit(f"cannot locate repo root from {__file__}")


_ROOT = str(_repo_root())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tools import bench_cuda_scheduler as bench  # noqa: E402


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _stats(values: list[float]) -> str:
    return (
        f"min={min(values):.3f} p10={_percentile(values, 0.10):.3f} "
        f"median={statistics.median(values):.3f} max={max(values):.3f} n={len(values)}"
    )


def _measure(runner, token_ids: list[int], budget: int) -> tuple[float, list[int]]:
    runner.config.max_num_batched_tokens = budget
    session = bench._new_session(runner)
    rounds = bench._install_schedule_log(session)
    session.add(bench._request(token_ids, 16), "c")
    start = time.perf_counter()
    widths: list[int] = []
    while True:
        before = len(rounds)
        _finished, _step_ms = bench._step(session)
        assert len(rounds) == before + 1, (len(rounds), before)
        now = time.perf_counter()
        rows = rounds[before]
        widths.extend(row["scheduled"] for row in rows if row["request"] == "c" and row["prefill"])
        if bench._has_generated(session, "c"):
            return (now - start) * 1000.0, widths
        if not session.has_work():
            raise SystemExit("request finished without a generated token")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.path.expanduser("~/models/minimind-3o"))
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--prompt-tokens", type=int, default=600)
    parser.add_argument("--max-capture-bs", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    args = parser.parse_args()

    build_args = argparse.Namespace(
        model=args.model,
        max_capture_bs=args.max_capture_bs,
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    runner, model_path = bench._build_runner(build_args)
    from nanovllm_omni.models.minimind_omni.stage import _load_tokenizer

    tokenizer = _load_tokenizer(model_path)
    token_ids = bench._long_ids(
        tokenizer, bench._encode(tokenizer, bench.PROMPT_A), args.prompt_tokens
    )
    print(
        f"probe prompt_tokens={len(token_ids)} budgets=128,640 "
        f"iterations={args.iterations} warmup={args.warmup}",
        flush=True,
    )

    for _ in range(args.warmup):
        for budget in (128, 640):
            _measure(runner, token_ids, budget)

    ttft: dict[int, list[float]] = {128: [], 640: []}
    widths: dict[int, Counter[tuple[int, ...]]] = {128: Counter(), 640: Counter()}
    for _ in range(args.iterations):
        for budget in (128, 640):
            value, run_widths = _measure(runner, token_ids, budget)
            ttft[budget].append(value)
            widths[budget][tuple(run_widths)] += 1

    for budget in (128, 640):
        print(f"ttft_budget_{budget} {_stats(ttft[budget])}", flush=True)
        distribution = [(list(key), value) for key, value in widths[budget].items()]
        print(f"chunk_widths_budget_{budget} {distribution}", flush=True)
    delta_min = min(ttft[128]) - min(ttft[640])
    delta_median = statistics.median(ttft[128]) - statistics.median(ttft[640])
    print(f"delta_128_minus_640_min {delta_min:.3f} ms", flush=True)
    print(f"delta_128_minus_640_median {delta_median:.3f} ms", flush=True)

    bench._print_graph_stats(runner)
    bench._drop_runner(runner)


if __name__ == "__main__":
    main()
