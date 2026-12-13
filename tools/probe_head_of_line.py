#!/usr/bin/env python3
"""Head-of-line blocking probe: integer admit/finish steps, no timings.

Pool pressure (small ``num_kvcache_blocks``) makes the waiting head
unallocatable while a later short request would fit. The pre-fix scheduler
breaks at the head, so the short request waits until the head frees blocks;
the skip fix admits it on the next step.

Read-only instrumentation. Run the same script in both worktrees:
  PYTHONPATH=<worktree>:<fork-worktree> python <worktree>/tools/probe_head_of_line.py
"""

from __future__ import annotations

import argparse
import os
import sys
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


def _request(tokenizer, label: str, text: str, tokens: int, max_tokens: int):
    ids = bench._long_ids(tokenizer, bench._encode(tokenizer, text), tokens)
    return label, bench._request(ids, max_tokens)


def _run_once(runner, requests) -> tuple[dict[str, int], dict[str, int], list[str]]:
    session = bench._new_session(runner)
    rounds = bench._install_schedule_log(session)
    admit: dict[str, int] = {}
    finish: dict[str, int] = {}
    trace: list[str] = []

    label_r, request_r = requests["r"]
    session.add(request_r, label_r)
    bench._step(session)

    for label in ("h", "s"):
        request = requests[label][1]
        session.add(request, label)

    for step in range(1, 31):
        before = len(rounds)
        finished, _ = bench._step(session)
        assert len(rounds) == before + 1, (len(rounds), before)
        rows = rounds[before]
        for row in rows:
            admit.setdefault(row["request"], step)
        trace.append(
            f"step={step} " + " ".join(f"{row['request']}:{row['scheduled']}" for row in rows)
        )
        for request_id, _, _ in finished:
            finish[request_id] = step
        if not session.has_work():
            break
    return admit, finish, trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.path.expanduser("~/models/minimind-3o"))
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--pool-blocks", type=int, default=4)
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
    config = runner.config
    config.num_kvcache_blocks = args.pool_blocks
    config.max_num_batched_tokens = 1024
    config.max_num_seqs = 8
    from nanovllm.engine.sequence import Sequence

    Sequence.block_size = config.kvcache_block_size

    from nanovllm_omni.models.minimind_omni.stage import _load_tokenizer

    tokenizer = _load_tokenizer(model_path)
    requests = {
        # H uses prompt B so prefix cache cannot share R's blocks.
        "r": _request(tokenizer, "r", bench.PROMPT_A, 300, 3),
        "h": _request(tokenizer, "h", bench.PROMPT_B, 600, 1),
        "s": _request(tokenizer, "s", bench.PROMPT_A, 27, 2),
    }
    print(
        f"probe pool_blocks={args.pool_blocks} block_size={config.kvcache_block_size} "
        f"iterations={args.iterations} requests=r:300/h:600/s:27",
        flush=True,
    )

    admits: dict[str, Counter] = {"h": Counter(), "s": Counter()}
    finishes: dict[str, Counter] = {"r": Counter(), "h": Counter(), "s": Counter()}
    first_trace: list[str] = []
    for index in range(args.iterations):
        admit, finish, trace = _run_once(runner, requests)
        if index == 0:
            first_trace = trace
        for label, step in admit.items():
            admits.setdefault(label, Counter())[step] += 1
        for label, step in finish.items():
            finishes.setdefault(label, Counter())[step] += 1
        print(
            f"run={index + 1} admit_r={admit.get('r')} admit_h={admit.get('h')} "
            f"admit_s={admit.get('s')} finish_r={finish.get('r')} "
            f"finish_h={finish.get('h')} finish_s={finish.get('s')}",
            flush=True,
        )

    print("trace_run1 " + " | ".join(first_trace), flush=True)
    for label in ("h", "s"):
        print(f"admit_dist_{label} {dict(sorted(admits[label].items()))}", flush=True)
    for label in ("r", "h", "s"):
        print(f"finish_dist_{label} {dict(sorted(finishes[label].items()))}", flush=True)

    bench._print_graph_stats(runner)
    bench._drop_runner(runner)


if __name__ == "__main__":
    main()
