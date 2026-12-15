#!/usr/bin/env python3
"""Bench ThinkerDecodeSession continuous batching on the CUDA track.

The shared toolkit lives in ``_cuda_bench_common`` and the four bench shapes
in ``_cuda_bench_suites``. This file only formats their samples and owns the
CLI, so probes can keep importing ``bench_cuda_scheduler`` for every helper.
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

if __package__:
    from ._cuda_bench_common import (
        _GREEDY,
        PROMPT_A,
        PROMPT_B,
        _build_runner,
        _collect_intervals,
        _drop_runner,
        _encode,
        _first_tokens,
        _generated_lengths,
        _git_commit,
        _has_generated,
        _install_schedule_log,
        _interval_state,
        _long_ids,
        _new_session,
        _percentile,
        _print_env,
        _print_graph_stats,
        _request,
        _runs,
        _stats,
        _stats_p99,
        _step,
        _step_bucket,
        _sync,
    )
    from ._cuda_bench_suites import (
        _bench_chunk_join,
        _bench_concurrent,
        _bench_join,
        _bench_serial,
    )
else:
    from _cuda_bench_common import (
        _GREEDY,
        PROMPT_A,
        PROMPT_B,
        _build_runner,
        _collect_intervals,
        _drop_runner,
        _encode,
        _first_tokens,
        _generated_lengths,
        _git_commit,
        _has_generated,
        _install_schedule_log,
        _interval_state,
        _long_ids,
        _new_session,
        _percentile,
        _print_env,
        _print_graph_stats,
        _request,
        _runs,
        _stats,
        _stats_p99,
        _step,
        _step_bucket,
        _sync,
    )
    from _cuda_bench_suites import (
        _bench_chunk_join,
        _bench_concurrent,
        _bench_join,
        _bench_serial,
    )


__all__ = [
    "PROMPT_A",
    "PROMPT_B",
    "_GREEDY",
    "_bench_chunk_join",
    "_bench_concurrent",
    "_bench_join",
    "_bench_serial",
    "_build_runner",
    "_collect_intervals",
    "_drop_runner",
    "_encode",
    "_first_tokens",
    "_generated_lengths",
    "_git_commit",
    "_has_generated",
    "_install_schedule_log",
    "_interval_state",
    "_long_ids",
    "_new_session",
    "_percentile",
    "_print_env",
    "_print_graph_stats",
    "_request",
    "_runs",
    "_stats",
    "_stats_p99",
    "_step",
    "_step_bucket",
    "_sync",
]


def _run_cap(args: argparse.Namespace) -> None:
    import torch

    print(f"cap {args.max_capture_bs}", flush=True)
    print("loading thinker", flush=True)
    load_start = time.perf_counter()
    runner, model_path = _build_runner(args)
    load_s = time.perf_counter() - load_start
    _print_env(args, runner, model_path, load_s)

    from nanovllm_omni.models.minimind_omni.stage import _load_tokenizer

    tokenizer = _load_tokenizer(model_path)
    ids_a = _encode(tokenizer, PROMPT_A)
    ids_b = _encode(tokenizer, PROMPT_B)
    print(f"prompt_a_text {PROMPT_A}")
    print(f"prompt_b_text {PROMPT_B}")
    print(f"prompt_a_len  {len(ids_a)}")
    print(f"prompt_b_len  {len(ids_b)}")
    print(flush=True)

    request_a = _request(ids_a, args.max_tokens)
    request_b = _request(ids_b, args.max_tokens)

    print("shape serial_a", flush=True)
    serial_a, serial_a_len, serial_a_steps, serial_a_decode = _bench_serial(
        runner, request_a, args.runs, args.warmup
    )
    print(f"serial_a      {_stats(serial_a)} tokens={serial_a_len}")
    print(f"serial_a_runs {_runs(serial_a)}")
    print(f"serial_a_step {_stats(serial_a_steps)}")
    print(f"serial_a_decode_step {_stats(serial_a_decode)}")

    print("shape serial_b", flush=True)
    serial_b, serial_b_len, serial_b_steps, serial_b_decode = _bench_serial(
        runner, request_b, args.runs, args.warmup
    )
    print(f"serial_b      {_stats(serial_b)} tokens={serial_b_len}")
    print(f"serial_b_runs {_runs(serial_b)}")
    print(f"serial_b_step {_stats(serial_b_steps)}")
    print(f"serial_b_decode_step {_stats(serial_b_decode)}")

    print("shape join", flush=True)
    join = _bench_join(runner, request_a, request_b, args.runs, args.warmup, args.join_after)
    print(f"join_b        {_stats(join['b'])} tokens={ [int(v) for v in join['b_len']] }")
    print(f"join_b_runs   {_runs(join['b'])}")
    print(f"join_wall     {_stats(join['wall'])} a_tokens={[int(v) for v in join['a_len']]}")
    print(f"join_wall_runs {_runs(join['wall'])}")
    ratio = statistics.median(join["b"]) / statistics.median(serial_b)
    print(f"join_over_serial_b {ratio:.3f}")
    # A has max_tokens - join_after steps left. Spread serial A's wall
    # evenly across its steps, then add serial B. This is the ADR 0026
    # "wait for A to drain" figure. It is a formula, not a measurement.
    remaining = args.max_tokens - args.join_after
    drain_ms = (remaining / args.max_tokens) * statistics.median(serial_a)
    drain_ms += statistics.median(serial_b)
    print(
        f"drain_wait_estimated_ms {drain_ms:.2f} "
        f"formula=(max_tokens-join_after)/max_tokens*serial_a_p50+serial_b_p50 "
        f"note=derived_not_measured"
    )
    for label, values in (
        ("join_step", join["join_step"]),
        ("join_decode_step", join["decode_step"]),
        ("join_prefill_step", join["prefill_step"]),
    ):
        if values:
            print(f"{label} {_stats_p99(values)}")
    for request_id in ("a", "b"):
        for bucket, values in sorted(join[f"{request_id}_inter"].items()):
            print(f"join_{request_id}_inter_{bucket} {_stats_p99(values)}")
    a_join = join["a_inter"].get("join", [])
    a_decode = join["a_inter"].get("decode", [])
    if a_join and a_decode:
        print(
            f"join_a_inter_ratio {statistics.median(a_join) / statistics.median(a_decode):.3f} "
            "note=inter_token_join_p50_over_decode_p50;"
            "join_bucket_has_one_sample_per_run;"
            "decode_bucket_mixes_solo_and_dual_decode_steps"
        )
    emitted_runs = join["join_a_emitted_runs"]
    print(f"join_a_emitted_run0 {emitted_runs[0] if emitted_runs else []}")
    print(
        "join_a_emitted_all_one "
        f"{all(count == 1 for run in emitted_runs for count in run)} "
        f"n={sum(len(run) for run in emitted_runs)}"
    )
    print(flush=True)

    if args.prompt_tokens:
        ids_c = _long_ids(tokenizer, ids_a, args.prompt_tokens)
        request_c = _request(ids_c, args.max_tokens)
        print(f"prompt_c_len  {len(ids_c)}", flush=True)
        print("shape serial_c", flush=True)
        try:
            serial_c, serial_c_len, serial_c_steps, serial_c_decode = _bench_serial(
                runner, request_c, args.runs, args.warmup
            )
        except torch.OutOfMemoryError as exc:
            print(f"serial_c FAILED OutOfMemoryError: {exc}", flush=True)
            print("chunk_join SKIPPED after OOM; concurrency SKIPPED", flush=True)
            _print_graph_stats(runner)
            _drop_runner(runner)
            return
        print(f"serial_c      {_stats(serial_c)} tokens={serial_c_len}")
        print(f"serial_c_step {_stats_p99(serial_c_steps)}")
        print(flush=True)

        print("shape chunk_join", flush=True)
        try:
            chunk = _bench_chunk_join(
                runner, request_a, request_c, args.runs, args.warmup, args.join_after
            )
        except torch.OutOfMemoryError as exc:
            print(f"chunk_join FAILED OutOfMemoryError: {exc}", flush=True)
            print("concurrency SKIPPED", flush=True)
            _print_graph_stats(runner)
            _drop_runner(runner)
            return
        first_run = chunk["chunk_runs"][0] if chunk["chunk_runs"] else []
        print(
            f"chunk_widths_run0 {first_run} sum={sum(first_run)} "
            f"expected={len(ids_c)} max_width={max(first_run, default=0)} "
            f"expected_by_budget={args.max_num_batched_tokens - 1} "
            "note=budget_minus_one_decode_row"
        )
        print(f"chunk_sum_ok {all(sum(run) == len(ids_c) for run in chunk['chunk_runs'])}")
        print(
            "chunk_width_le_budget "
            f"{all(width <= args.max_num_batched_tokens - 1 for run in chunk['chunk_runs'] for width in run)}"
        )
        print(f"chunk_step {_stats_p99(chunk['chunk_step'])}")
        print(f"chunk_steps_count {chunk['chunk_steps_count']}")
        print(f"a_tokens_in_chunk_steps {chunk['a_tokens_in_chunk_steps']}")
        print(f"a_starved_chunk_steps {chunk['a_starved_chunk_steps']}")
        print(f"chunk_a_inter {_stats_p99(chunk['a_chunk_inter'])}")
        print(f"chunk_a_decode_inter {_stats_p99(chunk['a_decode_inter'])}")
        if chunk["a_chunk_inter"] and chunk["a_decode_inter"]:
            print(
                "chunk_a_inter_ratio "
                f"{statistics.median(chunk['a_chunk_inter']) / statistics.median(chunk['a_decode_inter']):.3f} "
                "note=inter_token_chunk_p50_over_decode_p50"
            )
        print(f"chunk_c_ttft {_stats_p99(chunk['c_ttft'])}")
        print("prompt_c_note repeated_prompt_output_is_degenerate_only_timing_is_meaningful")
        print(flush=True)

    print("concurrency   n copies of prompt A, submitted together", flush=True)
    levels = [int(part) for part in args.concurrency.split(",") if part]
    for level in levels:
        print(f"shape concurrent_{level}", flush=True)
        try:
            result = _bench_concurrent(
                runner, ids_a, level, args.max_tokens, args.runs, args.warmup
            )
        except torch.OutOfMemoryError as exc:
            print(f"concurrent_{level} FAILED OutOfMemoryError: {exc}")
            torch.cuda.empty_cache()
            continue
        print(
            f"concurrent_{level} wall {_stats(result['wall'])} " f"tok_s {_stats(result['tok_s'])}"
        )
        print(
            f"concurrent_{level}_ttft p50={statistics.median(result['ttft']):.2f} "
            f"p99={_percentile(result['ttft'], 0.99):.2f} "
            f"min={min(result['ttft']):.2f} max={max(result['ttft']):.2f} "
            f"n={len(result['ttft'])}"
        )
        print(f"concurrent_{level}_step {_stats(result['step'])}")
        print(f"concurrent_{level}_decode_step {_stats(result['decode_step'])}")
        if result["inter_decode"]:
            print(f"concurrent_{level}_inter_decode {_stats_p99(result['inter_decode'])}")
        if result["inter_prefill"]:
            print(f"concurrent_{level}_inter_prefill {_stats_p99(result['inter_prefill'])}")
        print(f"concurrent_{level}_wall_runs {_runs(result['wall'])}")
        print(f"concurrent_{level}_tok_s_runs {_runs(result['tok_s'])}")
        print(f"concurrent_{level}_ttft_runs {_runs(result['ttft'])}")
        print(f"concurrent_{level}_tokens {[int(v) for v in result['lengths']]}")
        print(flush=True)

    print(f"peak_allocated_mib {torch.cuda.max_memory_allocated() / 2**20:.1f}")
    print(f"peak_reserved_mib {torch.cuda.max_memory_reserved() / 2**20:.1f}")
    print(f"allocated_mib {torch.cuda.memory_allocated() / 2**20:.1f}")
    _print_graph_stats(runner)
    print(flush=True)
    _drop_runner(runner)


def _run_ab(args: argparse.Namespace) -> None:
    """Alternate cap=1 (A) and cap=8 (B) in one process."""
    import torch

    from nanovllm_omni.backend.torch_backend import TorchBackend
    from nanovllm_omni.models.minimind_omni.stage import (
        _load_tokenizer,
        resolve_model_path,
    )

    levels = [int(part) for part in args.concurrency.split(",") if part]
    caps = (1, 8)
    model_path = resolve_model_path(
        TorchBackend(dtype="float16"), os.path.expanduser(args.model), "thinker"
    )
    ids_a = _encode(_load_tokenizer(model_path), PROMPT_A)
    print(
        f"ab_rounds {args.ab_rounds} caps {list(caps)} concurrency {levels}",
        flush=True,
    )
    print(
        f"prompt_a_len {len(ids_a)} max_tokens {args.max_tokens} "
        f"runs {args.runs} warmup {args.warmup}",
        flush=True,
    )
    series: dict[tuple[int, int], list[float]] = {
        (level, cap): [] for level in levels for cap in caps
    }
    pooled: dict[tuple[int, int], list[float]] = {
        (level, cap): [] for level in levels for cap in caps
    }
    timeline: dict[int, list[str]] = {level: [] for level in levels}
    for round_index in range(args.ab_rounds):
        for cap in caps:
            args.max_capture_bs = cap
            label = "A" if cap == 1 else "B"
            print(f"ab_round {round_index} {label} cap {cap}", flush=True)
            load_start = time.perf_counter()
            runner, built_path = _build_runner(args)
            load_s = time.perf_counter() - load_start
            if round_index == 0 and cap == 1:
                _print_env(args, runner, built_path, load_s)
            graphs = sorted(getattr(runner.model_runner, "graphs", {}) or {})
            print(
                f"ab_ready load_s={load_s:.1f} graphs={graphs} "
                f"enforce_eager={runner.model_runner.enforce_eager} "
                f"dynamo_cache={torch._dynamo.config.cache_size_limit}",
                flush=True,
            )
            for level in levels:
                print(f"shape concurrent_{level}", flush=True)
                try:
                    result = _bench_concurrent(
                        runner,
                        ids_a,
                        level,
                        args.max_tokens,
                        args.runs,
                        args.warmup,
                    )
                except torch.OutOfMemoryError as exc:
                    print(f"concurrent_{level} FAILED OutOfMemoryError: {exc}", flush=True)
                    torch.cuda.empty_cache()
                    continue
                p50 = statistics.median(result["tok_s"])
                series[(level, cap)].append(p50)
                pooled[(level, cap)].extend(result["tok_s"])
                timeline[level].append(f"{label}={p50:.2f}")
                print(f"concurrent_{level} tok_s {_stats(result['tok_s'])}", flush=True)
                print(
                    f"concurrent_{level}_tok_s_runs {_runs(result['tok_s'])}",
                    flush=True,
                )
            _print_graph_stats(runner)
            _drop_runner(runner)
            time.sleep(1)
    for level in levels:
        print(f"ab_timeline n={level} {' '.join(timeline[level])}", flush=True)
        for cap in caps:
            label = "A" if cap == 1 else "B"
            values = pooled[(level, cap)]
            p50s = series[(level, cap)]
            if not values:
                print(f"ab_summary n={level} {label} cap={cap} no_samples", flush=True)
                continue
            print(
                f"ab_summary n={level} {label} cap={cap} {_stats(values)}",
                flush=True,
            )
            print(
                f"ab_p50_series n={level} {label} cap={cap} {_runs(p50s)}",
                flush=True,
            )
            if len(p50s) >= 14:
                first = statistics.median(p50s[:7])
                last = statistics.median(p50s[-7:])
                delta = (last - first) / first * 100
                print(
                    f"ab_drift n={level} {label} cap={cap} "
                    f"first7_median={first:.2f} last7_median={last:.2f} "
                    f"delta_pct={delta:.2f}",
                    flush=True,
                )
        a_values = pooled[(level, 1)]
        b_values = pooled[(level, 8)]
        if not a_values or not b_values:
            continue
        a_p50 = statistics.median(a_values)
        b_p50 = statistics.median(b_values)
        below = (b_p50 - a_p50) / b_p50 * 100
        overlap = min(a_values) <= max(b_values) and min(b_values) <= max(a_values)
        print(
            f"ab_gap n={level} A_p50={a_p50:.2f} B_p50={b_p50:.2f} "
            f"A_below_B_pct={below:.2f} overlap={overlap} "
            f"A=[{min(a_values):.2f},{max(a_values):.2f}] "
            f"B=[{min(b_values):.2f},{max(b_values):.2f}]",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.path.expanduser("~/models/minimind-3o"))
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--join-after", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--max-capture-bs", type=int, default=1)
    parser.add_argument(
        "--caps",
        default="",
        help="comma-separated capture caps, run in one process; default is --max-capture-bs",
    )
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=0,
        help="also bench one long prompt of exactly N tokens (chunked prefill)",
    )
    parser.add_argument(
        "--ab-rounds",
        type=int,
        default=0,
        help="alternate cap 1 and cap 8 this many times each",
    )
    args = parser.parse_args()
    levels = [int(part) for part in args.concurrency.split(",") if part]
    if any(level < 1 for level in levels):
        raise SystemExit(f"concurrency must be positive, got {levels}")
    caps = (
        [int(part) for part in args.caps.split(",") if part] if args.caps else [args.max_capture_bs]
    )
    if any(cap < 1 for cap in caps):
        raise SystemExit(f"capture caps must be positive, got {caps}")
    if args.ab_rounds < 0:
        raise SystemExit(f"ab rounds must be >= 0, got {args.ab_rounds}")
    if args.ab_rounds:
        _run_ab(args)
        return
    for index, cap in enumerate(caps):
        args.max_capture_bs = cap
        _run_cap(args)
        if index + 1 < len(caps):
            time.sleep(1)


if __name__ == "__main__":
    main()
