#!/usr/bin/env python3
"""Bench ThinkerDecodeSession continuous batching on the CUDA track."""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import subprocess
import sys
import time
from typing import Any

PROMPT_A = "你好，请用一句话介绍你自己。"
PROMPT_B = "用一句话介绍北京。"
# Fork SamplingParams forbids temperature=0; ADR 0026 clamps greedy to 1e-5.
_GREEDY = 1e-5


def _git_commit() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=root,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _percentile(values: list[float], pct: float) -> float:
    """Linear percentile. Rank is (n - 1) * pct, same as numpy default."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _stats_p99(values: list[float]) -> str:
    return (
        f"p50={statistics.median(values):.2f} "
        f"p99={_percentile(values, 0.99):.2f} "
        f"min={min(values):.2f} max={max(values):.2f} n={len(values)}"
    )


def _long_ids(tokenizer: Any, base_ids: list[int], target: int) -> list[int]:
    """Repeat one encoded prompt and truncate to exactly ``target`` tokens."""
    if target <= 0:
        raise SystemExit(f"prompt tokens must be positive, got {target}")
    if target <= len(base_ids):
        return list(base_ids[:target])
    repeats = (target + len(base_ids) - 1) // len(base_ids)
    return list((base_ids * repeats)[:target])


def _install_schedule_log(session: Any) -> list[list[dict[str, Any]]]:
    """Record each ``schedule()`` round without changing the decision.

    ``admitted`` means the sequence was in ``waiting`` before the round,
    which identifies the step where a request enters the batch.
    """
    scheduler = session._scheduler
    original = scheduler.schedule
    rounds: list[list[dict[str, Any]]] = []

    def schedule() -> Any:
        waiting_before = set(scheduler.waiting)
        seqs = original()
        rounds.append(
            [
                {
                    "request": session._request_ids.get(seq),
                    "scheduled": seq.num_scheduled_tokens,
                    "cached": seq.num_cached_tokens,
                    "tokens": seq.num_tokens,
                    "prefill": bool(seq.is_prefill),
                    "admitted": seq in waiting_before,
                }
                for seq in seqs
            ]
        )
        return seqs

    scheduler.schedule = schedule
    return rounds


def _step_bucket(rows: list[dict[str, Any]]) -> str:
    if any(row["prefill"] for row in rows):
        return "prefill"
    return "decode"


def _interval_state() -> dict[str, Any]:
    return {"seen": {}, "last": {}, "by_bucket": {}}


def _collect_intervals(
    session: Any, now: float, state: dict[str, Any], bucket: str
) -> dict[str, int]:
    """Attribute each completed token's gap to the step that completed it.

    Returns ``{request_id: tokens emitted this step}`` so the caller can
    prove a request was not starved by a mixed or chunked step.
    """
    emitted: dict[str, int] = {}
    for sequence, sequence_state in session._states.items():
        request_id = session._request_ids[sequence]
        count = len(sequence_state.generated)
        previous = state["seen"].get(request_id, 0)
        if count <= previous:
            continue
        emitted[request_id] = count - previous
        last = state["last"].get(request_id)
        if last is not None:
            gap_ms = (now - last) * 1000.0
            for _ in range(count - previous):
                state["by_bucket"].setdefault(request_id, {}).setdefault(bucket, []).append(gap_ms)
        state["last"][request_id] = now
        state["seen"][request_id] = count
    return emitted


def _stats(values: list[float]) -> str:
    return (
        f"p50={statistics.median(values):.2f} "
        f"min={min(values):.2f} max={max(values):.2f} n={len(values)}"
    )


def _runs(values: list[float]) -> str:
    return " ".join(f"{value:.2f}" for value in values)


def _request(token_ids: list[int], max_tokens: int) -> Any:
    from nanovllm_omni.models.minimind_omni.stage_runner import ThinkerDecode

    return ThinkerDecode(
        token_ids=token_ids,
        max_tokens=max_tokens,
        temperature=_GREEDY,
        repetition_penalty=1.05,
        top_p=1.0,
    )


def _encode(tokenizer: Any, text: str) -> list[int]:
    from nanovllm_omni.models.minimind_omni.stage import _format_prompt

    prompt = _format_prompt(tokenizer, text, open_thinking=False)
    token_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    if not token_ids:
        raise SystemExit(f"chat template produced no tokens for {text!r}")
    return token_ids


def _build_runner(args: argparse.Namespace) -> tuple[Any, str]:
    import torch

    # ModelRunner raises this only after the first RMS compile. The
    # capture warmup has already spent the default 8 slots by then, so
    # raise it here, before the model is built.
    if args.max_capture_bs > 1:
        limit = torch._dynamo.config.cache_size_limit
        torch._dynamo.config.cache_size_limit = max(limit, 64)
    from nanovllm_omni.backend.torch_backend import TorchBackend
    from nanovllm_omni.engine.stage_runner import _ensure_dist
    from nanovllm_omni.models.minimind_omni.hf_config import register_minimind_config
    from nanovllm_omni.models.minimind_omni.stage import resolve_model_path
    from nanovllm_omni.models.minimind_omni.thinker import MiniMindThinker

    register_minimind_config()
    _ensure_dist()
    backend = TorchBackend(dtype="float16")
    model_path = resolve_model_path(backend, os.path.expanduser(args.model), "thinker")
    config = backend.make_config(
        model_path,
        dtype="float16",
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_capture_bs=args.max_capture_bs,
        trust_remote_code=False,
    )
    # bs=1 keeps the CUDA graph. bs>=2 stays eager because capture stops at 1.
    config.enforce_eager = False
    runner = backend.make_stage_runner(MiniMindThinker, config)
    return runner, model_path


def _new_session(runner: Any) -> Any:
    from nanovllm_omni.models.minimind_omni.stage_runner import ThinkerDecodeSession

    # eos_id stays the constructor default. ADR 0026's "13 steps left" is
    # max_tokens=16 minus the 3 steps already run, so this bench does not
    # pass the tokenizer eos and does not cut the step budget short.
    return ThinkerDecodeSession(runner, backend="torch")


def _sync() -> None:
    import torch

    torch.cuda.synchronize()


def _generated_lengths(session: Any) -> dict[str, int]:
    return {
        session._request_ids[sequence]: len(state.generated)
        for sequence, state in session._states.items()
    }


def _first_tokens(session: Any, start: float, seen: dict[str, float]) -> None:
    # step() only returns finished requests. The first token is appended
    # during prefill and is visible on the session state after step returns.
    now = time.perf_counter()
    for sequence, state in session._states.items():
        request_id = session._request_ids[sequence]
        if request_id not in seen and state.generated:
            seen[request_id] = (now - start) * 1000


def _step(session: Any) -> tuple[list, float]:
    # step() syncs CUDA before the forward, so this interval is the step.
    start = time.perf_counter()
    finished = session.step()
    return finished, (time.perf_counter() - start) * 1000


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


def _has_generated(session: Any, request_id: str) -> bool:
    return any(
        session._request_ids[sequence] == request_id and bool(state.generated)
        for sequence, state in session._states.items()
    )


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


def _print_env(args: argparse.Namespace, runner: Any, model_path: str, load_s: float) -> None:
    import torch
    from nanovllm.layers import attention as attention

    import nanovllm_omni

    config = runner.config
    print(f"machine       {platform.platform()}")
    print(f"python        {sys.version.split()[0]} {sys.executable}")
    print(f"package       {nanovllm_omni.__file__}")
    print(f"torch         {torch.__version__}")
    print(f"gpu           {torch.cuda.get_device_name(0)}")
    print(f"flash_attn    {attention._HAS_FLASH_ATTN}")
    print(f"commit        {_git_commit()}")
    print(f"model         {os.path.expanduser(args.model)}")
    print(f"thinker_dir   {model_path}")
    print(f"dtype         {config.hf_config.dtype}")
    print(f"load_s        {load_s:.1f}")
    print(f"max_capture_bs {config.max_capture_bs}")
    print(f"enforce_eager {config.enforce_eager}")
    graphs = sorted(getattr(runner.model_runner, "graphs", {}) or {})
    print(f"graphs        {graphs}")
    print(f"dynamo_cache  {torch._dynamo.config.cache_size_limit}")
    print(f"steady_allocated_mib {torch.cuda.memory_allocated() / 2**20:.1f}")
    print(f"steady_reserved_mib {torch.cuda.memory_reserved() / 2**20:.1f}")
    print(f"max_num_seqs  {config.max_num_seqs}")
    print(f"max_num_batched_tokens {config.max_num_batched_tokens}")
    print(f"gpu_memory_utilization {config.gpu_memory_utilization}")
    print(f"max_model_len {config.max_model_len}")
    print(f"kvcache_blocks {config.num_kvcache_blocks} x {config.kvcache_block_size}")
    print(f"config_eos    {config.eos}")
    print(f"runs/warmup   {args.runs}/{args.warmup}")
    print(f"prompt_tokens {args.prompt_tokens}")
    print(
        "sampling      "
        f"temperature={_GREEDY} repetition_penalty=1.05 top_p=1.0 "
        f"max_tokens={args.max_tokens}"
    )
    print(
        "timing        wall is perf_counter around the session; "
        "tok/s = generated tokens / wall; "
        "ttft is submit-to-first-token; "
        "inter_token is the gap between adjacent completed tokens, "
        "timestamped after step returns (includes post-step python)"
    )
    print(flush=True)


def _print_graph_stats(runner: Any) -> None:
    stats = runner.model_runner.graph_stats
    failed = sorted(runner.model_runner.capture_failed)
    print(
        "graph_hits "
        f"bs1={stats.get('bs1', 0)} bs2={stats.get('bs2', 0)} "
        f"bs4={stats.get('bs4', 0)} bs8={stats.get('bs8', 0)}",
        flush=True,
    )
    print(
        "fallback "
        f"prefill={stats.get('prefill', 0)} "
        f"window={stats.get('window', 0)} "
        f"missing={stats.get('missing', 0)}",
        flush=True,
    )
    print(f"capture_failed {failed}", flush=True)


def _drop_runner(runner: Any) -> None:
    # Drop the graphs and the NCCL group so the next cap can capture.
    import gc

    import torch
    import torch.distributed as dist

    model_runner = runner.model_runner
    if not model_runner.enforce_eager:
        del model_runner.graphs, model_runner.graph_pool
    del runner
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.destroy_process_group()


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
