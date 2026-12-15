"""Shared helpers for the CUDA-track scheduler benchmarks.

``bench_cuda_scheduler`` is the CLI; this module holds the toolkit that the
bench shapes, the probes and ``bench_cuda_pareto`` import:

- environment and statistics printing
- one ``ThinkerDecodeSession`` step with its bookkeeping
- request/session construction and schedule logging

Everything here is CUDA-track code: imports of torch and the fork stay inside
the functions that need them.
"""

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
    from nanovllm_omni.backend.torch_runner import _ensure_dist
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


def _has_generated(session: Any, request_id: str) -> bool:
    return any(
        session._request_ids[sequence] == request_id and bool(state.generated)
        for sequence, state in session._states.items()
    )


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


__all__ = [
    "PROMPT_A",
    "PROMPT_B",
    "_GREEDY",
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
