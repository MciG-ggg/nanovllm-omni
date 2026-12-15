"""CUDA thinker batch timings. ``python -m nanovllm_omni.bench.cuda_batch --help``.

退化批，仅对照：同一 prompt「你好。」重复成 2 token。e8c45fe 测得，本次未重跑。
RTX 3050 4GB，torch 2.11.0+cu130，CUDA 13.0，fp16，max_capture_bs=1，
kv_blocks=163，warmup 2，runs 5，decode 32，p50 = sorted[n//2]。
不含采样。peak 是 max_memory_allocated()，含已驻留权重。四档没有 OOM。
bs=1 ttft_p50 9.386 ms，decode_p50 93.345 ms，342.81 tok/s，peak 713.6 MiB
bs=2 ttft_p50 14.619 ms，decode_p50 490.590 ms，130.46 tok/s，peak 713.8 MiB
bs=4 ttft_p50 13.447 ms，decode_p50 521.123 ms，245.62 tok/s，peak 714.1 MiB
bs=8 ttft_p50 15.004 ms，decode_p50 494.435 ms，517.76 tok/s，peak 714.7 MiB

参差批：四条 prompt 按顺序循环。实测 token 数是 2,5,11,18，不是事先估的 2/8/15/25。
RTX 3050 4GB Laptop GPU，驱动 591.86，torch 2.11.0+cu130，CUDA 13.0，fp16，
max_capture_bs=1，kv_blocks=163，warmup 2，runs 5，decode 32，p50 = sorted[n//2]。
不含采样。peak 是 max_memory_allocated()，含已驻留权重。四档没有 OOM。
命令：.venv/bin/python -m nanovllm_omni.bench.cuda_batch --mode ragged
bs=1 prompt_tokens=2 ttft_p50 9.762 ms，decode_p50 92.534 ms，345.82 tok/s，peak 713.6 MiB
bs=2 prompt_tokens=2,5 ttft_p50 10.303 ms，decode_p50 456.070 ms，140.33 tok/s，peak 713.9 MiB
bs=4 prompt_tokens=2,5,11,18 ttft_p50 11.921 ms，decode_p50 483.477 ms，264.75 tok/s，peak 714.4 MiB
bs=8 prompt_tokens=2,5,11,18,2,5,11,18 ttft_p50 18.176 ms，decode_p50 480.999 ms，532.23 tok/s，peak 715.2 MiB
bs=1 的 decode 走 CUDA graph，bs>1 是 eager。bs=2 的 tok/s（140.33）低于 bs=1（345.82）
是因为掉出了图，不是批化没有收益。
"""

from __future__ import annotations

import argparse
import os
import time

PROMPTS = (
    "你好。",
    "介绍一下你自己。",
    "请用三句话说明什么是连续批处理。",
    "什么是 paged attention？它解决什么问题？请简短回答。",
)


def _p50(samples: list[float]) -> float:
    ordered = sorted(samples)
    return ordered[len(ordered) // 2]


def _batches(text: str) -> list[int]:
    batches = [int(piece) for piece in text.split(",") if piece]
    if not batches or any(batch < 1 for batch in batches):
        raise SystemExit(f"bad --batches {text!r}")
    return batches


def _load(model: str, max_num_seqs: int):
    from nanovllm_omni.backend.torch_backend import TorchBackend
    from nanovllm_omni.backend.torch_runner import _ensure_dist
    from nanovllm_omni.models.minimind_omni.hf_config import register_minimind_config
    from nanovllm_omni.models.minimind_omni.stage import resolve_model_path
    from nanovllm_omni.models.minimind_omni.thinker import MiniMindThinker

    register_minimind_config()
    _ensure_dist()
    backend = TorchBackend(dtype="float16")
    path = resolve_model_path(backend, os.path.expanduser(model), "thinker")
    # Same knobs as ThinkerStage: fp16 weights, CUDA graph only at bs=1.
    config = backend.make_config(
        model_path=path,
        dtype="float16",
        trust_remote_code=False,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.6,
        max_capture_bs=1,
    )
    config.enforce_eager = False
    runner = backend.make_stage_runner(MiniMindThinker, config)
    return runner, path


def _encode(path: str) -> list[list[int]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    rows = [list(tokenizer.encode(text)) for text in PROMPTS]
    if any(not row for row in rows):
        raise SystemExit("tokenizer produced an empty prompt")
    return rows


def _row_ids(encoded: list[list[int]], batch: int, degenerate: bool) -> list[list[int]]:
    if degenerate:
        return [list(encoded[0]) for _ in range(batch)]
    rows = [list(encoded[index % len(encoded)]) for index in range(batch)]
    if batch > 1 and len({len(row) for row in rows}) < 2:
        raise SystemExit(f"bs={batch} ragged batch has one length")
    return rows


def _lengths(rows: list[list[int]]) -> str:
    return ",".join(str(len(row)) for row in rows)


def _sequences(rows: list[list[int]], blocks: object) -> list:
    from nanovllm.engine.sequence import Sequence

    sequences = []
    for token_ids in rows:
        sequence = Sequence(list(token_ids))
        cached = blocks.can_allocate(sequence)
        if cached < 0:
            raise RuntimeError("kv blocks exhausted")
        blocks.allocate(sequence, cached)
        scheduled = sequence.num_tokens - sequence.num_cached_tokens
        if scheduled != len(token_ids):
            raise RuntimeError("prefill would not cover the whole prompt")
        sequence.num_scheduled_tokens = scheduled
        sequences.append(sequence)
    return sequences


def _release(blocks: object, sequences: list) -> None:
    for sequence in sequences:
        if sequence.block_table:
            blocks.deallocate(sequence)


def _prefill(runner: object, sequences: list) -> tuple[float, int]:
    import torch

    torch.cuda.synchronize()
    started = time.perf_counter()
    input_ids, positions = runner.prepare_prefill(sequences)
    logits = runner.forward(input_ids, positions, True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    runner.reset_context()
    # ParallelLMHead keeps one row per sequence: the last prompt token.
    token = int(logits[0].argmax().item())
    for sequence in sequences:
        sequence.num_cached_tokens += sequence.num_scheduled_tokens
        sequence.num_scheduled_tokens = 0
        sequence.append_token(token)
        sequence.is_prefill = False
    return elapsed, token


def _decode(runner: object, blocks: object, sequences: list, steps: int) -> float:
    import torch

    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(steps):
        for sequence in sequences:
            if not blocks.can_append(sequence):
                raise RuntimeError("kv blocks exhausted")
            blocks.may_append(sequence)
            sequence.num_scheduled_tokens = 1
            sequence.is_prefill = False
        input_ids, positions = runner.prepare_decode(sequences)
        logits = runner.forward(input_ids, positions, False)
        # One index, not sample(). Broadcast so the batch stays uniform.
        token = int(logits[0].argmax().item())
        runner.reset_context()
        for sequence in sequences:
            sequence.num_cached_tokens += sequence.num_scheduled_tokens
            sequence.num_scheduled_tokens = 0
            sequence.append_token(token)
    torch.cuda.synchronize()
    return time.perf_counter() - started


def _one(runner: object, blocks: object, rows: list[list[int]], steps: int) -> tuple[float, float]:
    sequences = _sequences(rows, blocks)
    try:
        elapsed, _token = _prefill(runner, sequences)
        return elapsed, _decode(runner, blocks, sequences, steps)
    finally:
        _release(blocks, sequences)


def _print_row(
    batch: int,
    lengths: str,
    steps: int,
    ttft: list[float],
    decode: list[float],
    peak: int,
) -> None:
    ttft_p50 = _p50(ttft)
    decode_p50 = _p50(decode)
    tokens_per_s = steps * batch / decode_p50
    print(
        f"bs={batch} prompt_tokens={lengths} ttft_p50_ms={ttft_p50 * 1e3:.3f} "
        f"decode_p50_ms={decode_p50 * 1e3:.3f} tok_s={tokens_per_s:.2f} "
        f"peak_mib={peak / 2**20:.1f}",
        flush=True,
    )


def _unmeasured(batch: int, lengths: str) -> None:
    print(
        f"bs={batch} prompt_tokens={lengths} "
        "ttft_p50_ms=未验证 decode_tok_s=未验证 peak_mib=未验证",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.path.expanduser("~/models/minimind-3o"))
    parser.add_argument("--batches", default="1,2,4,8")
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--mode",
        choices=("ragged", "degenerate"),
        default="ragged",
        help="ragged cycles four prompts; degenerate repeats 你好。",
    )
    args = parser.parse_args()
    batches = _batches(args.batches)
    if args.decode_steps < 1 or args.runs < 1 or args.warmup < 0:
        raise SystemExit("decode-steps and runs must be >= 1; warmup must be >= 0")

    import torch
    from nanovllm.engine.block_manager import BlockManager

    runner, path = _load(args.model, max(batches))
    encoded = _encode(path)
    degenerate = args.mode == "degenerate"
    blocks = BlockManager(
        runner.model_runner.config.num_kvcache_blocks,
        runner.model_runner.block_size,
    )
    print(
        f"gpu {torch.cuda.get_device_name(0)} torch {torch.__version__} cuda {torch.version.cuda}",
        flush=True,
    )
    print(
        f"mode {args.mode} chat_template False sample False dtype float16 "
        f"max_capture_bs 1 gpu_memory_utilization 0.6",
        flush=True,
    )
    if degenerate:
        print("退化批，仅对照：同一 prompt「你好。」重复。", flush=True)
    for index, text in enumerate(PROMPTS):
        print(f"prompt[{index}] {text!r} tokens {len(encoded[index])}", flush=True)
    print(
        "不含采样：forward + argmax，没有调用 sample()，top-p 不在这条路径上。 "
        "bs=1 的 decode 走 CUDA graph，bs>1 是 eager；"
        "bs=2 的 tok/s 低于 bs=1 是因为掉出了图，不是批化没有收益。 "
        "没有给 block 做 hash，所以没有 prefix cache。 "
        f"p50 是 sorted[n//2]。warmup {args.warmup} runs {args.runs} "
        f"decode_steps {args.decode_steps}。 "
        f"kv_blocks {runner.model_runner.config.num_kvcache_blocks}",
        flush=True,
    )
    for index, batch in enumerate(batches):
        rows = _row_ids(encoded, batch, degenerate)
        lengths = _lengths(rows)
        try:
            for _ in range(args.warmup):
                _one(runner, blocks, rows, args.decode_steps)
            torch.cuda.reset_peak_memory_stats()
            ttft: list[float] = []
            decode: list[float] = []
            for _ in range(args.runs):
                elapsed, decode_s = _one(runner, blocks, rows, args.decode_steps)
                ttft.append(elapsed)
                decode.append(decode_s)
        except torch.cuda.OutOfMemoryError:
            peak = torch.cuda.max_memory_allocated()
            print(
                f"bs={batch} prompt_tokens={lengths} OOM peak_mib={peak / 2**20:.1f}",
                flush=True,
            )
            torch.cuda.empty_cache()
            for later in batches[index + 1 :]:
                _unmeasured(later, _lengths(_row_ids(encoded, later, degenerate)))
            break
        # Weights stay allocated, so this is the process high-water mark.
        _print_row(
            batch,
            lengths,
            args.decode_steps,
            ttft,
            decode,
            torch.cuda.max_memory_allocated(),
        )


if __name__ == "__main__":
    main()
