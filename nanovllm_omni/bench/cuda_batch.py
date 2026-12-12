"""CUDA thinker batch timings. ``python -m nanovllm_omni.bench.cuda_batch --help``."""

from __future__ import annotations

import argparse
import os
import time

PROMPT = "你好。"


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
    from nanovllm_omni.engine.stage_runner import _ensure_dist
    from nanovllm_omni.models.minimind_omni.hf_config import register_minimind_config
    from nanovllm_omni.models.minimind_omni.thinker import MiniMindThinker

    register_minimind_config()
    _ensure_dist()
    backend = TorchBackend(dtype="float16")
    path = backend.model_path(os.path.expanduser(model), role="thinker")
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


def _token_ids(path: str) -> list[int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    return list(tokenizer.encode(PROMPT))


def _sequences(token_ids: list[int], batch: int, blocks: object) -> list:
    from nanovllm.engine.sequence import Sequence

    sequences = []
    for _ in range(batch):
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


def _one(
    runner: object, blocks: object, token_ids: list[int], batch: int, steps: int
) -> tuple[float, float]:
    sequences = _sequences(token_ids, batch, blocks)
    try:
        elapsed, _token = _prefill(runner, sequences)
        return elapsed, _decode(runner, blocks, sequences, steps)
    finally:
        _release(blocks, sequences)


def _print_row(batch: int, steps: int, ttft: list[float], decode: list[float], peak: int) -> None:
    ttft_p50 = _p50(ttft)
    decode_p50 = _p50(decode)
    tokens_per_s = steps * batch / decode_p50
    print(
        f"bs={batch} ttft_p50_ms={ttft_p50 * 1e3:.3f} "
        f"decode_p50_ms={decode_p50 * 1e3:.3f} tok_s={tokens_per_s:.2f} "
        f"peak_mib={peak / 2**20:.1f}"
    )


def _unmeasured(batch: int) -> None:
    print(f"bs={batch} ttft_p50_ms=未验证 decode_tok_s=未验证 peak_mib=未验证")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.path.expanduser("~/models/minimind-3o"))
    parser.add_argument("--batches", default="1,2,4,8")
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    batches = _batches(args.batches)
    if args.decode_steps < 1 or args.runs < 1 or args.warmup < 0:
        raise SystemExit("decode-steps and runs must be >= 1; warmup must be >= 0")

    import torch
    from nanovllm.engine.block_manager import BlockManager

    runner, path = _load(args.model, max(batches))
    token_ids = _token_ids(path)
    if not token_ids:
        raise SystemExit(f"tokenizer produced no tokens for {PROMPT!r}")
    blocks = BlockManager(
        runner.model_runner.config.num_kvcache_blocks,
        runner.model_runner.block_size,
    )
    print(
        f"gpu {torch.cuda.get_device_name(0)} torch {torch.__version__} cuda {torch.version.cuda}"
    )
    print(
        f"prompt {PROMPT!r} prompt_tokens {len(token_ids)} chat_template False "
        f"sample False dtype float16 max_capture_bs 1 "
        f"gpu_memory_utilization 0.6"
    )
    print(
        "不含采样：forward + argmax，没有调用 sample()，top-p 不在这条路径上。 "
        "bs=1 的 decode 走 CUDA graph，bs>1 是 eager。 "
        "没有给 block 做 hash，所以没有 prefix cache。 "
        f"p50 是 sorted[n//2]。warmup {args.warmup} runs {args.runs} "
        f"decode_steps {args.decode_steps}。 "
        f"kv_blocks {runner.model_runner.config.num_kvcache_blocks}"
    )
    for index, batch in enumerate(batches):
        try:
            for _ in range(args.warmup):
                _one(runner, blocks, token_ids, batch, args.decode_steps)
            torch.cuda.reset_peak_memory_stats()
            ttft: list[float] = []
            decode: list[float] = []
            for _ in range(args.runs):
                elapsed, decode_s = _one(runner, blocks, token_ids, batch, args.decode_steps)
                ttft.append(elapsed)
                decode.append(decode_s)
        except torch.cuda.OutOfMemoryError:
            peak = torch.cuda.max_memory_allocated()
            print(f"bs={batch} OOM peak_mib={peak / 2**20:.1f}")
            torch.cuda.empty_cache()
            for later in batches[index + 1 :]:
                _unmeasured(later)
            break
        # Weights stay allocated, so this is the process high-water mark.
        _print_row(batch, args.decode_steps, ttft, decode, torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
