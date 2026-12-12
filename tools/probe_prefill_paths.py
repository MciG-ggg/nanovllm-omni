#!/usr/bin/env python3
"""In-process A/B probe for the 27-token prefill path.

Loads the thinker once, then alternates six variants in the same process so
thermal drift cannot masquerade as a path difference:

  legacy_prefill      prepare_prefill (block_tables=None) + eager forward
  mixed_full          prepare_mixed + eager forward
  mixed_no_gather     mixed_full with the paged gather replaced by an empty copy
  mixed_no_mask       mixed_full with explicit-mask SDPA replaced by is_causal
  prepare_only_legacy prepare_prefill only
  prepare_only_mixed  prepare_mixed only

Read-only instrumentation: no scheduler or execution code is changed.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tools import bench_cuda_scheduler as bench  # noqa: E402

GREEDY = 1e-5
VARIANTS = (
    "legacy_prefill",
    "mixed_full",
    "mixed_no_gather",
    "mixed_no_mask",
    "step_legacy",
    "step_mixed",
    "prepare_only_legacy",
    "prepare_only_mixed",
)


def _attention_mod():
    # Imported lazily so ``--help`` works on hosts without triton.
    from nanovllm.layers import attention

    return attention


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


def _fake_gather(k_cache, v_cache, block_tables, cu_seqlens_k, block_size):
    """Keep the allocation but drop the per-sequence indexing copy."""
    total = int(_attention_mod()._host_ints(cu_seqlens_k)[-1])
    shape = (total, k_cache.shape[2], k_cache.shape[3])
    device = k_cache.device
    return (
        torch.zeros(shape, dtype=k_cache.dtype, device=device),
        torch.zeros(shape, dtype=k_cache.dtype, device=device),
    )


def _sdpa_no_mask(q, k, v, cu_seqlens_q, cu_seqlens_k, scale, num_heads, num_kv_heads):
    """Explicit mask replaced by is_causal; q_len == kv_len in this probe."""
    cu_q = _attention_mod()._host_ints(cu_seqlens_q)
    cu_k = _attention_mod()._host_ints(cu_seqlens_k)
    rep = num_heads // num_kv_heads
    outs = []
    for i in range(len(cu_q) - 1):
        qs, qe = cu_q[i], cu_q[i + 1]
        ks, ke = cu_k[i], cu_k[i + 1]
        if qs >= qe or ks >= ke:
            continue
        qi = q[qs:qe].transpose(0, 1)
        ki = k[ks:ke].transpose(0, 1)
        vi = v[ks:ke].transpose(0, 1)
        if rep != 1:
            ki = ki.repeat_interleave(rep, dim=0)
            vi = vi.repeat_interleave(rep, dim=0)
        oi = torch.nn.functional.scaled_dot_product_attention(
            qi.unsqueeze(0),
            ki.unsqueeze(0),
            vi.unsqueeze(0),
            is_causal=True,
            scale=scale,
        )
        outs.append(oi.squeeze(0).transpose(0, 1).contiguous())
    return torch.cat(outs, dim=0)


class _Patch:
    def __init__(self, name: str, value):
        self.name = name
        self.value = value
        self.original = None

    def __enter__(self):
        module = _attention_mod()
        self.original = getattr(module, self.name)
        setattr(module, self.name, self.value)

    def __exit__(self, *exc):
        setattr(_attention_mod(), self.name, self.original)


def _timed(fn, *, patch: _Patch | None = None) -> float:
    torch.cuda.synchronize()
    if patch is not None:
        patch.__enter__()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000.0
    if patch is not None:
        patch.__exit__(None, None, None)
    from nanovllm.utils.context import reset_context

    reset_context()
    return elapsed


def _build(args: argparse.Namespace):
    from nanovllm.engine.block_manager import BlockManager
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams

    runner, model_path = bench._build_runner(args)
    from nanovllm_omni.models.minimind_omni.stage import _load_tokenizer

    tokenizer = _load_tokenizer(model_path)
    ids = bench._encode(tokenizer, bench.PROMPT_A)
    config = runner.config
    Sequence.block_size = config.kvcache_block_size
    seq = Sequence(
        ids,
        SamplingParams(temperature=GREEDY, max_tokens=16, ignore_eos=True),
    )
    block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
    cached = block_manager.can_allocate(seq)
    block_manager.allocate(seq, cached)
    seq.num_scheduled_tokens = seq.num_tokens
    return runner, seq, ids


def _variant(name: str, runner, seq):
    model_runner = runner.model_runner

    if name == "legacy_prefill":

        def run():
            ids, pos = model_runner.prepare_prefill([seq])
            runner.forward(ids, pos, True)

        return run, None
    if name == "mixed_full":

        def run():
            ids, pos = model_runner.prepare_mixed([seq])
            runner.forward(ids, pos, True)

        return run, None
    if name == "mixed_no_gather":

        def run():
            ids, pos = model_runner.prepare_mixed([seq])
            runner.forward(ids, pos, True)

        return run, _Patch("_gather_paged_kv_prefill", _fake_gather)
    if name == "mixed_no_mask":

        def run():
            ids, pos = model_runner.prepare_mixed([seq])
            runner.forward(ids, pos, True)

        return run, _Patch("_sdpa_varlen_prefill", _sdpa_no_mask)
    if name == "step_legacy":

        def run():
            ids, pos = model_runner.prepare_prefill([seq])
            logits = runner.forward(ids, pos, True)
            temperatures = model_runner.prepare_sample([seq])
            selected = model_runner.select_sample_logits([seq], logits)
            model_runner.sampler(selected, temperatures)

        return run, None
    if name == "step_mixed":

        def run():
            ids, pos = model_runner.prepare_mixed([seq])
            logits = runner.forward(ids, pos, True)
            temperatures = model_runner.prepare_sample([seq])
            selected = model_runner.select_sample_logits([seq], logits)
            model_runner.sampler(selected, temperatures)

        return run, None
    if name == "prepare_only_legacy":
        return (lambda: model_runner.prepare_prefill([seq])), None
    if name == "prepare_only_mixed":
        return (lambda: model_runner.prepare_mixed([seq])), None
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.path.expanduser("~/models/minimind-3o"))
    parser.add_argument("--max-capture-bs", type=int, default=8)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    runner, seq, ids = _build(args)
    print(
        f"probe prompt_tokens={len(ids)} cap={args.max_capture_bs} "
        f"budget={args.max_num_batched_tokens} iterations={args.iterations} "
        f"warmup={args.warmup}",
        flush=True,
    )
    variants = {name: _variant(name, runner, seq) for name in VARIANTS}

    for name in VARIANTS:
        run, patch = variants[name]
        for _ in range(args.warmup):
            _timed(run, patch=patch)

    samples: dict[str, list[float]] = {name: [] for name in VARIANTS}
    orders: list[str] = []
    for _ in range(args.iterations):
        for name in VARIANTS:
            run, patch = variants[name]
            samples[name].append(_timed(run, patch=patch))
            orders.append(name)

    print("order " + ",".join(VARIANTS) + " repeated; first 12=" + ",".join(orders[:12]))
    for name in VARIANTS:
        values = samples[name]
        print(f"{name} {_stats(values)}")

    def _delta(label: str, left: list[float], right: list[float]) -> None:
        print(f"delta_{label}_min {min(left) - min(right):.3f} ms")
        print(
            f"delta_{label}_median " f"{statistics.median(left) - statistics.median(right):.3f} ms"
        )

    _delta(
        "forward_mixed_minus_forward_legacy",
        samples["mixed_full"],
        samples["legacy_prefill"],
    )
    _delta(
        "step_mixed_minus_step_legacy",
        samples["step_mixed"],
        samples["step_legacy"],
    )
    _delta(
        "step_mixed_minus_forward_mixed",
        samples["step_mixed"],
        samples["mixed_full"],
    )
    _delta(
        "mixed_minus_no_gather",
        samples["mixed_full"],
        samples["mixed_no_gather"],
    )
    _delta(
        "mixed_minus_no_mask",
        samples["mixed_full"],
        samples["mixed_no_mask"],
    )
    _delta(
        "prepare_only_mixed_minus_legacy",
        samples["prepare_only_mixed"],
        samples["prepare_only_legacy"],
    )
    print(f"reference stage5_prefill_p50 {11.27:.2f} ms (cross-shape)")

    bench._print_graph_stats(runner)
    bench._drop_runner(runner)


if __name__ == "__main__":
    main()
