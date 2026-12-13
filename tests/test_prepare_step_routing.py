"""prepare_step routing: legacy prefill, paged prefill, mixed, pure decode."""

from __future__ import annotations

import torch
from nanovllm.layers.attention import _gather_paged_kv_decode
from nanovllm.utils.context import get_context, reset_context

from tests.test_mixed_batch_execution import (
    BLOCK_SIZE,
    HEAD_DIM,
    HEADS,
    KV_HEADS,
    SCALE,
    _cache,
    _runner,
    _sequence,
)


def test_prepare_step_routes_mixed_and_pure_decode():
    runner = _runner()
    runner.prepare_decode = lambda seqs: ("decode", "decode")
    runner.prepare_prefill = lambda seqs: ("prefill", "prefill")
    runner.prepare_mixed = lambda seqs: ("mixed", "mixed")

    decode_only = [
        _sequence(4, cached=3, scheduled=1, block_table=[0], is_prefill=False),
        _sequence(4, cached=3, scheduled=1, block_table=[1], is_prefill=False),
    ]
    assert runner.prepare_step(decode_only) == ("decode", "decode", False)

    mixed = [
        _sequence(4, cached=3, scheduled=1, block_table=[0], is_prefill=False),
        _sequence(6, cached=0, scheduled=2, block_table=[1]),
    ]
    assert runner.prepare_step(mixed) == ("mixed", "mixed", True)

    warmup = [_sequence(4, cached=0, scheduled=4, block_table=[])]
    assert runner.prepare_step(warmup) == ("prefill", "prefill", True)


def test_prepare_step_uses_legacy_prefill_for_empty_cached_prefix(monkeypatch):
    reset_context()
    runner = _runner()
    calls: list[str] = []
    runner.prepare_prefill = lambda seqs: (calls.append("prefill") or ("i", "p"))
    runner.prepare_mixed = lambda seqs: (calls.append("mixed") or ("i", "p"))
    runner.prepare_decode = lambda seqs: (calls.append("decode") or ("i", "p"))

    seq = _sequence(6, cached=0, scheduled=6, block_table=[0, 1])
    assert runner.prepare_step([seq]) == ("i", "p", True)
    assert calls == ["prefill"]


def test_prepare_step_keeps_paged_path_for_cached_prefix(monkeypatch):
    runner = _runner()
    calls: list[str] = []
    runner.prepare_prefill = lambda seqs: (calls.append("prefill") or ("i", "p"))
    runner.prepare_mixed = lambda seqs: (calls.append("mixed") or ("i", "p"))

    seq = _sequence(6, cached=2, scheduled=4, block_table=[0])
    assert runner.prepare_step([seq]) == ("i", "p", True)
    assert calls == ["mixed"]


def test_prepare_step_keeps_paged_path_for_mixed_batch(monkeypatch):
    runner = _runner()
    calls: list[str] = []
    runner.prepare_prefill = lambda seqs: (calls.append("prefill") or ("i", "p"))
    runner.prepare_mixed = lambda seqs: (calls.append("mixed") or ("i", "p"))

    seqs = [
        _sequence(6, cached=5, scheduled=1, block_table=[0], is_prefill=False),
        _sequence(6, cached=0, scheduled=6, block_table=[2, 3]),
    ]
    assert runner.prepare_step(seqs) == ("i", "p", True)
    assert calls == ["mixed"]


def _decode_after_prefill(runner, prepare) -> torch.Tensor:
    k_cache, v_cache = _cache(4)
    seq = _sequence(6, cached=0, scheduled=6, block_table=[0, 1])
    torch.manual_seed(71)
    k_prefill = torch.randn(6, KV_HEADS, HEAD_DIM)
    v_prefill = torch.randn(6, KV_HEADS, HEAD_DIM)
    q = torch.randn(1, HEADS, HEAD_DIM)

    prepare(seq)
    slots = get_context().slot_mapping.tolist()
    for row, slot in enumerate(slots):
        block, offset = divmod(slot, BLOCK_SIZE)
        k_cache[block, offset] = k_prefill[row]
        v_cache[block, offset] = v_prefill[row]

    seq.num_cached_tokens = 6
    seq.num_scheduled_tokens = 1
    seq.is_prefill = False
    runner.prepare_decode([seq])
    context = get_context()
    k_cts, v_cts, valid = _gather_paged_kv_decode(
        k_cache, v_cache, context.block_tables, context.context_lens, BLOCK_SIZE
    )
    rep = HEADS // KV_HEADS
    k_cts = k_cts.repeat_interleave(rep, dim=1)
    v_cts = v_cts.repeat_interleave(rep, dim=1)
    q4 = q.view(1, HEADS, 1, HEAD_DIM)
    out = torch.nn.functional.scaled_dot_product_attention(
        q4,
        k_cts,
        v_cts,
        attn_mask=valid.view(1, 1, 1, -1),
        is_causal=False,
        scale=SCALE,
    )
    return out.squeeze(2)


def test_legacy_prefill_cache_feeds_decode_identically():
    """Legacy prefill writes slots; decode must read the same KV as mixed."""
    runner = _runner()
    legacy = _decode_after_prefill(runner, lambda seq: runner.prepare_prefill([seq]))
    reset_context()
    mixed = _decode_after_prefill(runner, lambda seq: runner.prepare_mixed([seq]))
    reset_context()
    assert torch.equal(legacy, mixed)


def test_mixed_batch_route_matches_direct_prepare_mixed():
    """Branch 4 must be byte-identical to the pre-A' prepare_mixed path."""
    runner = _runner()
    seqs = [
        _sequence(6, cached=5, scheduled=1, block_table=[0, 1], is_prefill=False),
        _sequence(6, cached=0, scheduled=6, block_table=[2, 3]),
    ]

    reset_context()
    direct_ids, direct_positions = runner.prepare_mixed(seqs)
    direct = get_context()
    direct_snapshot = (
        direct.cu_seqlens_q.tolist(),
        direct.cu_seqlens_k.tolist(),
        direct.slot_mapping.tolist(),
        direct.block_tables.tolist(),
    )

    reset_context()
    routed_ids, routed_positions, is_prefill = runner.prepare_step(seqs)
    routed = get_context()
    routed_snapshot = (
        routed.cu_seqlens_q.tolist(),
        routed.cu_seqlens_k.tolist(),
        routed.slot_mapping.tolist(),
        routed.block_tables.tolist(),
    )
    reset_context()

    assert is_prefill is True
    assert torch.equal(direct_ids, routed_ids)
    assert torch.equal(direct_positions, routed_positions)
    assert direct_snapshot == routed_snapshot
