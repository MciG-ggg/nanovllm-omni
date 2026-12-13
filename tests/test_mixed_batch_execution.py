"""Unified mixed-batch execution on CPU (torch SDPA fallback).

The reference for a chunked prefill is the full-sequence causal attention
over the whole prefix, sliced to the rows this step computes. That is the
semantic the offset mask must reproduce.
"""

from __future__ import annotations

import torch
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.layers.attention import (
    Attention,
    _gather_paged_kv_prefill,
    _sdpa_varlen_prefill,
)
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import get_context, reset_context, set_context

HEADS = 4
KV_HEADS = 2
HEAD_DIM = 3
SCALE = HEAD_DIM**-0.5
BLOCK_SIZE = 4


def _runner(block_size: int = BLOCK_SIZE) -> ModelRunner:
    runner = object.__new__(ModelRunner)
    runner.block_size = block_size
    runner.device = "cpu"
    return runner


def _sequence(
    tokens: int,
    *,
    cached: int,
    scheduled: int,
    block_table: list[int],
    is_prefill: bool = True,
) -> Sequence:
    seq = Sequence(
        list(range(tokens)), SamplingParams(temperature=1.0, max_tokens=8, ignore_eos=True)
    )
    seq.num_cached_tokens = cached
    seq.num_scheduled_tokens = scheduled
    seq.block_table = list(block_table)
    seq.is_prefill = is_prefill
    return seq


def _cache(num_blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    shape = (num_blocks, BLOCK_SIZE, KV_HEADS, HEAD_DIM)
    return torch.randn(shape, dtype=torch.float32), torch.randn(shape, dtype=torch.float32)


def _gather(
    k_cache, v_cache, block_table: list[int], length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    table = torch.tensor([block_table], dtype=torch.int32)
    cu = torch.tensor([0, length], dtype=torch.int32)
    return _gather_paged_kv_prefill(k_cache, v_cache, table, cu, BLOCK_SIZE)


def _full_reference(
    q_chunk: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    *,
    cached: int,
    width: int,
) -> torch.Tensor:
    """Full-sequence causal attention, sliced to the chunk rows."""
    torch.manual_seed(123)
    q_full = torch.randn(k_full.shape[0], HEADS, HEAD_DIM, dtype=torch.float32)
    q_full[cached : cached + width] = q_chunk
    q = q_full.transpose(0, 1)
    rep = HEADS // KV_HEADS
    k = k_full.transpose(0, 1).repeat_interleave(rep, dim=0)
    v = v_full.transpose(0, 1).repeat_interleave(rep, dim=0)
    out = torch.nn.functional.scaled_dot_product_attention(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=True, scale=SCALE
    )
    return out.squeeze(0).transpose(0, 1)[cached : cached + width]


def test_mixed_prefill_and_decode_match_per_sequence_reference():
    k_cache, v_cache = _cache(8)
    segments = [
        # (cached, width, block_table)
        (4, 3, [0, 1]),
        (7, 1, [2, 3]),
        (2, 2, [4]),
    ]
    widths = [width for _, width, _ in segments]
    cu_q = [0]
    for width in widths:
        cu_q.append(cu_q[-1] + width)
    cu_k = [0]
    for cached, width, _ in segments:
        cu_k.append(cu_k[-1] + cached + width)

    torch.manual_seed(7)
    q = torch.randn(sum(widths), HEADS, HEAD_DIM, dtype=torch.float32)
    block_tables = torch.tensor(
        [list(table) + [-1] * (2 - len(table)) for _, _, table in segments],
        dtype=torch.int32,
    )
    k_g, v_g = _gather_paged_kv_prefill(
        k_cache, v_cache, block_tables, torch.tensor(cu_k, dtype=torch.int32), BLOCK_SIZE
    )

    actual = _sdpa_varlen_prefill(
        q,
        k_g,
        v_g,
        torch.tensor(cu_q, dtype=torch.int32),
        torch.tensor(cu_k, dtype=torch.int32),
        SCALE,
        HEADS,
        KV_HEADS,
    )

    for index, (cached, width, table) in enumerate(segments):
        k_full, v_full = _gather(k_cache, v_cache, table, cached + width)
        expected = _full_reference(
            q[cu_q[index] : cu_q[index + 1]],
            k_full,
            v_full,
            cached=cached,
            width=width,
        )
        torch.testing.assert_close(
            actual[cu_q[index] : cu_q[index + 1]], expected, atol=1e-5, rtol=1e-5
        )


def test_decode_row_reads_the_cached_prefix():
    k_cache, v_cache = _cache(4)
    cached, width, table = 7, 1, [0, 1]
    torch.manual_seed(11)
    q = torch.randn(width, HEADS, HEAD_DIM, dtype=torch.float32)
    k_full, v_full = _gather(k_cache, v_cache, table, cached + width)
    actual = _sdpa_varlen_prefill(
        q,
        k_full,
        v_full,
        torch.tensor([0, width], dtype=torch.int32),
        torch.tensor([0, cached + width], dtype=torch.int32),
        SCALE,
        HEADS,
        KV_HEADS,
    )
    last_key_only = _full_reference(q, k_full[-1:], v_full[-1:], cached=0, width=1)
    assert (actual - last_key_only).abs().max().item() > 1e-3


def test_chunked_prefill_two_steps_match_one_shot():
    runner = _runner()
    k_cache, v_cache = _cache(4)
    block_table = [0, 1]
    torch.manual_seed(21)
    full_q = torch.randn(6, HEADS, HEAD_DIM, dtype=torch.float32)
    k_full = torch.randn(6, KV_HEADS, HEAD_DIM, dtype=torch.float32)
    v_full = torch.randn(6, KV_HEADS, HEAD_DIM, dtype=torch.float32)

    def write(start: int, end: int) -> None:
        slots = runner._slot_mapping(
            _sequence(6, cached=start, scheduled=end - start, block_table=block_table), start, end
        )
        for row, slot in enumerate(slots):
            block, offset = divmod(slot, BLOCK_SIZE)
            assert block == block_table[slot // BLOCK_SIZE]
            k_cache[block, offset] = k_full[start + row]
            v_cache[block, offset] = v_full[start + row]

    write(0, 2)
    first = _sdpa_varlen_prefill(
        full_q[0:2],
        k_full[0:2],
        v_full[0:2],
        torch.tensor([0, 2], dtype=torch.int32),
        torch.tensor([0, 2], dtype=torch.int32),
        SCALE,
        HEADS,
        KV_HEADS,
    )
    torch.testing.assert_close(
        first,
        _full_reference(full_q[0:2], k_full[0:2], v_full[0:2], cached=0, width=2),
        atol=1e-5,
        rtol=1e-5,
    )

    write(2, 6)
    k_g, v_g = _gather(k_cache, v_cache, block_table, 6)
    second = _sdpa_varlen_prefill(
        full_q[2:6],
        k_g,
        v_g,
        torch.tensor([0, 4], dtype=torch.int32),
        torch.tensor([0, 6], dtype=torch.int32),
        SCALE,
        HEADS,
        KV_HEADS,
    )
    torch.testing.assert_close(
        second,
        _full_reference(full_q[2:6], k_full, v_full, cached=2, width=4),
        atol=1e-5,
        rtol=1e-5,
    )


def test_prepare_mixed_builds_unaligned_spans():
    runner = _runner()
    seqs = [
        _sequence(9, cached=5, scheduled=3, block_table=[1, 4]),
        _sequence(6, cached=3, scheduled=1, block_table=[2]),
        _sequence(8, cached=2, scheduled=2, block_table=[6]),
    ]

    input_ids, positions = runner.prepare_mixed(seqs)
    context = get_context()

    assert input_ids.tolist() == [5, 6, 7, 3, 2, 3]
    assert positions.tolist() == [5, 6, 7, 3, 2, 3]
    assert context.cu_seqlens_q.tolist() == [0, 3, 4, 6]
    assert context.cu_seqlens_k.tolist() == [0, 8, 12, 16]
    assert context.max_seqlen_q == 3
    assert context.max_seqlen_k == 8
    # seq0 starts mid-block: block 1 offsets 1..3, then block 4 offsets 0..0.
    # seq1 starts mid-block: block 2 offset 3. seq2 covers block 6 0..1.
    assert context.slot_mapping.tolist() == [17, 18, 19, 11, 26, 27]
    assert context.block_tables.tolist() == [[1, 4], [2, -1], [6, -1]]
    assert context.is_prefill is True
    reset_context()


def test_sample_rows_pick_the_last_scheduled_row_per_request():
    runner = _runner()
    seqs = [
        _sequence(6, cached=0, scheduled=3, block_table=[0]),
        _sequence(4, cached=3, scheduled=1, block_table=[1]),
        _sequence(5, cached=2, scheduled=2, block_table=[2]),
    ]
    assert runner._sample_rows(seqs) == [2, 3, 5]

    logits = torch.arange(12, dtype=torch.float32).view(6, 2)
    selected = runner.select_sample_logits(seqs, logits)
    torch.testing.assert_close(selected, logits[[2, 3, 5]])


def _write_paged_prefix(k_cache, v_cache, block_table, k_full, v_full) -> None:
    for position in range(k_full.shape[0]):
        block = block_table[position // BLOCK_SIZE]
        offset = position % BLOCK_SIZE
        k_cache[block, offset] = k_full[position]
        v_cache[block, offset] = v_full[position]


def test_two_chunked_prompts_in_one_step_match_per_sequence_reference():
    runner = _runner()
    k_cache, v_cache = _cache(4)
    seqs = [
        _sequence(5, cached=2, scheduled=3, block_table=[0, 1]),
        _sequence(3, cached=1, scheduled=2, block_table=[2]),
    ]
    torch.manual_seed(81)
    k_full = [torch.randn(5, KV_HEADS, HEAD_DIM), torch.randn(3, KV_HEADS, HEAD_DIM)]
    v_full = [torch.randn(5, KV_HEADS, HEAD_DIM), torch.randn(3, KV_HEADS, HEAD_DIM)]
    q = torch.randn(5, HEADS, HEAD_DIM)

    runner.prepare_mixed(seqs)
    context = get_context()
    assert context.cu_seqlens_q.tolist() == [0, 3, 5]
    assert context.cu_seqlens_k.tolist() == [0, 5, 8]
    assert context.slot_mapping.tolist() == [2, 3, 4, 9, 10]

    _write_paged_prefix(k_cache, v_cache, [0, 1], k_full[0], v_full[0])
    _write_paged_prefix(k_cache, v_cache, [2], k_full[1], v_full[1])
    k_g, v_g = _gather_paged_kv_prefill(
        k_cache, v_cache, context.block_tables, context.cu_seqlens_k_host, BLOCK_SIZE
    )
    actual = _sdpa_varlen_prefill(
        q,
        k_g,
        v_g,
        context.cu_seqlens_q_host,
        context.cu_seqlens_k_host,
        SCALE,
        HEADS,
        KV_HEADS,
    )
    reset_context()

    first = _sdpa_varlen_prefill(
        q[:3], k_full[0], v_full[0], [0, 3], [0, 5], SCALE, HEADS, KV_HEADS
    )
    second = _sdpa_varlen_prefill(
        q[3:], k_full[1], v_full[1], [0, 2], [0, 3], SCALE, HEADS, KV_HEADS
    )
    assert torch.equal(actual[:3], first)
    assert torch.equal(actual[3:], second)


def test_chunked_prefill_does_not_change_a_decode_row_in_the_same_batch():
    runner = _runner()
    k_cache, v_cache = _cache(4)
    decode = _sequence(6, cached=5, scheduled=1, block_table=[0, 1], is_prefill=False)
    chunk = _sequence(5, cached=2, scheduled=3, block_table=[2, 3])
    torch.manual_seed(91)
    k_decode = torch.randn(6, KV_HEADS, HEAD_DIM)
    v_decode = torch.randn(6, KV_HEADS, HEAD_DIM)
    k_chunk = torch.randn(5, KV_HEADS, HEAD_DIM)
    v_chunk = torch.randn(5, KV_HEADS, HEAD_DIM)
    q_decode = torch.randn(1, HEADS, HEAD_DIM)
    q_chunk = torch.randn(3, HEADS, HEAD_DIM)
    q = torch.cat([q_decode, q_chunk], dim=0)

    runner.prepare_mixed([decode, chunk])
    context = get_context()
    assert context.cu_seqlens_q.tolist() == [0, 1, 4]
    assert context.cu_seqlens_k.tolist() == [0, 6, 11]
    assert context.slot_mapping.tolist() == [5, 10, 11, 12]

    _write_paged_prefix(k_cache, v_cache, [0, 1], k_decode, v_decode)
    _write_paged_prefix(k_cache, v_cache, [2, 3], k_chunk, v_chunk)
    k_g, v_g = _gather_paged_kv_prefill(
        k_cache, v_cache, context.block_tables, context.cu_seqlens_k_host, BLOCK_SIZE
    )
    actual = _sdpa_varlen_prefill(
        q,
        k_g,
        v_g,
        context.cu_seqlens_q_host,
        context.cu_seqlens_k_host,
        SCALE,
        HEADS,
        KV_HEADS,
    )
    reset_context()

    expected_decode = _sdpa_varlen_prefill(
        q_decode, k_decode, v_decode, [0, 1], [0, 6], SCALE, HEADS, KV_HEADS
    )
    expected_chunk = _sdpa_varlen_prefill(
        q_chunk, k_chunk, v_chunk, [0, 3], [0, 5], SCALE, HEADS, KV_HEADS
    )
    assert torch.equal(actual[:1], expected_decode)
    assert torch.equal(actual[1:], expected_chunk)


def _count_cpu_calls(monkeypatch) -> dict[str, int]:
    calls = {"n": 0}
    original = torch.Tensor.cpu

    def counted(self, *args, **kwargs):
        calls["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", counted)
    return calls


def test_prepare_mixed_caches_host_seqlens_without_d2h(monkeypatch):
    calls = _count_cpu_calls(monkeypatch)
    runner = _runner()
    seqs = [
        _sequence(9, cached=5, scheduled=3, block_table=[1, 4]),
        _sequence(6, cached=3, scheduled=1, block_table=[2]),
        _sequence(8, cached=2, scheduled=2, block_table=[6]),
    ]

    runner.prepare_mixed(seqs)
    context = get_context()

    assert context.cu_seqlens_q_host == [0, 3, 4, 6]
    assert context.cu_seqlens_k_host == [0, 8, 12, 16]
    assert calls["n"] == 0
    reset_context()


def test_prepare_prefill_caches_host_seqlens_without_d2h(monkeypatch):
    calls = _count_cpu_calls(monkeypatch)
    runner = _runner()
    seqs = [
        _sequence(4, cached=0, scheduled=4, block_table=[]),
        _sequence(3, cached=0, scheduled=3, block_table=[]),
    ]

    runner.prepare_prefill(seqs)
    context = get_context()

    assert context.cu_seqlens_q_host == [0, 4, 7]
    assert context.cu_seqlens_k_host == [0, 4, 7]
    assert context.block_tables is None
    assert calls["n"] == 0
    reset_context()


def test_sdpa_host_lists_match_tensor_boundaries(monkeypatch):
    torch.manual_seed(31)
    q = torch.randn(4, HEADS, HEAD_DIM)
    k = torch.randn(6, KV_HEADS, HEAD_DIM)
    v = torch.randn(6, KV_HEADS, HEAD_DIM)
    cu_q = [0, 2, 4]
    cu_k = [0, 3, 6]

    calls = _count_cpu_calls(monkeypatch)
    from_lists = _sdpa_varlen_prefill(q, k, v, cu_q, cu_k, SCALE, HEADS, KV_HEADS)
    assert calls["n"] == 0

    from_tensors = _sdpa_varlen_prefill(
        q,
        k,
        v,
        torch.tensor(cu_q, dtype=torch.int32),
        torch.tensor(cu_k, dtype=torch.int32),
        SCALE,
        HEADS,
        KV_HEADS,
    )
    assert calls["n"] == 2
    assert torch.equal(from_lists, from_tensors)


def test_gather_paged_prefill_host_list_makes_no_cpu_calls(monkeypatch):
    k_cache, v_cache = _cache(4)
    block_tables = torch.tensor([[0, 1]], dtype=torch.int32)

    calls = _count_cpu_calls(monkeypatch)
    from_list = _gather_paged_kv_prefill(k_cache, v_cache, block_tables, [0, 6], BLOCK_SIZE)
    assert calls["n"] == 0

    from_tensor = _gather_paged_kv_prefill(
        k_cache, v_cache, block_tables, torch.tensor([0, 6], dtype=torch.int32), BLOCK_SIZE
    )
    assert calls["n"] == 1
    assert torch.equal(from_list[0], from_tensor[0])
    assert torch.equal(from_list[1], from_tensor[1])


def test_attention_prefill_reads_host_boundaries(monkeypatch):
    torch.manual_seed(41)
    q = torch.randn(4, HEADS, HEAD_DIM)
    k = torch.randn(4, KV_HEADS, HEAD_DIM)
    v = torch.randn(4, KV_HEADS, HEAD_DIM)
    cu = [0, 2, 4]
    set_context(
        True,
        torch.tensor(cu, dtype=torch.int32),
        torch.tensor(cu, dtype=torch.int32),
        2,
        2,
        None,
        None,
        None,
        cu_seqlens_q_host=cu,
        cu_seqlens_k_host=cu,
    )
    attention = Attention(HEADS, HEAD_DIM, SCALE, KV_HEADS)

    calls = _count_cpu_calls(monkeypatch)
    output = attention(q, k, v)
    assert calls["n"] == 0
    assert output.shape == (4, HEADS, HEAD_DIM)
    reset_context()


def test_attention_paged_prefill_reads_host_boundaries(monkeypatch):
    import nanovllm.layers.attention as attention_mod

    monkeypatch.setattr(attention_mod, "store_kvcache", lambda *args, **kwargs: None)
    k_cache, v_cache = _cache(4)
    block_tables = torch.tensor([[0, 1]], dtype=torch.int32)
    torch.manual_seed(51)
    q = torch.randn(4, HEADS, HEAD_DIM)
    k = torch.randn(4, KV_HEADS, HEAD_DIM)
    v = torch.randn(4, KV_HEADS, HEAD_DIM)
    set_context(
        True,
        torch.tensor([0, 2, 4], dtype=torch.int32),
        torch.tensor([0, 2, 6], dtype=torch.int32),
        2,
        6,
        torch.zeros(4, dtype=torch.int32),
        None,
        block_tables,
        cu_seqlens_q_host=[0, 2, 4],
        cu_seqlens_k_host=[0, 2, 6],
    )
    attention = Attention(HEADS, HEAD_DIM, SCALE, KV_HEADS)
    attention.k_cache = k_cache
    attention.v_cache = v_cache

    calls = _count_cpu_calls(monkeypatch)
    output = attention(q, k, v)
    assert calls["n"] == 0
    assert output.shape == (4, HEADS, HEAD_DIM)
    reset_context()


def test_a_decode_marked_row_with_several_tokens_is_not_pure_decode():
    """A decode path would drop all but the last row; never route into it."""
    runner = _runner()
    wide = _sequence(6, cached=0, scheduled=4, block_table=[0], is_prefill=False)
    assert runner._is_pure_decode([wide]) is False

    single = _sequence(6, cached=5, scheduled=1, block_table=[0], is_prefill=False)
    assert runner._is_pure_decode([single]) is True
