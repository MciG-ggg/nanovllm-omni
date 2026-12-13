"""Ascend attention multi-sequence contracts, CPU only (SDPA fallback).

The real ``npu_fusion_attention`` path is not exercised here; these tests
pin the layout, causality, and buffer-reuse logic against sequential runs.
"""

from __future__ import annotations

import itertools

import pytest
import torch
from nanovllm.utils.context import reset_context, set_context

from nanovllm_omni.backend.ascend_attention import (
    AscendAttention,
    configure,
    reset_configuration,
)

NUM_HEADS = 2
NUM_KV_HEADS = 1
HEAD_DIM = 4
SCALE = HEAD_DIM**-0.5
ATOL = 1e-6
RTOL = 1e-5


@pytest.fixture(autouse=True)
def _capacity():
    configure(max_num_seqs=4, max_model_len=32, block_size=1)
    reset_context()
    yield
    reset_context()
    reset_configuration()


def _attention() -> AscendAttention:
    return AscendAttention(NUM_HEADS, HEAD_DIM, SCALE, NUM_KV_HEADS)


def _packed(lengths: list[int], seed: int, heads: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(sum(lengths), heads, HEAD_DIM, dtype=torch.float32)


def _prefill(
    attention: AscendAttention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lengths: list[int],
    starts: list[int],
) -> torch.Tensor:
    cu = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32)
    slots = []
    for start, length in zip(starts, lengths, strict=True):
        slots.extend(range(start, start + length))
    set_context(
        True,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=max(lengths),
        max_seqlen_k=max(lengths),
        slot_mapping=torch.tensor(slots, dtype=torch.int32),
        block_tables=None,
    )
    return attention(q, k, v)


def _decode(
    attention: AscendAttention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lengths: list[int],
    blocks: list[list[int]],
) -> torch.Tensor:
    set_context(
        False,
        slot_mapping=torch.tensor([length - 1 for length in lengths], dtype=torch.int32),
        context_lens=torch.tensor(lengths, dtype=torch.int32),
        block_tables=torch.tensor(blocks, dtype=torch.int32),
        context_lens_host=lengths,
        block_tables_host=blocks,
    )
    return attention(q, k, v)


def _check(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)


def test_multiseq_prefill_matches_sequential() -> None:
    lengths = [5, 3, 7]
    starts = [0, 5, 8]
    q = _packed(lengths, 1, NUM_HEADS)
    k = _packed(lengths, 2, NUM_KV_HEADS)
    v = _packed(lengths, 3, NUM_KV_HEADS)

    actual = _prefill(_attention(), q, k, v, lengths, starts)

    offset = 0
    for length in lengths:
        reference = _prefill(
            _attention(),
            q[offset : offset + length],
            k[offset : offset + length],
            v[offset : offset + length],
            [length],
            [0],
        )
        _check(actual[offset : offset + length], reference)
        offset += length


def test_multiseq_decode_matches_sequential() -> None:
    lengths = [5, 3, 7]
    starts = [0, 5, 8]
    q = _packed(lengths, 11, NUM_HEADS)
    k = _packed(lengths, 12, NUM_KV_HEADS)
    v = _packed(lengths, 13, NUM_KV_HEADS)
    multi = _attention()
    _prefill(multi, q, k, v, lengths, starts)

    references = []
    offset = 0
    for length in lengths:
        attention = _attention()
        _prefill(
            attention,
            q[offset : offset + length],
            k[offset : offset + length],
            v[offset : offset + length],
            [length],
            [0],
        )
        references.append(attention)
        offset += length

    for step in range(3):
        q_step = _packed([1, 1, 1], 100 + step, NUM_HEADS)
        k_step = _packed([1, 1, 1], 200 + step, NUM_KV_HEADS)
        v_step = _packed([1, 1, 1], 300 + step, NUM_KV_HEADS)
        current = [length + step + 1 for length in lengths]
        actual = _decode(multi, q_step, k_step, v_step, current, [[0], [5], [8]])
        for row, reference in enumerate(references):
            expected = _decode(
                reference,
                q_step[row : row + 1],
                k_step[row : row + 1],
                v_step[row : row + 1],
                [current[row]],
                [[0]],
            )
            _check(actual[row : row + 1], expected)


def test_short_sequence_does_not_see_long_sequence() -> None:
    lengths = [1, 8]
    starts = [0, 1]
    q = _packed(lengths, 21, NUM_HEADS)
    k = _packed(lengths, 22, NUM_KV_HEADS)
    v = _packed(lengths, 23, NUM_KV_HEADS)
    multi = _attention()
    actual = _prefill(multi, q, k, v, lengths, starts)

    short = _prefill(_attention(), q[:1], k[:1], v[:1], [1], [0])
    _check(actual[:1], short)

    q_step = _packed([1, 1], 24, NUM_HEADS)
    k_step = _packed([1, 1], 25, NUM_KV_HEADS)
    v_step = _packed([1, 1], 26, NUM_KV_HEADS)
    actual_step = _decode(multi, q_step, k_step, v_step, [2, 9], [[0], [1]])
    seeded = _attention()
    _prefill(seeded, q[:1], k[:1], v[:1], [1], [0])
    short_step = _decode(seeded, q_step[:1], k_step[:1], v_step[:1], [2], [[0]])
    _check(actual_step[:1], short_step)


def test_buffers_do_not_leak_between_batches() -> None:
    reset_configuration()
    configure(max_num_seqs=2, max_model_len=16, block_size=1)
    attention = _attention()

    a_lengths = [4, 3]
    a_starts = [0, 4]
    a_q = _packed(a_lengths, 31, NUM_HEADS)
    a_k = _packed(a_lengths, 32, NUM_KV_HEADS)
    a_v = _packed(a_lengths, 33, NUM_KV_HEADS)
    a_actual = _prefill(attention, a_q, a_k, a_v, a_lengths, a_starts)
    a_q_step = _packed([1, 1], 34, NUM_HEADS)
    a_k_step = _packed([1, 1], 35, NUM_KV_HEADS)
    a_v_step = _packed([1, 1], 36, NUM_KV_HEADS)
    a_actual_step = _decode(attention, a_q_step, a_k_step, a_v_step, [5, 4], [[0], [4]])

    b_lengths = [2, 5]
    b_starts = [100, 102]
    b_q = _packed(b_lengths, 41, NUM_HEADS)
    b_k = _packed(b_lengths, 42, NUM_KV_HEADS)
    b_v = _packed(b_lengths, 43, NUM_KV_HEADS)
    b_actual = _prefill(attention, b_q, b_k, b_v, b_lengths, b_starts)
    b_q_step = _packed([1, 1], 44, NUM_HEADS)
    b_k_step = _packed([1, 1], 45, NUM_KV_HEADS)
    b_v_step = _packed([1, 1], 46, NUM_KV_HEADS)
    b_actual_step = _decode(attention, b_q_step, b_k_step, b_v_step, [3, 6], [[100], [102]])

    for lengths, q, k, v, actual, q_step, k_step, v_step, actual_step in (
        (a_lengths, a_q, a_k, a_v, a_actual, a_q_step, a_k_step, a_v_step, a_actual_step),
        (b_lengths, b_q, b_k, b_v, b_actual, b_q_step, b_k_step, b_v_step, b_actual_step),
    ):
        offset = 0
        for length in lengths:
            reference = _attention()
            reference_out = _prefill(
                reference,
                q[offset : offset + length],
                k[offset : offset + length],
                v[offset : offset + length],
                [length],
                [0],
            )
            _check(actual[offset : offset + length], reference_out)
            row = lengths.index(length)
            expected_step = _decode(
                reference,
                q_step[row : row + 1],
                k_step[row : row + 1],
                v_step[row : row + 1],
                [length + 1],
                [[0]],
            )
            _check(actual_step[row : row + 1], expected_step)
            offset += length


@pytest.mark.parametrize(
    ("block_size", "starts", "blocks"),
    [
        (1, [0, 5, 8], [[0], [5], [8]]),
        (4, [0, 8, 16], [[0], [2], [4]]),
    ],
)
def test_multiseq_keying_across_block_sizes(
    block_size: int, starts: list[int], blocks: list[list[int]]
) -> None:
    reset_configuration()
    configure(max_num_seqs=4, max_model_len=32, block_size=block_size)
    lengths = [5, 3, 7]
    q = _packed(lengths, 61, NUM_HEADS)
    k = _packed(lengths, 62, NUM_KV_HEADS)
    v = _packed(lengths, 63, NUM_KV_HEADS)
    multi = _attention()
    actual = _prefill(multi, q, k, v, lengths, starts)

    offset = 0
    references = []
    for length in lengths:
        reference = _attention()
        reference_out = _prefill(
            reference,
            q[offset : offset + length],
            k[offset : offset + length],
            v[offset : offset + length],
            [length],
            [0],
        )
        _check(actual[offset : offset + length], reference_out)
        references.append(reference)
        offset += length

    q_step = _packed([1, 1, 1], 64, NUM_HEADS)
    k_step = _packed([1, 1, 1], 65, NUM_KV_HEADS)
    v_step = _packed([1, 1, 1], 66, NUM_KV_HEADS)
    current = [length + 1 for length in lengths]
    actual_step = _decode(multi, q_step, k_step, v_step, current, blocks)
    for row, reference in enumerate(references):
        expected = _decode(
            reference,
            q_step[row : row + 1],
            k_step[row : row + 1],
            v_step[row : row + 1],
            [current[row]],
            [[0]],
        )
        _check(actual_step[row : row + 1], expected)


def test_block_size_does_not_change_results() -> None:
    lengths = [5, 3, 7]
    q = _packed(lengths, 71, NUM_HEADS)
    k = _packed(lengths, 72, NUM_KV_HEADS)
    v = _packed(lengths, 73, NUM_KV_HEADS)
    q_step = _packed([1, 1, 1], 74, NUM_HEADS)
    k_step = _packed([1, 1, 1], 75, NUM_KV_HEADS)
    v_step = _packed([1, 1, 1], 76, NUM_KV_HEADS)
    current = [length + 1 for length in lengths]

    runs = []
    for block_size, starts, blocks in (
        (1, [0, 5, 8], [[0], [5], [8]]),
        (4, [0, 8, 16], [[0], [2], [4]]),
    ):
        reset_configuration()
        configure(max_num_seqs=4, max_model_len=32, block_size=block_size)
        attention = _attention()
        prefill = _prefill(attention, q, k, v, lengths, starts)
        step = _decode(attention, q_step, k_step, v_step, current, blocks)
        runs.append((prefill, step))

    _check(runs[0][0], runs[1][0])
    _check(runs[0][1], runs[1][1])


def test_single_sequence_matches_sdpa_reference() -> None:
    length = 6
    q = _packed([length], 51, NUM_HEADS)
    k = _packed([length], 52, NUM_KV_HEADS)
    v = _packed([length], 53, NUM_KV_HEADS)
    attention = _attention()
    actual = _prefill(attention, q, k, v, [length], [0])

    repeat = NUM_HEADS // NUM_KV_HEADS
    q4 = q.transpose(0, 1).unsqueeze(0)
    k4 = k.transpose(0, 1).unsqueeze(0).repeat_interleave(repeat, dim=1)
    v4 = v.transpose(0, 1).unsqueeze(0).repeat_interleave(repeat, dim=1)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q4, k4, v4, is_causal=True, scale=SCALE
    )
    _check(actual, expected.squeeze(0).transpose(0, 1))

    q_step = _packed([1], 54, NUM_HEADS)
    k_step = _packed([1], 55, NUM_KV_HEADS)
    v_step = _packed([1], 56, NUM_KV_HEADS)
    actual_step = _decode(attention, q_step, k_step, v_step, [length + 1], [[0]])

    q4 = q_step.transpose(0, 1).unsqueeze(0)
    k4 = torch.cat([k, k_step], dim=0).transpose(0, 1).unsqueeze(0)
    v4 = torch.cat([v, v_step], dim=0).transpose(0, 1).unsqueeze(0)
    k4 = k4.repeat_interleave(repeat, dim=1)
    v4 = v4.repeat_interleave(repeat, dim=1)
    expected_step = torch.nn.functional.scaled_dot_product_attention(
        q4, k4, v4, is_causal=False, scale=SCALE
    )
    _check(actual_step, expected_step.squeeze(0).transpose(0, 1))
