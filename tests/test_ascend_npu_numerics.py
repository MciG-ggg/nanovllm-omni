"""Ascend fused-attention numerics on a real NPU.

These tests skip when no Ascend card is present. They are a numerical
sanity check against per-segment SDPA, not cross-vendor bit parity
(ADR 0028「边界」). The fp32 bound is tight because the 910B fused kernel
matched SDPA exactly in the 2026-12-13 probe; bf16 gets a relative
bound because its 8-bit mantissa cannot match fp32.
"""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional

from nanovllm_omni.backend.ascend_attention import (
    _causal_mask,
    _npu_fusion_attention,
    _npu_ifa_v2_decode,
    _npu_seq_lengths,
    _repeat_kv,
    _sdpa_decode,
    _sdpa_prefill,
)

FP32_ABS_TOL = 1e-5
BF16_REL_TOL = 2e-2


def _npu_ready() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return torch.npu.is_available()


requires_npu = pytest.mark.skipif(not _npu_ready(), reason="requires Ascend NPU + torch_npu")


def _maxdiff(out: torch.Tensor, ref: torch.Tensor) -> float:
    return (out.float().cpu() - ref.float().cpu()).abs().max().item()


def _sdpa_prefill_offset(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lens: list[int],
    kv_lens: list[int],
    num_heads: int,
    scale: float,
) -> torch.Tensor:
    """Per-segment SDPA with a bottom-right causal mask.

    PyTorch's ``is_causal=True`` is top-left aligned for q_len != kv_len;
    a cached prefix needs the bottom-right form, so build the mask.
    """
    outputs = []
    q_offset = 0
    kv_offset = 0
    for q_len, kv_len in zip(q_lens, kv_lens, strict=True):
        q_seg = q[q_offset : q_offset + q_len].transpose(0, 1).unsqueeze(0)
        k_seg = k[kv_offset : kv_offset + kv_len].transpose(0, 1).unsqueeze(0)
        v_seg = v[kv_offset : kv_offset + kv_len].transpose(0, 1).unsqueeze(0)
        k_seg, v_seg = _repeat_kv(k_seg, v_seg, num_heads)
        allowed = torch.tril(torch.ones(q_len, kv_len, dtype=torch.bool), diagonal=kv_len - q_len)
        out = functional.scaled_dot_product_attention(
            q_seg, k_seg, v_seg, attn_mask=allowed, scale=scale
        )
        outputs.append(out.squeeze(0).transpose(0, 1))
        q_offset += q_len
        kv_offset += kv_len
    return torch.cat(outputs, dim=0)


def test_seq_lengths_are_cumulative_end_offsets() -> None:
    assert _npu_seq_lengths([27]) == [27]
    assert _npu_seq_lengths([27, 23]) == [27, 50]


def test_causal_mask_is_the_strict_upper_triangle() -> None:
    mask = _causal_mask(3, 3, device=torch.device("cpu"))
    expected = torch.tensor(
        [
            [False, True, True],
            [False, False, True],
            [False, False, False],
        ]
    )
    assert torch.equal(mask, expected)


def test_causal_mask_is_bottom_right_aligned() -> None:
    mask = _causal_mask(2, 3, device=torch.device("cpu"))
    expected = torch.tensor(
        [
            [False, False, True],
            [False, False, False],
        ]
    )
    assert torch.equal(mask, expected)


@requires_npu
def test_single_sequence_causal_matches_sdpa() -> None:
    torch.manual_seed(0)
    length, heads, kv_heads, dim = 27, 4, 2, 16
    scale = dim**-0.5
    q = torch.randn(length, heads, dim, device="npu", dtype=torch.float32)
    k = torch.randn(length, kv_heads, dim, device="npu", dtype=torch.float32)
    v = torch.randn(length, kv_heads, dim, device="npu", dtype=torch.float32)

    out = _npu_fusion_attention(q, k, v, heads, scale, [length], [length], causal=True)
    ref = _sdpa_prefill(q.cpu(), k.cpu(), v.cpu(), [length], [length], heads, scale)

    assert _maxdiff(out, ref) <= FP32_ABS_TOL


@requires_npu
def test_single_sequence_causal_bf16_within_relative_tolerance() -> None:
    torch.manual_seed(1)
    length, heads, kv_heads, dim = 27, 4, 2, 16
    scale = dim**-0.5
    q = torch.randn(length, heads, dim, device="npu", dtype=torch.bfloat16)
    k = torch.randn(length, kv_heads, dim, device="npu", dtype=torch.bfloat16)
    v = torch.randn(length, kv_heads, dim, device="npu", dtype=torch.bfloat16)

    out = _npu_fusion_attention(q, k, v, heads, scale, [length], [length], causal=True)
    ref = _sdpa_prefill(
        q.float().cpu(), k.float().cpu(), v.float().cpu(), [length], [length], heads, scale
    )

    assert _maxdiff(out, ref) <= BF16_REL_TOL * ref.abs().max().item()


@requires_npu
def test_multi_sequence_causal_matches_sdpa() -> None:
    torch.manual_seed(2)
    lengths = [27, 23]
    heads, kv_heads, dim = 4, 2, 16
    scale = dim**-0.5
    q = torch.randn(sum(lengths), heads, dim, device="npu", dtype=torch.float32)
    k = torch.randn(sum(lengths), kv_heads, dim, device="npu", dtype=torch.float32)
    v = torch.randn(sum(lengths), kv_heads, dim, device="npu", dtype=torch.float32)

    out = _npu_fusion_attention(q, k, v, heads, scale, lengths, lengths, causal=True)
    ref = _sdpa_prefill(q.cpu(), k.cpu(), v.cpu(), lengths, lengths, heads, scale)

    assert _maxdiff(out, ref) <= FP32_ABS_TOL


@requires_npu
def test_smolvlm_gqa_attention_shape_matches_sdpa() -> None:
    """Exact SmolVLM heads (15 q / 5 kv / 64 dim), fp32 and bf16."""
    torch.manual_seed(5)
    length, heads, kv_heads, dim = 32, 15, 5, 64
    scale = dim**-0.5
    for dtype, tol in (
        (torch.float32, FP32_ABS_TOL),
        (torch.bfloat16, None),
    ):
        q = torch.randn(length, heads, dim, device="npu", dtype=dtype)
        k = torch.randn(length, kv_heads, dim, device="npu", dtype=dtype)
        v = torch.randn(length, kv_heads, dim, device="npu", dtype=dtype)

        out = _npu_fusion_attention(q, k, v, heads, scale, [length], [length], causal=True)
        ref = _sdpa_prefill(
            q.float().cpu(), k.float().cpu(), v.float().cpu(), [length], [length], heads, scale
        )

        diff = _maxdiff(out, ref)
        if tol is None:
            assert diff <= BF16_REL_TOL * ref.abs().max().item()
        else:
            assert diff <= tol


@requires_npu
@pytest.mark.parametrize(
    ("dtype", "tol"),
    [(torch.float32, FP32_ABS_TOL), (torch.float16, 2e-3)],
)
def test_gqa_forward_matches_sdpa(dtype, tol) -> None:
    """Real AscendAttention path: GQA prefill then decode, 15 q / 5 kv."""
    from nanovllm.utils.context import reset_context, set_context

    from nanovllm_omni.backend.ascend_attention import (
        AscendAttention,
        configure,
        reset_configuration,
    )

    length, heads, kv_heads, dim = 8, 15, 5, 64
    scale = dim**-0.5
    reset_configuration()
    configure(max_num_seqs=1, max_model_len=64, block_size=256)
    try:
        attention = AscendAttention(heads, dim, scale, kv_heads)
        q = torch.randn(length, heads, dim, device="npu", dtype=dtype)
        k = torch.randn(length, kv_heads, dim, device="npu", dtype=dtype)
        v = torch.randn(length, kv_heads, dim, device="npu", dtype=dtype)
        cu = torch.tensor([0, length], dtype=torch.int32, device="npu")
        slots = torch.zeros(1, dtype=torch.int64, device="npu")
        set_context(True, cu, cu, length, length, slots)
        out = attention(q, k, v)
        reset_context()
        ref = _sdpa_prefill(
            q.float().cpu(), k.float().cpu(), v.float().cpu(), [length], [length], heads, scale
        )
        assert _maxdiff(out, ref) <= tol

        next_q = torch.randn(1, heads, dim, device="npu", dtype=dtype)
        next_k = torch.randn(1, kv_heads, dim, device="npu", dtype=dtype)
        next_v = torch.randn(1, kv_heads, dim, device="npu", dtype=dtype)
        context_lens = torch.tensor([length + 1], dtype=torch.int32, device="npu")
        block_tables = torch.tensor([[0]], dtype=torch.int32, device="npu")
        set_context(
            False,
            slot_mapping=torch.tensor([length], dtype=torch.int64, device="npu"),
            context_lens=context_lens,
            block_tables=block_tables,
            context_lens_host=[length + 1],
            block_tables_host=[[0]],
        )
        out_decode = attention(next_q, next_k, next_v)
        reset_context()
        full_k = torch.cat([k, next_k], dim=0)
        full_v = torch.cat([v, next_v], dim=0)
        ref_decode = _sdpa_decode(
            next_q.float().cpu(),
            [(full_k.float().cpu(), full_v.float().cpu())],
            [length + 1],
            heads,
            scale,
        )
        assert _maxdiff(out_decode, ref_decode) <= tol
    finally:
        reset_context()
        reset_configuration()


@requires_npu
def test_multi_sequence_causal_with_a_cached_prefix_matches_sdpa() -> None:
    torch.manual_seed(3)
    q_lens = [6, 5]
    kv_lens = [8, 7]
    heads, kv_heads, dim = 4, 2, 16
    scale = dim**-0.5
    q = torch.randn(sum(q_lens), heads, dim, device="npu", dtype=torch.float32)
    k = torch.randn(sum(kv_lens), kv_heads, dim, device="npu", dtype=torch.float32)
    v = torch.randn(sum(kv_lens), kv_heads, dim, device="npu", dtype=torch.float32)

    out = _npu_fusion_attention(q, k, v, heads, scale, q_lens, kv_lens, causal=True)
    ref = _sdpa_prefill_offset(q.cpu(), k.cpu(), v.cpu(), q_lens, kv_lens, heads, scale)

    assert _maxdiff(out, ref) <= FP32_ABS_TOL


@requires_npu
def test_decode_matches_sdpa() -> None:
    torch.manual_seed(4)
    lengths = [10, 20]
    heads, kv_heads, dim = 4, 2, 16
    scale = dim**-0.5
    q = torch.randn(len(lengths), heads, dim, device="npu", dtype=torch.float32)
    k = torch.randn(sum(lengths), kv_heads, dim, device="npu", dtype=torch.float32)
    v = torch.randn(sum(lengths), kv_heads, dim, device="npu", dtype=torch.float32)

    out = _npu_fusion_attention(q, k, v, heads, scale, [1] * len(lengths), lengths, causal=False)
    entries = []
    offset = 0
    for length in lengths:
        entries.append((k[offset : offset + length].cpu(), v[offset : offset + length].cpu()))
        offset += length
    ref = _sdpa_decode(q.cpu(), entries, lengths, heads, scale)

    assert _maxdiff(out, ref) <= FP32_ABS_TOL


@requires_npu
def test_ifa_v2_decode_multi_sequence_matches_sdpa() -> None:
    """v2 (bf16) decode takes cumulative ``actual_seq_kvlen`` and native GQA."""
    torch.manual_seed(6)
    lengths = [10, 20]
    heads, kv_heads, dim = 4, 2, 16
    scale = dim**-0.5
    dtype = torch.bfloat16
    q = torch.randn(len(lengths), heads, dim, device="npu", dtype=dtype)
    k = torch.randn(sum(lengths), kv_heads, dim, device="npu", dtype=dtype)
    v = torch.randn(sum(lengths), kv_heads, dim, device="npu", dtype=dtype)

    out = _npu_ifa_v2_decode(q, k, v, lengths, heads, kv_heads, scale)
    entries = []
    offset = 0
    for length in lengths:
        entries.append(
            (
                k[offset : offset + length].float().cpu(),
                v[offset : offset + length].float().cpu(),
            )
        )
        offset += length
    ref = _sdpa_decode(q.float().cpu(), entries, lengths, heads, scale)

    assert _maxdiff(out, ref) <= BF16_REL_TOL * ref.abs().max().item()
