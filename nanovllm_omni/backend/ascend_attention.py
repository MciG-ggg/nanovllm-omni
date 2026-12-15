"""Ascend attention: contiguous per-sequence KV plus ``torch_npu`` fused attention.

Milestone 2 (2026-12-12): multi-sequence prefill and decode on a contiguous
per-sequence cache. CPU runs use SDPA. On 910B (2026-12-13) the fused kernel
ignored ``sparse_mode=3`` and returned full attention; the verified recipe is
``sparse_mode=0`` plus an explicit bool mask. Single-sequence causal is
verified; the multi-sequence SS mask is exercised by
``tests/test_ascend_npu_numerics.py``. Prefix cache and chunked prefill stay
unsupported and raise explicitly.

Decode uses IFA v2 (``npu_fused_infer_attention_score_v2``), which takes the
KV-head count directly and therefore needs no GQA expansion. Prefill keeps v1
plus the explicit expansion.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
from nanovllm.utils.context import get_context
from torch import nn
from torch.nn import functional

_CAPACITY = {"max_num_seqs": 1, "max_model_len": 4096, "block_size": 256}
_CONFIGURED: tuple[int, int, int] | None = None


def configure(*, max_num_seqs: int, max_model_len: int, block_size: int) -> None:
    """Set the cache budget for attention modules created afterwards.

    The capacity is process-global: all Ascend attention layers in one model
    must agree. A second configure with different values raises instead of
    silently changing the meaning of an already-built layer.
    """
    global _CONFIGURED
    if max_num_seqs < 1 or max_model_len < 1 or block_size < 1:
        raise ValueError(
            f"bad Ascend capacity: max_num_seqs={max_num_seqs} "
            f"max_model_len={max_model_len} block_size={block_size}"
        )
    requested = (int(max_num_seqs), int(max_model_len), int(block_size))
    if _CONFIGURED is not None and requested != _CONFIGURED:
        raise RuntimeError(
            "Ascend capacity is process-global; call reset_configuration() before "
            f"changing it (configured {_CONFIGURED}, requested {requested})"
        )
    _CONFIGURED = requested
    _CAPACITY.update(
        max_num_seqs=requested[0],
        max_model_len=requested[1],
        block_size=requested[2],
    )


def reset_configuration() -> None:
    """Restore the defaults; tests use this between cases."""
    global _CONFIGURED
    _CONFIGURED = None
    _CAPACITY.update(max_num_seqs=1, max_model_len=4096, block_size=256)


def _diffs(cu: torch.Tensor) -> list[int]:
    values = [int(value) for value in cu.tolist()]
    if len(values) < 2:
        return []
    return [values[i + 1] - values[i] for i in range(len(values) - 1)]


def _repeat_kv(
    k: torch.Tensor, v: torch.Tensor, num_heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    repeat = num_heads // k.shape[1]
    if repeat == 1:
        return k, v
    return k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)


def _sdpa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lens: list[int],
    kv_lens: list[int],
    num_heads: int,
    scale: float,
) -> torch.Tensor:
    """Causal SDPA per segment; segments never attend to each other."""
    outputs = []
    q_offset = 0
    kv_offset = 0
    for q_len, kv_len in zip(q_lens, kv_lens, strict=True):
        q_seg = q[q_offset : q_offset + q_len].transpose(0, 1).unsqueeze(0)
        k_seg = k[kv_offset : kv_offset + kv_len].transpose(0, 1).unsqueeze(0)
        v_seg = v[kv_offset : kv_offset + kv_len].transpose(0, 1).unsqueeze(0)
        k_seg, v_seg = _repeat_kv(k_seg, v_seg, num_heads)
        out = functional.scaled_dot_product_attention(
            q_seg, k_seg, v_seg, is_causal=True, scale=scale
        )
        outputs.append(out.squeeze(0).transpose(0, 1))
        q_offset += q_len
        kv_offset += kv_len
    if not outputs:
        return q.new_zeros((0, num_heads, q.shape[-1]))
    return torch.cat(outputs, dim=0)


def _sdpa_decode(
    q: torch.Tensor,
    entries: list[tuple[torch.Tensor, torch.Tensor]],
    lengths: list[int],
    num_heads: int,
    scale: float,
) -> torch.Tensor:
    """One query per sequence; it sees the whole cached prefix (not causal)."""
    outputs = []
    for row, ((k_cache, v_cache), length) in enumerate(zip(entries, lengths, strict=True)):
        q_row = q[row : row + 1].transpose(0, 1).unsqueeze(0)
        k_row = k_cache[:length].transpose(0, 1).unsqueeze(0)
        v_row = v_cache[:length].transpose(0, 1).unsqueeze(0)
        k_row, v_row = _repeat_kv(k_row, v_row, num_heads)
        out = functional.scaled_dot_product_attention(
            q_row, k_row, v_row, is_causal=False, scale=scale
        )
        outputs.append(out.squeeze(0).transpose(0, 1))
    if not outputs:
        return q.new_zeros((0, num_heads, q.shape[-1]))
    return torch.cat(outputs, dim=0)


def _use_npu(q: torch.Tensor) -> bool:
    if q.device.type != "npu":
        return False
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return True


def _npu_seq_lengths(lengths: list[int]) -> list[int]:
    """Cumulative end offsets in the form ``npu_fusion_attention`` wants.

    TND varlen takes the prefix sum, not per-sequence lengths: ``[27, 23]``
    becomes ``[27, 50]``. A single sequence is ``[L]`` under both readings,
    which is why single-sequence calls worked. Trailing zeros mean unused
    batch slots; they are not an EOD marker.
    """
    total = 0
    out = []
    for length in lengths:
        total += length
        out.append(total)
    return out


def _causal_mask(max_q: int, max_kv: int, *, device: torch.device) -> torch.Tensor:
    """Bool mask for ``npu_fusion_attention``; True means masked.

    Bottom-right aligned: query row ``i`` may see keys ``j <= i + (max_kv - max_q)``.
    With ``max_q == max_kv`` this is the strict upper triangle.
    """
    rows = torch.arange(max_q, device=device).unsqueeze(1)
    cols = torch.arange(max_kv, device=device).unsqueeze(0)
    return cols > rows + (max_kv - max_q)


def _npu_fusion_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    scale: float,
    q_lens: list[int],
    kv_lens: list[int],
    causal: bool,
) -> torch.Tensor:
    """TND varlen fused attention; q, k, v are packed ``[T, H, D]``.

    ``sparse_mode=3`` did not apply a causal mask on 910B (five modes all
    matched full attention), so the mask is explicit and ``sparse_mode=0``.
    Both length lists are cumulative end offsets (see ``_npu_seq_lengths``).
    """
    import torch_npu

    # v1 npu_fusion_attention has only a query-head count, no KV-head
    # count; GQA must be expanded explicitly. This is the same helper and
    # the same kv-major order as the SDPA fallback, so q head i maps to
    # kv head i // repeat.
    k, v = _repeat_kv(k, v, num_heads)
    q_seq = _npu_seq_lengths(q_lens)
    kv_seq = _npu_seq_lengths(kv_lens)
    mask_kwargs = {}
    if causal:
        mask_kwargs = {
            "atten_mask": _causal_mask(max(q_lens), max(kv_lens), device=q.device),
            "gen_mask_parallel": False,
        }
    # Decode has q_len=1 and sees the whole prefix: no mask is the
    # full-attention mode, and rows are segmented by actual_seq_kvlen.
    # An all-False SS mask is the card-side alternative if needed.

    output = torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        num_heads,
        "TND",
        scale=scale,
        keep_prob=1.0,
        actual_seq_qlen=q_seq,
        actual_seq_kvlen=kv_seq,
        sparse_mode=0,
        **mask_kwargs,
    )
    return output[0]


def _npu_ifa_v2_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lengths: list[int],
    num_heads: int,
    num_kv_heads: int,
    scale: float,
) -> torch.Tensor:
    """Decode-only IFA v2; native GQA, cumulative ``actual_seq_kvlen``.

    ``k`` / ``v`` are packed ``[T_kv, H_kv, D]`` segments. Unlike v1, v2
    takes ``num_key_value_heads`` directly, so decode must not expand the
    KV heads (prefill still runs v1 and still expands them).
    """
    import torch_npu

    output = torch_npu.npu_fused_infer_attention_score_v2(
        q,
        k,
        v,
        actual_seq_qlen=_npu_seq_lengths([1] * len(lengths)),
        actual_seq_kvlen=_npu_seq_lengths(lengths),
        num_query_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        input_layout="TND",
        softmax_scale=scale,
        sparse_mode=0,
        pre_tokens=65535,
        next_tokens=65535,
    )
    return output[0]


class AscendAttention(nn.Module):
    """Contiguous per-sequence KV for the Ascend track."""

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        scale: float,
        num_kv_heads: int,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])
        self._max_num_seqs = int(_CAPACITY["max_num_seqs"])
        self._max_model_len = int(_CAPACITY["max_model_len"])
        self._block_size = int(_CAPACITY["block_size"])
        self._slot_caches: OrderedDict[int, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._packed_k: torch.Tensor | None = None
        self._packed_v: torch.Tensor | None = None
        self._stateless = False

    def begin_stateless(self) -> None:
        """Mark the next forward as a no-cache full-sequence recapture."""
        self._stateless = True

    def end_stateless(self) -> None:
        """Return to the normal paged-cache path."""
        self._stateless = False

    def _cache_for(self, key: int, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # One contiguous cache per sequence, keyed by its first block id.
        # The scheduler's block table remains the authority; the LRU bound
        # is max_num_seqs, so an active sequence is never evicted.
        entry = self._slot_caches.get(key)
        if entry is not None:
            self._slot_caches.move_to_end(key)
            return entry
        if len(self._slot_caches) >= self._max_num_seqs:
            self._slot_caches.popitem(last=False)
        k_cache = torch.zeros(
            (self._max_model_len, self.num_kv_heads, self.head_dim),
            dtype=q.dtype,
            device=q.device,
        )
        v_cache = torch.zeros_like(k_cache)
        entry = (k_cache, v_cache)
        self._slot_caches[key] = entry
        return entry

    def _packed_for(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        capacity = self._max_num_seqs * self._max_model_len
        shape = (capacity, self.num_kv_heads, self.head_dim)
        if (
            self._packed_k is None
            or self._packed_k.shape != shape
            or self._packed_k.dtype != q.dtype
            or self._packed_k.device != q.device
        ):
            self._packed_k = torch.empty(shape, dtype=q.dtype, device=q.device)
            self._packed_v = torch.empty(shape, dtype=q.dtype, device=q.device)
        return self._packed_k, self._packed_v

    def _prefill(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, context) -> torch.Tensor:
        if context.block_tables is not None:
            raise NotImplementedError("prefix cache / chunked prefill is not wired on Ascend yet")
        cu_q = context.cu_seqlens_q
        cu_k = context.cu_seqlens_k
        if cu_q is None or cu_k is None:
            raise ValueError("AscendAttention prefill needs cu_seqlens_q/k")
        q_lens = _diffs(cu_q)
        kv_lens = _diffs(cu_k)
        if q_lens != kv_lens:
            raise NotImplementedError("chunked prefill is not wired on Ascend")

        # Warmup has no block table, so slot_mapping is empty. Recapture
        # marks the step stateless explicitly and must not write live slots.
        slots = context.slot_mapping
        stateless = self._stateless or slots is None or slots.numel() == 0
        if not stateless:
            offset = 0
            for length in q_lens:
                slot = int(slots[offset].item())
                if slot % self._block_size != 0:
                    raise NotImplementedError("chunked prefill is not wired on Ascend")
                key = slot // self._block_size
                k_cache, v_cache = self._cache_for(key, q)
                if length > self._max_model_len:
                    raise ValueError(
                        f"sequence length {length} exceeds max_model_len {self._max_model_len}"
                    )
                k_cache[:length].copy_(k[offset : offset + length])
                v_cache[:length].copy_(v[offset : offset + length])
                offset += length
            last_key = next(reversed(self._slot_caches))
            self.k_cache, self.v_cache = self._slot_caches[last_key]

        if _use_npu(q):
            return _npu_fusion_attention(
                q, k, v, self.num_heads, self.scale, q_lens, kv_lens, causal=True
            )
        return _sdpa_prefill(q, k, v, q_lens, kv_lens, self.num_heads, self.scale)

    def _decode(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, context) -> torch.Tensor:
        if self._stateless:
            raise RuntimeError("stateless decode is not supported")
        block_tables = context.block_tables
        context_lens = context.context_lens
        if block_tables is None or context_lens is None:
            raise ValueError("AscendAttention decode needs block_tables and context_lens")
        # ``prepare_decode`` stores host copies. Reading the device tensors
        # here costs one sync per layer, which is illegal under graph
        # capture; keep the device fallback only for manual/CPU callers.
        if context.context_lens_host is not None:
            lengths = list(context.context_lens_host)
        else:
            lengths = [int(value) for value in context_lens.tolist()]
        if context.block_tables_host is not None:
            keys = [row[0] for row in context.block_tables_host]
        else:
            keys = [int(block_tables[row, 0].item()) for row in range(len(lengths))]
        if len(lengths) != q.shape[0]:
            raise ValueError(f"context_lens {len(lengths)} != batch {q.shape[0]}")

        entries = []
        for row, (length, key) in enumerate(zip(lengths, keys, strict=True)):
            # ``key`` and ``length`` are host values from Context, so this
            # loop does no device->host sync (required for graph capture).
            entry = self._slot_caches.get(key)
            if entry is None:
                raise RuntimeError(f"decode for block {key} without a prefill")
            self._slot_caches.move_to_end(key)
            k_cache, v_cache = entry
            if length > self._max_model_len:
                raise ValueError(
                    f"sequence length {length} exceeds max_model_len {self._max_model_len}"
                )
            k_cache[length - 1].copy_(k[row])
            v_cache[length - 1].copy_(v[row])
            entries.append(entry)
        if entries:
            self.k_cache, self.v_cache = entries[0]

        if _use_npu(q):
            # IFA v2's decode kernel rejects fp32 with 561103, so fp32 keeps
            # the v1 path (which also takes native KV heads and expands them
            # internally). bf16/fp16 use v2, the path the graph work needs.
            use_v2 = q.dtype != torch.float32
            if len(entries) == 1:
                # Single sequence: read the live cache directly.
                k_attn = entries[0][0][: lengths[0]]
                v_attn = entries[0][1][: lengths[0]]
            else:
                # Separate per-sequence caches still need one packed tensor
                # for a multi-sequence v2 call.
                total = sum(lengths)
                packed_k, packed_v = self._packed_for(q)
                offset = 0
                for (k_cache, v_cache), length in zip(entries, lengths, strict=True):
                    packed_k[offset : offset + length].copy_(k_cache[:length])
                    packed_v[offset : offset + length].copy_(v_cache[:length])
                    offset += length
                k_attn = packed_k[:total]
                v_attn = packed_v[:total]
            if use_v2:
                return _npu_ifa_v2_decode(
                    q,
                    k_attn,
                    v_attn,
                    lengths,
                    self.num_heads,
                    self.num_kv_heads,
                    self.scale,
                )
            return _npu_fusion_attention(
                q,
                k_attn,
                v_attn,
                self.num_heads,
                self.scale,
                [1] * len(lengths),
                lengths,
                causal=False,
            )
        return _sdpa_decode(q, entries, lengths, self.num_heads, self.scale)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        context = get_context()
        if context.is_prefill:
            return self._prefill(q, k, v, context)
        return self._decode(q, k, v, context)


__all__ = ["AscendAttention", "configure", "reset_configuration"]
