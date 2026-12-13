"""The Ascend backend: ``torch_npu`` with contiguous-KV attention.

Torch is the same dialect on NPU, so this backend reuses the fork's
``ModelRunner`` instead of reimplementing step execution. It differs in
two places only: the runner gets ``device="npu"``, and the model class is
bound to ``AscendAttention`` through ``functools.partial`` -- no fork
attention file is modified (see ADR 0028).

Milestone 1 is one sequence, no prefix cache, no graph capture.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

from .base import BackendCapabilities


@dataclass(frozen=True)
class AscendBackend:
    """Ascend NPU through ``torch_npu``; thinker only."""

    device: str = "npu"
    dtype: str = "bfloat16"
    name: str = "ascend"

    def __post_init__(self) -> None:
        # The stage forwards its torch device ("cpu" on a CUDA-less host);
        # this backend only ever runs on the NPU.
        object.__setattr__(self, "device", "npu")

    @property
    def capabilities(self) -> BackendCapabilities:
        # Milestone 2 code landed on 2026-12-12: multi-sequence prefill/decode
        # and a preallocated per-sequence cache, validated on CPU through the
        # SDPA fallback. varlen stays False until a real-card run validates the
        # NPU path. Prefix cache is still not wired on Ascend (the CUDA track
        # hits it inside one session). Graph capture is not planned.
        return BackendCapabilities(varlen=False, graph=False, max_batch=None)

    def make_config(self, model_path: str, **kwargs: Any) -> Any:
        """Build the fork ``Config`` for one stage."""
        from ..engine.stage_runner import get_stage_config

        kwargs.pop("device", None)
        kwargs["dtype"] = self.dtype
        config = get_stage_config(model_path, **kwargs)
        # The fork sizes paged KV from CUDA memory stats. NPU gets a
        # deterministic block count instead; AscendAttention ignores the
        # paged tensors and keeps its own contiguous cache.
        blocks_per_sequence = -(-config.max_model_len // config.kvcache_block_size)
        config.num_blocks = blocks_per_sequence * config.max_num_seqs
        return config

    def make_stage_runner(self, model_class: type, config: Any) -> Any:
        """Build the fork-backed runner with Ascend attention bound in."""
        import torch_npu  # noqa: F401

        from .device import disable_dynamo_for_device

        # Inductor on NPU needs triton-ascend's triton_key; the stock
        # PyPI triton lacks it, so the NPU path runs eager until that is
        # installed and verified.
        disable_dynamo_for_device(self.device)
        from ..engine.stage_runner import StageRunner
        from .ascend_attention import AscendAttention, configure

        # CUDA graph capture is CUDA-only; the stage defaults it on.
        config.enforce_eager = True
        # AscendAttention keeps per-sequence contiguous caches; give it the
        # same budget the runner derives num_blocks from.
        configure(
            max_num_seqs=config.max_num_seqs,
            max_model_len=config.max_model_len,
            block_size=config.kvcache_block_size,
        )
        bound = functools.partial(model_class, attention_cls=AscendAttention)
        return StageRunner(model_class=bound, config=config, device=self.device)

    def model_path(self, checkpoint: str, *, role: str = "thinker") -> str:
        """Same weight directory as the torch track."""
        from .torch_backend import TorchBackend

        return TorchBackend.model_path(self, checkpoint, role=role)


__all__ = ["AscendBackend"]
