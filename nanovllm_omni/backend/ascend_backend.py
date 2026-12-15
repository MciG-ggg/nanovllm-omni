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

    def make_config(self, model_path: str, **kwargs: Any) -> Any:
        """Build the fork ``Config`` for one stage."""
        from .torch_runner import get_stage_config

        kwargs.pop("device", None)
        kwargs["dtype"] = self.dtype
        config = get_stage_config(model_path, **kwargs)
        # The fork sizes paged KV from CUDA memory stats. NPU gets a
        # deterministic block count instead; AscendAttention ignores the
        # paged tensors and keeps its own contiguous cache.
        blocks_per_sequence = -(-config.max_model_len // config.kvcache_block_size)
        config.num_blocks = blocks_per_sequence * config.max_num_seqs
        return config

    def prepare_stage(self, config: Any) -> None:
        """NPU runs eager and its fork layers need the process group."""
        from .device import disable_dynamo_for_device
        from .torch_runner import _ensure_dist

        disable_dynamo_for_device(self.device)
        config.enforce_eager = True
        _ensure_dist()

    def make_stage_runner(self, model_class: type, config: Any, *, family: Any = None) -> Any:
        """Build the fork-backed runner with Ascend attention bound in."""
        import torch_npu  # noqa: F401

        del family
        from .ascend_attention import AscendAttention
        from .torch_runner import StageRunner

        attention_cls = functools.partial(
            AscendAttention,
            max_num_seqs=config.max_num_seqs,
            max_model_len=config.max_model_len,
            block_size=config.kvcache_block_size,
        )
        bound = functools.partial(model_class, attention_cls=attention_cls)
        return StageRunner(model_class=bound, config=config, device=self.device)

    def make_ar_execution(self, runner: Any) -> Any:
        """The Ascend track keeps the two-phase schedule."""
        from .ar_execution import PagedARExecution

        return PagedARExecution(runner, mixed_batch=False)

    def prepare_model_class(self, model_class: type, *, vision: bool = False) -> type:
        if not vision:
            return model_class
        # Plain transformers vision tower: eager attention avoids an
        # SDPA/flash backend dependency on torch.npu.
        return functools.partial(model_class, vision_attn_implementation="eager")

    def make_decode_helper(self, runner: Any, family: Any) -> Any:
        del runner, family
        return None

    def make_family_runner(self, *, torch_factory: Any, mlx_factory: Any, **kwargs: Any) -> Any:
        del torch_factory, mlx_factory, kwargs
        raise ValueError("MiniMind talker has no Ascend runner")

    def make_family_support(self, *, torch_factory: Any, mlx_factory: Any) -> Any:
        del mlx_factory
        return torch_factory()

    def checkpoint_for_role(self, checkpoint: str, role: str) -> str:
        del role
        return checkpoint


__all__ = ["AscendBackend"]
