"""The torch backend: the fork's CUDA path, unchanged.

Every method here forwards to the fork's ``ModelRunner`` / ``Sampler``.
This file decides only what the backend *says* it can do -- ``varlen``
because the fork's attention is a variable-length kernel over a paged KV
cache, ``graph`` because the fork captures CUDA Graphs.

Selecting this backend must leave the pipeline byte-identical to the
pre-backend code path: the fork's config, sampler and KV pool are the
same objects, only reached through one more layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .base import BackendCapabilities


@dataclass(frozen=True)
class TorchBackend:
    """Torch + CUDA (or any device the fork accepts)."""

    device: str | None = None
    """The torch device; ``None`` means the local one (cuda, else mps, else cpu)."""

    dtype: str | None = None
    """The torch dtype; ``None`` means float16, the dtype the released weights ship in."""

    name: str = "torch"

    def __post_init__(self) -> None:
        if self.device is None:
            from .device import default_torch_device

            object.__setattr__(self, "device", default_torch_device())
        if self.dtype is None:
            object.__setattr__(self, "dtype", "float16")

    @property
    def capabilities(self) -> BackendCapabilities:
        npu = self.device == "npu"
        return BackendCapabilities(
            varlen=True,
            # CUDA Graph has no Ascend equivalent; torch_npu runs eager.
            graph=not npu,
            max_batch=None,
        )

    def make_config(self, model_path: str, **kwargs: Any) -> Any:
        """Build the fork ``Config`` for one stage."""
        from ..engine.stage_runner import get_stage_config

        # The fork Config has no ``device`` field; ModelRunner selects CUDA
        # during initialization, so discard this backend option here.
        kwargs.pop("device", None)
        config = get_stage_config(model_path, **kwargs)
        if self.device == "npu":
            # The fork sizes paged KV from CUDA memory stats. NPU needs a
            # deterministic block count, same derivation as AscendBackend.
            blocks_per_sequence = -(-config.max_model_len // config.kvcache_block_size)
            config.num_blocks = blocks_per_sequence * config.max_num_seqs
        return config

    def make_stage_runner(self, model_class: type, config: Any) -> Any:
        """Build the fork-backed runner for one stage."""
        from ..engine.stage_runner import StageRunner

        if self.device == "npu":
            from .device import disable_dynamo_for_device

            disable_dynamo_for_device(self.device)
            # CUDA Graph capture is CUDA-only; the npu path is eager-only.
            config.enforce_eager = True
            return StageRunner(model_class=model_class, config=config, device=self.device)
        return StageRunner(model_class=model_class, config=config)

    def model_path(self, checkpoint: str, *, role: str = "thinker") -> str:
        """A thinker-shaped weight dir, or the checkpoint itself for a talker."""
        if role == "talker":
            return checkpoint
        from ..models.minimind_omni.stage import _thinker_only_dir

        return _thinker_only_dir(checkpoint)


__all__ = ["TorchBackend"]
