"""The torch backend: the fork's CUDA path, unchanged.

Every method here forwards to the fork's ``ModelRunner`` / ``Sampler``.
The fork's KV cache is paged; the backend selects the paged step execution.

Selecting this backend must leave the pipeline byte-identical to the
pre-backend code path: the fork's config, sampler and KV pool are the
same objects, only reached through one more layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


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
            object.__setattr__(
                self,
                "dtype",
                "bfloat16" if self.device == "npu" else "float16",
            )
        if self.device == "npu":
            from .ascend_backend import AscendBackend

            object.__setattr__(self, "_ascend", AscendBackend(dtype=self.dtype))

    def _ascend_backend(self) -> Any:
        """The single Ascend delegate used by every NPU protocol method."""
        return self._ascend  # type: ignore[attr-defined]

    def make_config(self, model_path: str, **kwargs: Any) -> Any:
        """Build the fork ``Config`` for one stage."""
        if self.device == "npu":
            return self._ascend_backend().make_config(model_path, **kwargs)
        from .torch_runner import get_stage_config

        # The fork Config has no ``device`` field; ModelRunner selects CUDA
        # during initialization, so discard this backend option here.
        kwargs.pop("device", None)
        config = get_stage_config(model_path, **kwargs)
        return config

    def prepare_stage(self, config: Any) -> None:
        """Initialize the fork's process group before any model is built."""
        if self.device == "npu":
            self._ascend_backend().prepare_stage(config)
            return
        from .torch_runner import _ensure_dist

        _ensure_dist()

    def make_stage_runner(self, model_class: type, config: Any, *, family: Any = None) -> Any:
        """Build the fork-backed runner for one stage."""
        del family
        if self.device == "npu":
            return self._ascend_backend().make_stage_runner(model_class, config)
        self.prepare_stage(config)
        from .torch_runner import StageRunner

        return StageRunner(model_class=model_class, config=config)

    def make_ar_execution(self, runner: Any) -> Any:
        """Paged mix-batch steps on the torch track."""
        if self.device == "npu":
            return self._ascend_backend().make_ar_execution(runner)
        from .ar_execution import PagedARExecution

        return PagedARExecution(runner, mixed_batch=True)


__all__ = ["TorchBackend"]
