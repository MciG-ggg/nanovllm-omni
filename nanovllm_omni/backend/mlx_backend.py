"""The MLX backend: the Apple Silicon track's adapter.

This file holds the backend object only -- the device, the dtype, the
runner/config factories and the lifecycle hooks the stage calls. The runner
it builds lives in ``mlx_runner``; the shared seam is in ``base``.

``mlx`` is imported inside the methods, so importing this package pulls in
neither torch nor mlx.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .mlx_runner import MlxConfig, MlxStageRunner


@dataclass(frozen=True)
class MlxBackend:
    """MLX on Apple Silicon."""

    device: str | None = None
    """The MLX device; ``None`` means the GPU (``mx.gpu``)."""

    dtype: str | None = None
    """The MLX dtype; ``None`` means float16, the dtype the weights ship in."""

    name: str = "mlx"

    def __post_init__(self) -> None:
        if self.device is None:
            object.__setattr__(self, "device", "gpu")
        if self.dtype is None:
            object.__setattr__(self, "dtype", "float16")

    def make_config(self, model_path: str, **kwargs: Any) -> MlxConfig:
        # These shared stage kwargs belong to CUDA; MLX uses one device,
        # loads a converted model, and does not capture CUDA graphs.
        kwargs.pop("gpu_memory_utilization", None)
        kwargs.pop("tensor_parallel_size", None)
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("max_capture_bs", None)
        config = MlxConfig(
            model_path=model_path,
            dtype=kwargs.pop("dtype", None) or self.dtype,
            device=kwargs.pop("device", None) or self.device,
            kvcache_block_size=kwargs.pop("kvcache_block_size", None) or 256,
            num_kvcache_blocks=kwargs.pop("num_kvcache_blocks", None) or 64,
            max_num_seqs=kwargs.pop("max_num_seqs", None) or 512,
            max_num_batched_tokens=kwargs.pop("max_num_batched_tokens", None) or 16384,
            eos=kwargs.pop("eos", None),
        )
        if kwargs:
            raise ValueError(f"unsupported MLX config kwargs: {', '.join(sorted(kwargs))}")
        return config

    def prepare_stage(self, config: Any) -> None:
        """MLX has no process group and no graph capture to force."""
        del config

    def make_stage_runner(
        self, model_class: type, config: Any, *, family: Any = None
    ) -> MlxStageRunner:
        return MlxStageRunner(model_class=model_class, config=config, family=family)

    def make_ar_execution(self, runner: Any) -> Any:
        """One dense left-padded batch per step."""
        from .ar_execution import DenseARExecution

        return DenseARExecution(runner)

    def prepare_model_class(self, model_class: type, *, vision: bool = False) -> type:
        del vision
        return model_class

    def make_decode_helper(self, runner: Any, family: Any) -> Any:
        return family.make_decode(runner)

    def make_family_runner(self, *, torch_factory: Any, mlx_factory: Any, **kwargs: Any) -> Any:
        del torch_factory
        return mlx_factory(**kwargs)

    def make_family_support(self, *, torch_factory: Any, mlx_factory: Any) -> Any:
        del torch_factory
        return mlx_factory()

    def checkpoint_for_role(self, checkpoint: str, role: str) -> str:
        import os

        subdir = "mlx-talker" if role == "talker" else "mlx-thinker"
        path = os.path.join(checkpoint, subdir)
        if not os.path.isdir(path):
            raise FileNotFoundError(
                f"no {subdir} at {path}; run "
                f"scripts/convert_minimind_{subdir.split('-')[-1]}_mlx.py"
            )
        return path


__all__ = [
    "MlxBackend",
    "MlxConfig",
    "MlxStageRunner",
]
