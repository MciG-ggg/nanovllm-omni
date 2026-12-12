"""Safetensors stay mapped until the first forward reads them. See ADR 0029."""

from __future__ import annotations

from typing import Any

_realized: set[int] = set()


def load_mlx_lm(path: str) -> tuple[Any, Any]:
    """An ``mlx_lm`` model whose parameters are still the file mapping."""
    from mlx_lm.utils import load as mlx_load

    return mlx_load(path, lazy=True)


def load_mlx_vlm(path: str) -> tuple[Any, Any]:
    """An ``mlx_vlm`` model whose parameters are still the file mapping."""
    from mlx_vlm.utils import load as mlx_vlm_load

    return mlx_vlm_load(path, lazy=True)


def load_mapped_weights(path: str) -> dict[str, Any]:
    """One safetensors file, mapped, not realized."""
    import mlx.core as mx

    return mx.load(path)


def realize_once(model: Any) -> None:
    """Copy mapped parameters into Metal on the first call for this model."""
    if id(model) in _realized:
        return
    # ``tests/test_mlx_backend.py`` stubs the model. A real module has this.
    parameters = getattr(model, "parameters", None)
    if parameters is None:
        return
    import mlx.core as mx

    mx.eval(parameters())
    _realized.add(id(model))
