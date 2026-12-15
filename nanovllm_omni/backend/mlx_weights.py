"""Safetensors stay mapped until the first forward reads them. See ADR 0029."""

from __future__ import annotations

from typing import Any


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
    """Copy this module's parameters into Metal on the first call."""
    # ``id`` is reused after collection, and a process-global set never shrinks.
    if getattr(model, "_params_realized", False):
        return
    parameters = getattr(model, "parameters", None)
    if parameters is None:
        return
    import mlx.core as mx

    mx.eval(parameters())
    model._params_realized = True


__all__ = ["load_mapped_weights", "load_mlx_lm", "load_mlx_vlm", "realize_once"]
