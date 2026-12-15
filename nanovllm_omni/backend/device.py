"""Device resolution, shared by the backends and the family helpers.

One place decides what "the local torch device" means, so the stage and
the backend cannot disagree about it.
"""

from __future__ import annotations


def default_torch_device(*, include_mps: bool = True) -> str:
    """Return the local torch device: cuda -> npu -> mps (optional) -> cpu.

    The fork-backed AR paths pass ``include_mps=False`` because the fork has
    no MPS execution path; other torch-family helper paths keep MPS on Mac.
    """
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass
    else:
        if torch.npu.is_available():
            return "npu"
    if include_mps and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def disable_dynamo_for_device(device: str) -> None:
    """Disable ``torch.compile`` on Ascend NPU.

    The fork decorates layernorm/activation/rotary/sampler with
    ``torch.compile``. Inductor on NPU needs ``triton-ascend``'s
    ``triton_key``; the stock PyPI triton does not provide it. Until
    ``triton-ascend`` is installed and verified, NPU runs eager.
    """
    if device != "npu":
        return
    import torch

    torch._dynamo.config.disable = True


__all__ = ["default_torch_device", "disable_dynamo_for_device"]
