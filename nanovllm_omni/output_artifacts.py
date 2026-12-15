"""Typed terminal artifacts (TK-015 contract) kept out of ``outputs.py``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ActionArtifact:
    """Action output for VLA / control models. Conforms to TK-015 contract.

    ``array`` is expected to be a 2-D ``np.ndarray`` with shape
    ``[chunk_size, action_dim]``. The class does not require numpy at import
    time; the wrapper that produces an ``ActionArtifact`` owns the numpy
    import. Field validation happens in ``__post_init__`` and uses
    ``getattr`` so a torch tensor with ``.shape`` also passes.
    """

    array: Any
    action_dim: int
    chunk_size: int
    dtype: str

    @classmethod
    def from_array(cls, array: Any) -> ActionArtifact:
        """Build from a 2-D array; auto-populate ``action_dim``/``chunk_size``/``dtype``."""
        shape = getattr(array, "shape", None)
        if shape is None or len(shape) != 2:
            raise ValueError(
                f"ActionArtifact.array must be 2-D [chunk_size, action_dim], got shape={shape}"
            )
        return cls(
            array=array,
            action_dim=int(shape[1]),
            chunk_size=int(shape[0]),
            dtype=str(getattr(array, "dtype", "")),
        )

    def __post_init__(self) -> None:
        shape = getattr(self.array, "shape", None)
        if shape is None or len(shape) != 2:
            raise ValueError(
                f"ActionArtifact.array must be 2-D [chunk_size, action_dim], got shape={shape}"
            )
        if self.action_dim != int(shape[1]):
            raise ValueError(
                f"action_dim={self.action_dim} does not match array.shape[1]={shape[1]}"
            )
        if self.chunk_size != int(shape[0]):
            raise ValueError(
                f"chunk_size={self.chunk_size} does not match array.shape[0]={shape[0]}"
            )


__all__ = ["ActionArtifact"]
