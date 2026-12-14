"""Per-sequence state shared by ``ARStage`` and its samplers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class _ARSeqState:
    """Mutable per-sequence state tracked across incremental steps."""

    request: Any
    generated: list[int] = field(default_factory=list)
    generator: Any = None
    mlx_key: Any = None
    bridge_hidden: Any = None
    text_state: Any = None
    text_finished: bool = False
    emitted_filler: bool = False
    content_len: int | None = None


__all__ = ["_ARSeqState"]
