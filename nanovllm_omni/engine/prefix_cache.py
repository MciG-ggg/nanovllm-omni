"""Prefix-cache policy for sequences whose token ids do not identify them.

A multimodal sequence's blocks depend on the prompt embedding, not only on
the token ids. Two different images can share the same token ids, so the
fork's prefix cache must neither hash nor reuse those blocks.

The fork's ``Scheduler`` constructs its ``BlockManager`` directly. This
module swaps in a real ``BlockManager`` subclass while the pool is still
empty, so the policy is a normal class with explicit methods rather than a
patch or a ``__dict__`` alias.

Long term this belongs in the fork as ``Sequence.allow_prefix_cache: bool``;
the submodule is locked for now, so the subclass stays here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nanovllm.engine.block_manager import BlockManager


class MultimodalBlockManager(BlockManager):
    """Block manager that skips prefix hashing and reuse for multimodal rows."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        is_multimodal: Callable[[Any], bool],
    ) -> None:
        super().__init__(num_blocks, block_size)
        self._is_multimodal = is_multimodal

    def can_allocate(self, seq: Any) -> int:
        if self._is_multimodal(seq):
            return 0 if len(self.free_block_ids) >= seq.num_blocks else -1
        return super().can_allocate(seq)

    def hash_blocks(self, seq: Any) -> None:
        if self._is_multimodal(seq):
            return
        super().hash_blocks(seq)


def install_multimodal_prefix_cache(scheduler: Any, is_multimodal: Callable[[Any], bool]) -> None:
    """Swap a fresh scheduler's block manager for ``MultimodalBlockManager``.

    Called right after ``Scheduler`` construction while no block is in use.
    """
    current = scheduler.block_manager
    if current.used_block_ids:
        raise RuntimeError(
            "multimodal prefix cache must be installed on a fresh scheduler "
            f"({len(current.used_block_ids)} blocks already in use)"
        )
    scheduler.block_manager = MultimodalBlockManager(
        len(current.blocks), current.block_size, is_multimodal
    )


__all__ = ["MultimodalBlockManager", "install_multimodal_prefix_cache"]
