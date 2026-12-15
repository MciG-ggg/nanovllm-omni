"""Framework-neutral data and protocols for one AR scheduler step.

``ARStage`` owns admission, scheduling, per-sequence bookkeeping and output
formatting. It hands one ``ARStepData`` to an ``ARExecution`` and receives one
``ARStepResult`` back. The execution never calls back into the stage: it holds
its runner, reads only the data it is given, and returns sampled tokens.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ARStepData:
    """Everything one execution needs for one scheduled batch."""

    seqs: list[Any]
    request_embeds: Mapping[Any, Any | None]
    running: Sequence[Any]
    embed_tokens: Callable[[Any], Any]


@dataclass(frozen=True)
class ARStepResult:
    """What one execution returns; the stage applies all bookkeeping."""

    seqs: list[Any]
    token_ids: list[int]
    logits: Any
    is_prefill: bool
    per_sequence_decode: bool


class ARExecution(Protocol):
    """How one scheduled batch becomes tokens on one backend."""

    scheduler_mixed_batch: bool
    """Whether the fork scheduler may put prefill and decode rows in one batch."""

    sampler: Any
    """The per-sequence sampler the stage tracks and the execution draws from."""

    def step(self, data: ARStepData) -> ARStepResult:
        """Run the framework step and return sampled tokens."""

    def prune(self, running: Sequence[Any]) -> None:
        """Drop cache rows for sequences that are no longer running."""

    def reset(self) -> None:
        """Forget per-batch cache state after the stage drops its requests."""


__all__ = ["ARExecution", "ARStepData", "ARStepResult"]
