"""Framework-neutral protocols for one AR scheduler step.

``ARStage`` owns admission, scheduling and request bookkeeping. The
framework-specific implementations (paged torch and dense MLX) live in
``backend/ar_execution.py`` and implement ``ARExecution``.
"""

from __future__ import annotations

from typing import Any, Protocol


class ARStepHost(Protocol):
    """What one ``ARExecution`` needs from its stage."""

    runner: Any

    @property
    def scheduler(self) -> Any: ...

    @property
    def states(self) -> dict[Any, Any]: ...

    def request_embeds(self, seq: Any) -> Any | None: ...

    def embed_tokens(self, token_ids: Any) -> Any: ...

    def custom_sampler(self, seqs: list[Any]) -> Any | None: ...

    def advance_states(
        self,
        seqs: list[Any],
        token_ids: list[int],
        is_prefill: bool,
        logits: Any,
        *,
        per_sequence_decode: bool,
    ) -> list[int]: ...

    def take_finished(self, seqs: list[Any]) -> list[tuple[str, Any, Any]]: ...

    def on_forward(self, seqs: list[Any], is_prefill: bool) -> None: ...


class ARExecution(Protocol):
    """How one scheduled batch becomes tokens on one backend."""

    scheduler_mixed_batch: bool
    """Whether the fork scheduler may put prefill and decode rows in one batch."""

    def step(self, host: ARStepHost, seqs: list[Any]) -> list[tuple[str, Any, Any]]:
        """Run one scheduler round and return the requests that finished in it."""

    def reset(self, host: ARStepHost) -> None:
        """Forget per-batch cache state after the stage drops its requests."""


__all__ = ["ARExecution", "ARStepHost"]
