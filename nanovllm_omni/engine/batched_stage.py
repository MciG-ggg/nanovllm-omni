"""Advance one admitted batch by one ``build_batch`` / ``forward`` / ``advance`` step.

``StageEngine`` runs a queued request to completion. ``BatchedStage`` keeps the
admitted requests in flight: each ``step`` admits up to ``max_num_seqs`` more,
runs one forward, and returns only the requests that finished in that step.
The subclass owns the per-request state machine. ``state_slice`` reads one
request's rows out of a packed forward; this class does not pack them.
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Any

from nanovllm_omni.engine.stage_engine import StageEngine, StageRequest


class BatchedStage(StageEngine):
    """Advance every in-flight request by one unit per ``step``."""

    def __init__(self, max_num_seqs: int) -> None:
        super().__init__()
        if max_num_seqs < 1:
            raise ValueError(f"max_num_seqs must be >= 1, got {max_num_seqs}")
        self.max_num_seqs = max_num_seqs
        self._active: deque[Any] = deque()
        self._batch_sizes: Counter[int] = Counter()

    @property
    def batch_size_histogram(self) -> Counter[int]:
        """How many steps ran at each batch size."""
        return self._batch_sizes

    def has_pending(self) -> bool:
        """Queued requests plus the batch already in flight."""
        return bool(self._pending) or bool(self._active)

    def drop_pending(self) -> list[str]:
        """Forget queued and in-flight requests; returns their ids."""
        request_ids = super().drop_pending()
        request_ids.extend(state.request_id for state in self._active)
        self._active.clear()
        return request_ids

    def step(self) -> list[tuple[str, Any]]:
        """Admit up to the cap, run one forward, return what finished."""
        room = self.max_num_seqs - len(self._active)
        while room > 0 and self._pending:
            # Pop only after ``begin`` returns, matching ``StageEngine.step``:
            # a failure leaves the request queued for ``drop_pending``.
            state = self.begin(self._pending[0])
            self._pending.popleft()
            self._active.append(state)
            room -= 1
        if not self._active:
            return []
        states = list(self._active)
        self._batch_sizes[len(states)] += 1
        finished = set(self.advance(states, self.forward(self.build_batch(states))))
        done = []
        staying: deque[Any] = deque()
        for state in states:
            if state.request_id in finished:
                done.append((state.request_id, self.finish(state)))
            else:
                staying.append(state)
        self._active = staying
        return done

    def begin(self, request: StageRequest) -> Any:
        """Per-request state for one admission. The object carries ``request_id``."""
        raise NotImplementedError

    def build_batch(self, states: list[Any]) -> Any:
        """Pack the in-flight states into one model input."""
        raise NotImplementedError

    def forward(self, batch: Any) -> Any:
        """Run one model step on the packed batch."""
        raise NotImplementedError

    def advance(self, states: list[Any], result: Any) -> list[str]:
        """Write this step into each state; return the ids that finished."""
        raise NotImplementedError

    def finish(self, state: Any) -> Any:
        """Stage output for one request that just finished."""
        raise NotImplementedError

    def state_slice(self, request_id: str) -> Any:
        """Rows of the packed forward that belong to ``request_id``.

        The length is that request's scheduled width. A thinker bridge is packed
        by token, so prefill owns ``num_scheduled_tokens`` rows and decode owns
        one, starting at the sum of the widths before it
        (``ThinkerDecodeSession._collect_bridge_torch``). A stage that keeps its
        own rows returns those instead; the talker length is then
        ``bridge.shape[-2]``, one row per thinker position.
        """
        raise NotImplementedError


__all__ = ["BatchedStage"]
