"""Prefill-admission batching policy for the fork AR scheduler.

Mirrors vllm-omni's ``ar_prefill_admission_*`` knobs: while at least
``min_running`` requests decode, a waiting request stays unadmitted until
``min_batch`` requests wait or the oldest has waited ``max_wait_ms``. The
policy is off unless ``min_batch > 1`` and requires a positive max wait in
that case.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

MIN_BATCH_KEY = "ar_prefill_admission_min_batch"
MAX_WAIT_MS_KEY = "ar_prefill_admission_max_wait_ms"
MIN_RUNNING_KEY = "ar_prefill_admission_min_running"


def _nonnegative_int(extra: Mapping[str, Any], key: str) -> int:
    value = extra.get(key, 0)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        else:
            raise ValueError(f"{key} must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{key} must be >= 0, got {value}")
    return value


def _nonnegative_float(extra: Mapping[str, Any], key: str) -> float:
    value = extra.get(key, 0.0)
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number, got {value!r}")
    parsed = float(value)
    if parsed < 0:
        raise ValueError(f"{key} must be >= 0, got {value}")
    return parsed


@dataclass(frozen=True)
class PrefillAdmissionPolicy:
    """One stage's prefill admission policy, matching vllm-omni."""

    min_batch: int = 0
    max_wait_s: float = 0.0
    min_running: int = 0

    @classmethod
    def from_extra(cls, extra: Mapping[str, Any] | None = None) -> PrefillAdmissionPolicy:
        """Parse the three vllm-omni admission keys from stage ``extra``."""
        values = extra or {}
        min_batch = _nonnegative_int(values, MIN_BATCH_KEY)
        max_wait_ms = _nonnegative_float(values, MAX_WAIT_MS_KEY)
        min_running = _nonnegative_int(values, MIN_RUNNING_KEY)
        if min_batch > 1 and max_wait_ms <= 0:
            raise ValueError(
                "ar_prefill_admission_min_batch > 1 needs " "ar_prefill_admission_max_wait_ms > 0"
            )
        return cls(
            min_batch=min_batch,
            max_wait_s=max_wait_ms / 1000.0,
            min_running=min_running,
        )

    def should_defer(
        self,
        waiting: deque[Any],
        running: deque[Any],
        now: float,
    ) -> bool:
        """Whether this step should hold waiting prefills behind running decodes."""
        if self.min_batch <= 1 or not waiting or not running:
            return False
        if len(running) < self.min_running or len(waiting) >= self.min_batch:
            return False
        oldest = min(float(getattr(seq, "arrival_time", now)) for seq in waiting)
        return now - oldest < self.max_wait_s


class AdmissionScheduler:
    """Fork scheduler with the vllm-omni prefill admission wait.

    The fork scheduler is imported lazily inside ``__init__`` so importing
    ``nanovllm_omni.engine`` does not pull in the fork's transformers stack.
    """

    def __init__(
        self,
        config: Any,
        *,
        mixed_batch: bool = True,
        policy: PrefillAdmissionPolicy | None = None,
    ) -> None:
        from nanovllm.engine.scheduler import Scheduler

        self._inner = Scheduler(config, mixed_batch=mixed_batch)
        self._admission_policy = policy or PrefillAdmissionPolicy()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"_inner", "_admission_policy"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)

    def add(self, seq: Any) -> None:
        if getattr(seq, "arrival_time", None) is None:
            seq.arrival_time = time.monotonic()
        self._inner.add(seq)

    def schedule(self) -> list[Any]:
        if not self._admission_policy.should_defer(
            self._inner.waiting, self._inner.running, time.monotonic()
        ):
            return self._inner.schedule()
        deferred = self._inner.waiting
        self._inner.waiting = deque()
        try:
            scheduled = self._inner.schedule()
        finally:
            # Keep preempted sequences in front, then restore deferred waiters.
            self._inner.waiting.extend(deferred)
        return scheduled


__all__ = [
    "AdmissionScheduler",
    "MAX_WAIT_MS_KEY",
    "MIN_BATCH_KEY",
    "MIN_RUNNING_KEY",
    "PrefillAdmissionPolicy",
]
