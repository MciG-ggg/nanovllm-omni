"""Framework-neutral Sampler contract for AR stages.

The stage owns one ``Sampler`` and tracks a ``SamplingSpec`` per admitted
sequence. The backend implementation holds the framework RNG state and does
the actual draw; the stage never touches a torch generator or MLX key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

GREEDY_TEMPERATURE = 1e-10


@dataclass(frozen=True)
class SamplingSpec:
    """Sampling parameters for one sequence."""

    temperature: float
    top_p: float = 1.0
    top_k: int = -1
    repetition_penalty: float = 1.0
    seed: int | None = None


@runtime_checkable
class Sampler(Protocol):
    """Per-sequence sampling contract implemented by each backend."""

    def track(self, sequence: Any, spec: SamplingSpec) -> None:
        """Remember one sequence's sampling parameters."""

    def release(self, sequence: Any) -> None:
        """Drop one sequence's parameters and RNG state."""

    def sample(self, logits: Any, sequences: list[Any]) -> Any:
        """Draw one token per row in ``sequences`` order."""

    def __len__(self) -> int:
        """How many sequences are currently tracked."""


def fork_temperature(temperature: float) -> float:
    """Fork ``SamplingParams`` rejects temperature <= 0; the Sampler reads the original."""
    # Fork validation rejects zero; 1e-5 is the smallest accepted non-greedy value.
    return max(float(temperature), 1e-5)


__all__ = ["GREEDY_TEMPERATURE", "Sampler", "SamplingSpec", "fork_temperature"]
