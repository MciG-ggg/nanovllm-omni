"""MLX-only steps of the thinker decode session."""

from __future__ import annotations

from typing import Any


class MlxDecode:
    """Dense-cache bookkeeping and the MLX sampler for one session."""

    def __init__(self, runner: Any) -> None:
        import mlx.core as mx

        from nanovllm_omni.backend.mlx_runner import _make_sampler, _seed_key

        self._runner = runner
        self._mx = mx
        self._make_sampler = _make_sampler
        self._seed_key = _seed_key
        self._sampling: dict[Any, Any] = {}
        self._keys: dict[Any, Any] = {}
        self._cache_sequences: list[Any] = []

    def eos_id(self, runner: Any) -> int | None:
        """The smallest tokenizer eos, for a config that left it unset."""
        eos_id = getattr(runner.config, "eos", None)
        if eos_id is not None:
            return eos_id
        return min(int(token) for token in runner.tokenizer.eos_token_ids)

    def track(self, sequence: Any, sampling: Any) -> None:
        """Remember one sequence's top-p, penalty, and RNG key."""
        self._sampling[sequence] = sampling
        self._keys[sequence] = self._seed_key(self._mx, sampling)

    def prepare_step(self, scheduler: Any) -> None:
        """Drop cache rows for sequences that left the running batch."""
        self._filter(scheduler)

    def sample(self, sequences: list[Any], logits: Any, temperatures: Any) -> list[int]:
        """Draw one token per sequence and keep the advanced keys."""
        current_keys = [self._keys[sequence] for sequence in sequences]
        sampler = self._make_sampler(
            self._mx,
            sequences,
            [self._sampling[sequence] for sequence in sequences],
            current_keys,
        )
        sampled_ids = self._runner.sample(logits, temperatures, sampler=sampler).tolist()
        for sequence, key in zip(sequences, current_keys, strict=True):
            self._keys[sequence] = key
        return sampled_ids

    def collect_bridge(
        self, sequences: list[Any], is_prefill: bool, states: dict[Any, Any]
    ) -> None:
        """Append this step's bridge rows, one sequence at a time."""
        import torch

        from .decode_mlx import _mx_to_torch

        bridge = self._runner.bridge_hidden()
        for index, sequence in enumerate(sequences):
            if bridge is None:
                continue
            rows = bridge[index]
            rows = rows[-len(sequence.token_ids) :] if is_prefill else rows[-1:]
            captured = _mx_to_torch(rows)
            state = states[sequence]
            if is_prefill or state.bridge_hidden is None:
                state.bridge_hidden = captured
            else:
                state.bridge_hidden = torch.cat((state.bridge_hidden, captured), dim=0)

    def after_prefill(self, sequences: list[Any]) -> None:
        """A prefilled sequence now owns a row of the dense cache."""
        self._cache_sequences.extend(sequences)

    def finish_step(self, scheduler: Any) -> None:
        """Drop rows that ``postprocess`` just finished or preempted."""
        self._filter(scheduler)

    def text_state(self, logits: Any, position: int) -> Any:
        """One decode logit row as a torch tensor."""
        from .decode_mlx import _mx_to_torch

        return _mx_to_torch(logits[position])

    def bridge(self, token_ids: list[int], fallback: Any) -> Any:
        """Full-sequence bridge rows; the decode rows are not bit-equal."""
        from .decode_mlx import _mx_to_torch

        captured = self._runner.recapture_bridge(token_ids)
        if captured is None:
            return fallback
        return _mx_to_torch(captured)

    def _filter(self, scheduler: Any) -> None:
        keep_indices = [
            index
            for index, sequence in enumerate(self._cache_sequences)
            if sequence in scheduler.running
        ]
        if len(keep_indices) == len(self._cache_sequences):
            return
        self._runner.filter_cache_rows(keep_indices)
        self._cache_sequences = [self._cache_sequences[index] for index in keep_indices]
