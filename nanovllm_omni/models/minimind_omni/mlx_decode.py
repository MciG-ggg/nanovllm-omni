"""MLX-only steps of the thinker decode session."""

from __future__ import annotations

from typing import Any

from nanovllm_omni.backend.mlx_runner import MlxFamilyAdapter


def _mx_to_torch(array: Any) -> Any:
    """An MLX array as a float32 torch tensor."""
    import mlx.core as mx
    import numpy as np
    import torch

    if isinstance(array, np.ndarray):
        return torch.from_numpy(array.astype(np.float32, copy=False))
    return torch.from_numpy(np.asarray(array.astype(mx.float32)))


class _BridgeRecorder:
    """A plain holder for the bridge rows; not an array framework module."""

    def __init__(self) -> None:
        self.rows: Any = None


def _bridge_layer_index(model: Any) -> int:
    """Which transformer layer the talker's bridge comes from.

    The vendor default is ``num_hidden_layers // 2 - 1`` (3 for this
    checkpoint); the fork reads ``bridge_layer`` from its config with the
    same fallback. A converted model that carries the key wins.
    """
    args = getattr(model, "args", None)
    config = getattr(model, "config", None)
    for holder in (args, config):
        if holder is None:
            continue
        value = getattr(holder, "bridge_layer", None)
        if value is None and isinstance(holder, dict):
            value = holder.get("bridge_layer")
        if value is not None:
            return int(value)
    layers = getattr(getattr(model, "model", None), "layers", None)
    count = len(layers) if layers is not None else 0
    return count // 2 - 1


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
        self._bridge_layer = _bridge_layer_index(runner.model)
        self._recorder = _BridgeRecorder()
        self._install_bridge_recorder()

    def _install_bridge_recorder(self) -> None:
        """Wrap the bridge layer so its output is recorded."""
        body = getattr(self._runner.model, "model", None)
        layers = getattr(body, "layers", None)
        if not layers or not 0 <= self._bridge_layer < len(layers):
            return
        from mlx import nn

        recorder = self._recorder
        inner = layers[self._bridge_layer]

        class _Recording(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.inner = inner

            def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
                out = inner(x, *args, **kwargs)
                recorder.rows = out
                return out

        layers[self._bridge_layer] = _Recording()

    def bridge_hidden(self) -> Any:
        """The thinker's bridge rows, ``[B, T, hidden]``; ``None`` before the first forward."""
        return self._recorder.rows

    def recapture_bridge(self, token_ids: list[int]) -> Any:
        """One full-sequence re-run, returning bridge rows ``[T, hidden]``."""
        if not token_ids:
            return None
        self._runner.forward_full_sequence(token_ids)
        rows = self.bridge_hidden()
        if rows is None:
            return None
        return rows[0]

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
        sampler = self.make_sampler(sequences)
        return self._runner.sample(logits, temperatures, sampler=sampler).tolist()

    def make_sampler(self, sequences: list[Any]) -> Any:
        """A closure that draws one token per sequence and advances its key."""
        current_keys = [self._keys[sequence] for sequence in sequences]
        raw = self._make_sampler(
            self._mx,
            sequences,
            [self._sampling[sequence] for sequence in sequences],
            current_keys,
        )

        def sampler(logits: Any, temperatures: Any) -> Any:
            sampled = raw(logits, temperatures)
            for sequence, key in zip(sequences, current_keys, strict=True):
                self._keys[sequence] = key
            return sampled

        return sampler

    def collect_bridge(
        self, sequences: list[Any], is_prefill: bool, states: dict[Any, Any]
    ) -> None:
        """Append this step's bridge rows, one sequence at a time."""
        import torch

        bridge = self.bridge_hidden()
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
        return _mx_to_torch(logits[position])

    def bridge(self, token_ids: list[int], fallback: Any) -> Any:
        """Full-sequence bridge rows; the decode rows are not bit-equal."""
        captured = self.recapture_bridge(token_ids)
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


class MiniMindMlxFamily(MlxFamilyAdapter):
    """MiniMind's MLX loader plus its bridge-aware decode helper."""

    def make_decode(self, runner: Any) -> Any:
        return MlxDecode(runner)
