"""The MLX runner: one AR step on an ``mlx_lm`` model.

A batch is dense: MLX has no variable-length attention, so every prompt
is left-padded to the longest one and ``BatchKVCache`` masks the pad
columns. This is the transitional form ADR 0015 rejects -- a short request
still pays for the longest one, and the batch runs until every member
finishes. A single sequence keeps the unpadded ``KVCache`` path.

``mlx`` is imported inside the functions, so the backend registry stays
importable on a machine without MLX.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .mlx_runner_base import MlxRunnerBase


@dataclass
class MlxConfig:
    """Per-stage config for the MLX backend.

    ``enforce_eager=False`` asks for ``mx.compile`` on the decode step;
    ``graph_max_seq_len`` is then the fixed KV capacity the graph is built
    over, since a reallocated cache changes shapes and re-traces.
    """

    model_path: str
    dtype: str = "float16"
    device: str = "gpu"
    enforce_eager: bool = True
    max_capture_bs: int = 1
    graph_max_seq_len: int = 2048
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = 64
    max_num_seqs: int = 512
    max_num_batched_tokens: int = 16384
    eos: int | None = None


class MlxFamilyAdapter:
    """Model-family hooks for the generic MLX runner.

    A model family that needs a non-``mlx_lm`` loader, processor or forward
    shape supplies a subclass; the backend still chooses the runner class
    and builds it through ``make_stage_runner``.
    """

    accepts_inputs_embeds = False

    def load(self, model_path: str) -> tuple[Any, Any]:
        from .mlx_weights import load_mlx_lm

        return load_mlx_lm(model_path)

    def eos_id(self, config: MlxConfig, model: Any, tokenizer: Any) -> int | None:
        if config.eos is not None:
            return config.eos
        return min(int(token) for token in tokenizer.eos_token_ids)

    def cache_class(self) -> Any:
        from mlx_lm.models.cache import BatchKVCache

        return BatchKVCache

    def layer_count(self, model: Any) -> int:
        return len(model.layers)

    def realize(self, model: Any) -> None:
        from .mlx_weights import realize_once

        realize_once(model)

    def forward(
        self,
        model: Any,
        input_ids: Any,
        inputs_embeds: Any | None,
        cache: Any,
    ) -> Any:
        return model(input_ids, cache=cache)


class MlxStageRunner(MlxRunnerBase):
    """Runs AR steps on an ``mlx_lm`` model.

    A batch is dense: MLX has no variable-length attention, so every prompt
    is left-padded to the longest one and ``BatchKVCache`` masks the pad
    columns. This is the transitional form ADR 0015 rejects -- a short
    request still pays for the longest one, and the batch runs until every
    member finishes. A single sequence keeps the unpadded ``KVCache`` path.
    """

    def __init__(
        self,
        model_class: type,
        config: MlxConfig,
        family: MlxFamilyAdapter | None = None,
    ) -> None:
        import mlx.core as mx

        self._mx = mx
        mx.set_default_device(getattr(mx, config.device))
        self._family = family or MlxFamilyAdapter()

        # ``model_class`` is the torch factory contract; MLX picks the
        # architecture from ``config.json`` in the model directory.
        # Parameters stay mapped until the first forward (ADR 0029).
        self._model, self.tokenizer = self._family.load(config.model_path)
        eos = self._family.eos_id(config, self._model, self.tokenizer)
        if eos is not None:
            config.eos = eos
        self._model.set_dtype(getattr(mx, config.dtype))
        super().__init__(self._model, config)

    def _batch_cache_cls(self) -> Any:
        return self._family.cache_class()

    def _cache_layer_count(self) -> int:
        return self._family.layer_count(self._model)

    # -- execution ---------------------------------------------------------

    def forward(
        self,
        input_ids: Any,
        positions: Any,
        is_prefill: bool,
        inputs_embeds: Any | None = None,
    ) -> Any:
        """Run the model for one step; returns the last-position logits."""
        self._family.realize(self._model)
        if inputs_embeds is not None and not self._family.accepts_inputs_embeds:
            raise NotImplementedError("the MLX backend has no inputs_embeds path")
        if is_prefill:
            num_rows = input_ids.shape[0]
            if num_rows != len(self._left_padding):
                raise ValueError(
                    f"input_ids has {num_rows} rows, but left_padding has "
                    f"length {len(self._left_padding)}"
                )
            new_cache = self._new_batch_cache()
            logits = self._family.forward(self._model, input_ids, inputs_embeds, new_cache)
            self._adopt_prefill_cache(new_cache)
            return logits[:, -1, :]
        if self._cache is None:
            # A decode step without a prefill would feed one token into an
            # empty cache and return plausible-looking garbage.
            raise RuntimeError("the MLX backend needs a prefill before its first decode step")
        # MLX's cache carries the RoPE offset, so ``positions`` is not consumed.
        logits = self._family.forward(self._model, input_ids, inputs_embeds, self._cache)
        return logits[:, -1, :]

    def forward_full_sequence(self, token_ids: list[int]) -> None:
        """Run one unpadded full sequence against a fresh cache.

        The running decode cache in ``self._cache`` is untouched. Families
        that need the intermediate hidden states can wrap a model layer.
        """
        if not token_ids:
            return
        cache = self._new_batch_cache([0])
        ids = self._mx.array([list(token_ids)], dtype=self._mx.int32)
        self._family.forward(self._model, ids, None, cache)
