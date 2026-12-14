"""SmolVLM's MLX track: the vision tower and text decoder on MLX.

mlx-vlm ships SmolVLM as a subclass of its Idefics3 model -- the 500M
checkpoint declares ``model_type: idefics3`` -- so this track drives
mlx-vlm's model, processor and KV cache instead of porting the SigLIP
tower by hand. The vision tower and the connector run in MLX:
``Model.get_input_embeddings`` returns the merged text+image embedding,
which the stage hands to ``forward`` as ``inputs_embeds`` -- the same
contract the CUDA path uses.

The stage keeps one decode loop for both tracks; only the processor and
the image merge differ, and both live behind ``MlxVlmSupport``.

Nothing here imports mlx at module level, so the backend registry stays
importable on a machine without MLX.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...backend.base import BackendCapabilities
from ...backend.mlx_runner_base import MlxRunnerBase


@dataclass
class MlxVlmConfig:
    """Per-stage config for the MLX VLM backend.

    The scheduler knobs (``max_num_seqs`` ... ``num_kvcache_blocks``) are
    what the fork ``Scheduler`` reads; MLX keeps one dense KV cache, so
    the block table is bookkeeping only. ``eos`` is filled in by the
    runner, which is the first thing to see the tokenizer.
    """

    model_path: str
    dtype: str = "float16"
    device: str = "gpu"
    enforce_eager: bool = True
    max_capture_bs: int = 1
    graph_max_seq_len: int = 2048
    max_num_seqs: int = 1
    max_num_batched_tokens: int = 16384
    eos: int | None = None
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = 64


class MlxVlmStageRunner(MlxRunnerBase):
    """Dense left-padded SmolVLM steps. Mask path: ``docs/dev/mlx-track.md`` Gotchas."""

    def __init__(self, model_class: type, config: MlxVlmConfig) -> None:
        import mlx.core as mx

        self._mx = mx
        self.config = config
        mx.set_default_device(getattr(mx, config.device))
        from ...serving.weights import load_mlx_vlm

        # ``model_class`` is the torch factory contract; MLX picks the
        # architecture from ``config.json`` in the model directory.
        # Parameters stay mapped until the first forward (ADR 0029).
        self._model, self.processor = load_mlx_vlm(config.model_path)
        self._model.set_dtype(getattr(mx, config.dtype))
        # The fork Scheduler stops on ``config.eos``; only the tokenizer
        # knows it, and the runner is what loads the tokenizer.
        self.config.eos = self.processor.tokenizer.eos_token_id
        self._cache: Any = None
        self._left_padding = [0]
        # ``MlxVlmSupport.seed`` seeds the process-global MLX stream.
        self._owns_sample_key = False

    def forward(
        self,
        input_ids: Any,
        positions: Any,
        is_prefill: bool,
        inputs_embeds: Any | None = None,
    ) -> Any:
        """Run one dense step; returns the last-position logits ``[B, vocab]``."""
        from ...serving.weights import realize_once

        # ``Model.parameters()`` includes the vision tower, which this step does not read (ADR 0029).
        realize_once(self._model.language_model)
        if is_prefill:
            num_rows = int(input_ids.shape[0])
            if num_rows != len(self._left_padding):
                raise ValueError(
                    f"input_ids has {num_rows} rows, but left_padding has "
                    f"length {len(self._left_padding)}"
                )
            from mlx_vlm.models.cache import BatchKVCache

            new_cache = [
                BatchKVCache(self._left_padding)
                for _ in range(len(self._model.language_model.layers))
            ]
            outputs = self._language_forward(input_ids, inputs_embeds, new_cache)
            if self._cache is None:
                self._cache = new_cache
            else:
                for cached_layer, new_layer in zip(self._cache, new_cache, strict=True):
                    cached_layer.extend(new_layer)
            return outputs.logits[:, -1, :]
        if self._cache is None:
            raise RuntimeError("the MLX VLM backend needs a prefill before its first decode step")
        outputs = self._language_forward(input_ids, inputs_embeds, self._cache)
        return outputs.logits[:, -1, :]

    def filter_cache_rows(self, batch_indices: list[int]) -> None:
        """Keep the cache rows for the still-running sequences."""
        if self._cache is None:
            return
        if not batch_indices:
            self._cache = None
            return
        for cache in self._cache:
            cache.filter(batch_indices)

    def _language_forward(self, input_ids: Any, inputs_embeds: Any | None, cache: Any) -> Any:
        """The text decoder. Rank-2 embeds are one unpadded sequence."""
        if inputs_embeds is None:
            return self._model.language_model(input_ids, cache=cache)
        if inputs_embeds.ndim == 2:
            if int(input_ids.shape[0]) != 1:
                raise ValueError(
                    "a rank-2 inputs_embeds is one sequence; pass [B, T, H] for a batch"
                )
            inputs_embeds = self._mx.expand_dims(inputs_embeds, 0)
        return self._model.language_model(input_ids, inputs_embeds=inputs_embeds, cache=cache)


class MlxVlmSupport:
    """The MLX side of a SmolVLM stage: the processor and the image merge.

    mlx-vlm's processor is not transformers': it expands the image
    placeholder into the patch tokens and returns ``mx.array`` values.
    """

    def __init__(self, runner: MlxVlmStageRunner) -> None:
        self._model = runner.model
        self.processor = runner.processor
        self.image_token_id = self._model.config.image_token_index
        self.eos_token_id = runner.config.eos

    def seed(self, value: int) -> None:
        """Seed the MLX global stream, which ``sample`` draws from."""
        import mlx.core as mx

        mx.random.seed(int(value))

    def encode(self, prompt_text: str, images: list[Any]) -> tuple[Any, Any]:
        """The processor's ``input_ids`` and ``pixel_values`` for one request."""
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image"} for _ in images],
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        # mlx-vlm loads the chat template into the tokenizer, not into the
        # processor, so the tokenizer is the one that can render it.
        chat = self.processor.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = self.processor(text=chat, images=images or None, return_tensors="mlx")
        return inputs["input_ids"], inputs.get("pixel_values")

    def merged_embeddings(self, input_ids: Any, pixel_values: Any) -> Any:
        """[T, hidden] merged embedding: vision features at the image-token slots.

        The image tiles this processor produces are all full, so the model
        builds the all-ones patch mask the processor would have passed.
        """
        if pixel_values is None:
            return None
        features = self._model.get_input_embeddings(input_ids, pixel_values).inputs_embeds
        return features.reshape(-1, features.shape[-1])


@dataclass(frozen=True)
class MlxVlmBackend:
    """MLX-VLM on Apple Silicon."""

    device: str = "gpu"
    dtype: str = "float16"
    name: str = "mlx-vlm"

    def __post_init__(self) -> None:
        if self.device not in ("gpu", "cpu"):
            # MLX has no CUDA device, so a request for one lands on the GPU.
            object.__setattr__(self, "device", "gpu")

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            varlen=False,
            graph=True,
            # ADR 0025 left this at 1. A dense batch is the whole point of
            # the runner now; the stage still defaults to one sequence.
            max_batch=None,
            dense_kv=True,
        )

    def make_stage_support(self, stage: Any, *, model_id: str, allow_hf: bool) -> Any:
        """The mlx-vlm processor and image merge for one stage."""
        return MlxVlmSupport(stage.stage_runner)

    def make_config(self, model_path: str, **kwargs: Any) -> MlxVlmConfig:
        # These shared stage kwargs belong to CUDA; MLX uses one device,
        # loads a converted model, and does not capture CUDA graphs.
        kwargs.pop("gpu_memory_utilization", None)
        kwargs.pop("tensor_parallel_size", None)
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("max_capture_bs", None)
        config = MlxVlmConfig(
            model_path=model_path,
            dtype=kwargs.pop("dtype", None) or self.dtype,
            device=kwargs.pop("device", None) or self.device,
            kvcache_block_size=kwargs.pop("kvcache_block_size", None) or 256,
            num_kvcache_blocks=kwargs.pop("num_kvcache_blocks", None) or 64,
            max_num_seqs=kwargs.pop("max_num_seqs", None) or 1,
            max_num_batched_tokens=kwargs.pop("max_num_batched_tokens", None) or 16384,
            eos=kwargs.pop("eos", None),
        )
        if kwargs:
            raise ValueError(f"unsupported MLX VLM config kwargs: {', '.join(sorted(kwargs))}")
        return config

    def make_stage_runner(self, model_class: type, config: Any) -> MlxVlmStageRunner:
        return MlxVlmStageRunner(model_class=model_class, config=config)


__all__ = [
    "MlxVlmBackend",
    "MlxVlmConfig",
    "MlxVlmStageRunner",
    "MlxVlmSupport",
]
