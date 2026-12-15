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

from typing import Any

from ...backend.mlx_runner import MlxFamilyAdapter


class SmolVlmMlxFamily(MlxFamilyAdapter):
    """SmolVLM's MLX loader, cache and vision-prefill hooks."""

    # ``MlxVlmSupport.seed`` seeds the process-global MLX stream.
    owns_sample_key = False
    accepts_inputs_embeds = True

    def load(self, model_path: str) -> tuple[Any, Any]:
        from ...backend.mlx_weights import load_mlx_vlm

        # Parameters stay mapped until the first forward (ADR 0029).
        return load_mlx_vlm(model_path)

    def eos_id(self, config: Any, model: Any, tokenizer: Any) -> int | None:
        # The fork Scheduler stops on ``config.eos``; only the tokenizer
        # knows it, and the runner is what loads the tokenizer.
        return tokenizer.tokenizer.eos_token_id

    def cache_class(self) -> Any:
        from mlx_vlm.models.cache import BatchKVCache

        return BatchKVCache

    def layer_count(self, model: Any) -> int:
        return len(model.language_model.layers)

    def realize(self, model: Any) -> None:
        from ...backend.mlx_weights import realize_once

        # ``Model.parameters()`` includes the vision tower, which this step
        # does not read (ADR 0029).
        realize_once(model.language_model)

    def forward(
        self,
        model: Any,
        input_ids: Any,
        inputs_embeds: Any | None,
        cache: Any,
    ) -> Any:
        if inputs_embeds is None:
            return model.language_model(input_ids, cache=cache).logits
        if inputs_embeds.ndim == 2:
            if int(input_ids.shape[0]) != 1:
                raise ValueError(
                    "a rank-2 inputs_embeds is one sequence; pass [B, T, H] for a batch"
                )
            import mlx.core as mx

            inputs_embeds = mx.expand_dims(inputs_embeds, 0)
        return model.language_model(input_ids, inputs_embeds=inputs_embeds, cache=cache).logits

    def make_support(self, runner: Any) -> MlxVlmSupport:
        return MlxVlmSupport(runner)


class MlxVlmSupport:
    """The MLX side of a SmolVLM stage: the processor and the image merge.

    mlx-vlm's processor is not transformers': it expands the image
    placeholder into the patch tokens and returns ``mx.array`` values.
    """

    def __init__(self, runner: Any) -> None:
        self._model = runner.model
        self.processor = runner.tokenizer
        self.image_token_id = self._model.config.image_token_index
        self.eos_token_id = runner.config.eos

    def seed(self, value: int) -> None:
        """Seed the MLX global stream, which ``sample`` draws from."""
        import mlx.core as mx

        mx.random.seed(int(value))

    def embed_tokens(self, token_ids: Any) -> Any:
        """Text embeddings ``[1, T, hidden]`` for prompt packing."""
        return self._model.language_model.embed_tokens(token_ids)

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


__all__ = [
    "SmolVlmMlxFamily",
    "MlxVlmSupport",
]
