"""SmolVLM stage class: vision prefill + fork StageRunner AR decode.

Per ``docs/dev/nanovllm-omni-smolvlm-ar-migration.md`` ADR-016 (revised,
2026-09) + ADR-017 + ADR-019:

- Vision tower (HF SiglipVisionModel) + connector (GeLU + Linear) run
  once on prefill to build merged text embeddings; image-token
  positions get vision features, the rest get text embeddings.
- Text decoder + sampler ride the fork ``StageRunner`` (paged KV +
  CUDA graph on the decode loop); mirrors minimind's
  ``decode_minimind`` scheduler pattern.
- Stage is a class instance returned by the factory
  ``_vlm_stage(deploy, args)``; the factory's tuple registration keeps
  ``pipeline.py`` declarative.

Call contract: ``payload`` is text prompt (str / ``{"prompt": ...}``);
images are passed via ``SamplingParams.extra["images"]`` as a list of
``PIL.Image.Image``.

Two tracks share this stage. The torch track keeps its own processor and
its own image merge (``TorchVlmSupport`` below); the MLX track gets both
from mlx-vlm (``vlm_mlx.py::MlxVlmSupport``), because mlx-vlm's
processor expands the image placeholder differently from transformers'.
The stage itself only talks to that support object, so the decode loop
below is the same on both tracks.
"""

from __future__ import annotations

import functools
from typing import Any

from nanovllm_omni.engine.stage_engine import StageEngine
from nanovllm_omni.utils.profiling import profile_range

from .smolvlm import SmolVLMForConditionalGeneration

_MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
_DTYPE_ALLOWED = ("bfloat16", "float16", "float32")
# The fork rejects temperature <= 1e-10. Below this threshold the request is
# greedy and must not touch the RNG: bf16 can round two logits to an exact
# tie, and the fork's Gumbel path then picks between them at random.
_GREEDY_TEMPERATURE = 1e-10


def _next_token_ids(
    logits: Any,
    temperatures: Any,
    temperature: float,
    sample_fn: Any,
) -> Any:
    """Deterministic argmax for greedy; the sampler for temperature > 0."""
    if temperature <= _GREEDY_TEMPERATURE:
        import torch

        if isinstance(logits, torch.Tensor):
            return logits.argmax(dim=-1)
        # MLX arrays spell the reduction axis ``axis``.
        return logits.argmax(axis=-1)
    return sample_fn(logits, temperatures)


def _vlm_stage(deploy: Any, args: Any, model_class: Any = None) -> Any:
    """Stage 0 factory: build + return ``SmolVLMStage`` instance."""
    return SmolVLMStage(deploy, args, model_class=model_class)


class TorchVlmSupport:
    """The torch side of a SmolVLM stage: the processor and the image merge."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        image_token_id: int | None,
        eos_token_id: int,
        device: str,
        dtype: Any,
    ) -> None:
        self.model = model
        self.processor = processor
        self.image_token_id = image_token_id
        self.eos_token_id = eos_token_id
        self.device = device
        self.dtype = dtype

    def seed(self, value: int) -> None:
        """Seed torch's global RNG, which the fork sampler draws from."""
        import torch

        torch.manual_seed(int(value))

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
        chat = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=chat, images=images or None, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.device)
        pixel_values = inputs.get("pixel_values")
        if pixel_values is not None:
            pixel_values = pixel_values.to(self.device, dtype=self.dtype)
        return input_ids, pixel_values

    def merged_embeddings(self, input_ids: Any, pixel_values: Any) -> Any:
        """Return [T, hidden] merged embeddings, or None for text-only.

        ``pixel_values`` arrives as ``[num_images, num_tiles, 3, H, W]``:
        the processor keeps the per-image tile axis that the SigLIP tower
        wants folded into its batch axis, so one 512x512 image is 17
        tile forwards of 1024 patches each. ``pixel_attention_mask`` is
        all ones for the 512x512 tiles this processor produces and the
        tower takes no mask, so the vision pass reads pixels only.
        """
        import torch

        if pixel_values is None:
            return None
        if self.image_token_id is None:
            raise RuntimeError(
                "smolvlm: image_token_id not resolved; "
                "SmolVLMConfig.image_token_id or tokenizer <image> token missing"
            )

        with torch.inference_mode():
            tiles = pixel_values.flatten(0, 1)  # [num_images*num_tiles, 3, H, W]
            vision_out = self.model.model.vision_model(pixel_values=tiles)
            image_features = vision_out.last_hidden_state  # [tiles, P, v_dim]
            # The connector owns the pixel shuffle and the bias-free
            # projection (see smolvlm.py).
            image_embeds = self.model.model.connector(image_features)  # [tiles, P', t_dim]
            image_embeds = image_embeds.flatten(0, 1)  # [tiles * P', t_dim]
            text_embeds = self.model.model.text_model.embed_tokens(input_ids)  # [1, T, t_dim]
            image_mask = input_ids == self.image_token_id  # [1, T]
            n_image_tokens = int(image_mask.sum().item())
            if n_image_tokens != image_embeds.shape[0]:
                raise RuntimeError(
                    f"smolvlm: image-token positions {n_image_tokens} "
                    f"!= vision patches {image_embeds.shape[0]}; check processor expansion"
                )
            merged = text_embeds.clone()
            merged[image_mask] = image_embeds
        return merged.flatten(0, 1)  # [T, t_dim]


class SmolVLMStage(StageEngine):
    """Vision prefill + fork AR decode loop for SmolVLM-500M-Instruct."""

    def __init__(self, deploy: Any, args: Any, model_class: Any = None) -> None:
        super().__init__()
        # transformers stays a function-level import: the stage must be
        # importable without it, and tests/test_smolvlm.py pins that.
        import transformers

        from nanovllm_omni.backend import get_backend
        from nanovllm_omni.engine.stage_runner import (
            _ensure_dist,
            stage_kwargs_from_args,
        )

        extra = dict(getattr(args, "extra", None) or {})
        allow_hf = bool(extra.get("allow_hf_download", False))
        self.device = getattr(args, "device", None) or "cuda"
        dtype_str = getattr(args, "dtype", None) or "bfloat16"
        if dtype_str not in _DTYPE_ALLOWED:
            raise ValueError(
                f"smolvlm: dtype {dtype_str!r} not in supported {list(_DTYPE_ALLOWED)}"
            )
        self.dtype = dtype_str
        model_id = getattr(args, "model", None) or _MODEL_ID
        # ``None`` keeps the registry default: torch on CUDA/Mac, ascend
        # when torch.npu is live. An explicit ``args.backend`` still wins.
        backend_name = getattr(args, "backend", None) or extra.get("backend")
        backend_kwargs: dict[str, Any] = {"dtype": dtype_str}
        if not get_backend(backend_name).capabilities.dense_kv:
            # ``args.device`` is a torch knob and reads "cpu" on a host
            # without CUDA, while MLX runs on the unified-memory GPU.
            backend_kwargs["device"] = self.device

        # 1) Build the fork StageRunner. Its ModelRunner constructs and
        # loads the whole ``SmolVLMForConditionalGeneration`` (vision +
        # connector + text), because that is the model_class; the stage
        # reuses that copy for vision prefill instead of holding a
        # second one. A duplicate costs ~1 GiB, and the fork sizes the
        # paged KV cache from the memory PyTorch has left, so the copy
        # used to shrink the cache to a single 256-token block -- too
        # little for one image request (1088 image tokens).
        #
        # The decode loop runs under a CUDA graph: eager spends most of
        # the wall time in kernel launches, not in the GPU. The fork
        # falls back to eager when the capture fails on the device, so
        # the graph is on by default and ``extra["use_cuda_graph"] =
        # False`` turns it off.
        # Fork Config.__post_init__ asserts os.path.isdir(self.model); resolve
        # Hub ids (HuggingFaceTB/SmolVLM-500M-Instruct) to local snapshots.
        from huggingface_hub import snapshot_download

        try:
            model_dir = snapshot_download(model_id, local_files_only=not allow_hf)
        except Exception:  # pragma: no cover - rely on load_model to fail loud
            model_dir = model_id
        backend = get_backend(backend_name, **backend_kwargs)
        if not backend.capabilities.dense_kv:
            # Fork layers (VocabParallelEmbedding, QKVParallelLinear, etc.)
            # read ``dist.get_rank()`` at construction time. The fork's
            # ModelRunner calls _ensure_dist() internally; SmolVLMModel is
            # built BEFORE ModelRunner so we must do the same init up front
            # (no-op after ModelRunner init: the monkey-patched init skips
            # duplicate calls). The MLX track has no fork ModelRunner, and
            # NCCL does not exist on a Mac.
            _ensure_dist()
        config = backend.make_config(
            model_path=model_dir,
            **stage_kwargs_from_args(args),
        )
        config.enforce_eager = not extra.get("use_cuda_graph", True)
        # A stage call schedules exactly one Sequence, so only the bs=1
        # decode graph is ever replayed and the bs=2/4/8 graphs cost
        # memory the KV cache needs more.
        config.max_capture_bs = 1
        # An image request is 1088 vision tokens before the prompt, so
        # the fork default (512) sends every image decode step to the
        # eager path. 2048 covers one image plus 512 generated tokens.
        config.graph_max_seq_len = 2048
        model_cls = model_class or SmolVLMForConditionalGeneration
        if backend.name == "ascend":
            # Plain transformers vision tower: eager attention avoids an
            # SDPA/flash backend dependency on torch.npu.
            model_cls = functools.partial(model_cls, vision_attn_implementation="eager")
        self.stage_runner = backend.make_stage_runner(model_class=model_cls, config=config)
        self.model = self.stage_runner.model
        self.model.eval()

        # 2) Processor + image-token metadata. The MLX track takes both
        # from mlx-vlm; the torch track keeps transformers'.
        if backend.name == "mlx-vlm":
            self.vlm = backend.make_stage_support(self, model_id=model_id, allow_hf=allow_hf)
        else:
            self.vlm = self._make_torch_support(
                model_id=model_id, dtype_str=dtype_str, allow_hf=allow_hf, transformers=transformers
            )
        self.processor = self.vlm.processor
        self.image_token_id = self.vlm.image_token_id
        self.eos_token_id = self.vlm.eos_token_id

    def _make_torch_support(
        self, model_id: str, dtype_str: str, allow_hf: bool, transformers: Any
    ) -> Any:
        """The transformers processor and the torch image merge."""
        import torch

        config_cls = transformers.AutoConfig
        processor_cls = transformers.AutoProcessor

        kwargs: dict[str, Any] = {"dtype": getattr(torch, dtype_str)}
        if not allow_hf:
            kwargs["local_files_only"] = True

        # The image token and eos live on the top-level Idefics3 shell
        # config; the fork mounts the text fields over it but keeps
        # ``vision_config`` / ``text_config`` intact.
        hf_config = config_cls.from_pretrained(model_id, **kwargs)
        processor = processor_cls.from_pretrained(model_id, **kwargs)
        image_token_id = getattr(hf_config, "image_token_id", None)
        if image_token_id is None:
            tok = processor.tokenizer
            try:
                image_token_id = tok.convert_tokens_to_ids("<image>")
            except KeyError:
                image_token_id = None
        eos = getattr(hf_config, "eos_token_id", None) or processor.tokenizer.eos_token_id
        return TorchVlmSupport(
            model=self.model,
            processor=processor,
            image_token_id=image_token_id,
            eos_token_id=eos if isinstance(eos, int) else int(eos[0]),
            device=self.device,
            dtype=getattr(torch, dtype_str),
        )

    def _build_merged_embeddings(
        self,
        input_ids: Any,
        pixel_values: Any,
    ) -> Any:
        """Return [T, hidden] merged embeddings, or None for text-only."""
        return self.vlm.merged_embeddings(input_ids, pixel_values)

    def __call__(self, payload: Any, sampling: Any) -> str:
        from nanovllm.engine.scheduler import Scheduler
        from nanovllm.engine.sequence import Sequence
        from nanovllm.sampling_params import SamplingParams as ForkSamplingParams

        prompt_text = (
            payload.get("prompt", "")
            if isinstance(payload, dict)
            else (payload if isinstance(payload, str) else str(payload))
        )
        extras = (
            dict(sampling.extra)
            if sampling is not None and getattr(sampling, "extra", None)
            else {}
        )
        images = list(extras.get("images") or [])
        # ``SamplingParams.max_tokens`` is the public knob; the deploy
        # YAML and the bench harness use ``extra["max_new_tokens"]``.
        # Read the public field first, fall back to the extra key.
        max_new_tokens = getattr(sampling, "max_tokens", None)
        if max_new_tokens is None:
            max_new_tokens = extras.get("max_new_tokens", 512)
        max_new_tokens = int(max_new_tokens)
        temperature = float(getattr(sampling, "temperature", 0.0) or 0.0)
        # Seed the sampler so the same seed reproduces the same tokens.
        seed = getattr(sampling, "seed", None)
        if seed is not None:
            self.vlm.seed(int(seed))
        # Stop strings: stop as soon as one of them appears in the text
        # generated so far.
        stop_strings = list(getattr(sampling, "stop", None) or [])
        # Throughput measurements need a fixed output length: with EOS
        # enabled a short prompt answers in two tokens, so a wall time
        # labelled "64 new tokens" would measure a two-token request.
        ignore_eos = bool(extras.get("ignore_eos", False))

        def _stop_hit(ids: list[int]) -> bool:
            text = self.processor.batch_decode([ids], skip_special_tokens=True)[0]
            return any(s in text for s in stop_strings)

        with profile_range(":tokenize"):
            # Build chat-template input; processor expands <image> placeholders
            # into the right number of patch tokens per image.
            input_ids, pixel_values = self.vlm.encode(prompt_text, images)

        with profile_range(":vlm-prefill"):
            # Vision + connector + merge (or None for text-only).
            merged_embeds = self._build_merged_embeddings(input_ids, pixel_values)

            # Fork scheduler path — mirrors minimind decode_minimind shape.
            stage_runner = self.stage_runner
            config = stage_runner.config
            # Fork SamplingParams asserts temperature > 1e-10. The value
            # is unused on the greedy branch (_next_token_ids takes argmax
            # without RNG); it only has to be a valid fork value.
            _fork_temp = max(float(temperature), 1e-5)
            fork_sp = ForkSamplingParams(
                temperature=_fork_temp,
                max_tokens=max_new_tokens,
                ignore_eos=ignore_eos,
            )
            sequence = Sequence(input_ids[0].tolist(), fork_sp)
            scheduler = Scheduler(config)
            scheduler.add(sequence)

            # Prefill step (one shot)
            seqs = scheduler.schedule()
            is_prefill = seqs[0].is_prefill
            prefill_ids, prefill_positions = stage_runner.prepare_prefill(seqs)
            temperatures = stage_runner.prepare_sample(seqs)
            if merged_embeds is not None:
                logits = stage_runner.forward(
                    prefill_ids,
                    prefill_positions,
                    is_prefill,
                    inputs_embeds=merged_embeds,
                )
            else:
                logits = stage_runner.forward(prefill_ids, prefill_positions, is_prefill)
            token_ids = _next_token_ids(
                logits, temperatures, temperature, stage_runner.sample
            ).tolist()
            scheduler.postprocess(seqs, token_ids)
            stage_runner.reset_context()
            generated: list[int] = list(token_ids)

        with profile_range(":vlm-decode"):
            # AR decode loop
            while not scheduler.is_finished():
                seqs = scheduler.schedule()
                is_prefill = seqs[0].is_prefill
                decode_ids, decode_positions = stage_runner.prepare_decode(seqs)
                temperatures = stage_runner.prepare_sample(seqs)
                logits = stage_runner.forward(decode_ids, decode_positions, is_prefill)
                token_ids = _next_token_ids(
                    logits, temperatures, temperature, stage_runner.sample
                ).tolist()
                scheduler.postprocess(seqs, token_ids)
                stage_runner.reset_context()
                generated.extend(token_ids)
                if not ignore_eos and generated[-1] == self.eos_token_id:
                    break
                if sequence.num_completion_tokens >= max_new_tokens:
                    break
                if stop_strings and _stop_hit(generated):
                    break

        return self.processor.batch_decode([generated], skip_special_tokens=True)[0]


__all__ = ["SmolVLMStage", "TorchVlmSupport", "_vlm_stage"]
