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

from nanovllm_omni.engine.ar_stage import ARRequest, ARStage
from nanovllm_omni.utils.profiling import profile_range

from .smolvlm import SmolVLMForConditionalGeneration

_MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
_DTYPE_ALLOWED = ("bfloat16", "float16", "float32")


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


class SmolVLMStage(ARStage):
    """Vision prefill + persistent fork-AR continuous-batching stage for SmolVLM."""

    def __init__(self, deploy: Any, args: Any, model_class: Any = None) -> None:
        super().__init__()
        # transformers stays a function-level import: the stage must be
        # importable without it, and tests/test_smolvlm.py pins that.
        import transformers

        from nanovllm_omni.backend import get_backend
        from nanovllm_omni.backend.torch_runner import (
            _ensure_dist,
            stage_kwargs_from_args,
        )

        extra = dict(getattr(args, "extra", None) or {})
        allow_hf = bool(extra.get("allow_hf_download", False))
        self.device = getattr(args, "device", None) or "cuda"
        dtype_arg = getattr(args, "dtype", None)
        if dtype_arg is not None and dtype_arg not in _DTYPE_ALLOWED:
            raise ValueError(
                f"smolvlm: dtype {dtype_arg!r} not in supported {list(_DTYPE_ALLOWED)}"
            )
        model_id = getattr(args, "model", None) or _MODEL_ID
        # ``None`` keeps the registry default: torch on CUDA/Mac, ascend
        # when torch.npu is live. An explicit ``args.backend`` still wins.
        backend_name = getattr(args, "backend", None) or extra.get("backend")

        # The backend owns the default dtype (torch/mlx: float16, ascend:
        # bfloat16); the stage only forwards an explicit caller choice.
        probe = get_backend(backend_name)
        backend_kwargs: dict[str, Any] = {}
        if dtype_arg is not None:
            backend_kwargs["dtype"] = dtype_arg
        if probe.capabilities.device_kwarg:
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
        dtype_str = backend.dtype
        self.dtype = dtype_str
        if backend.capabilities.process_group:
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
        # Default 1 matches deploy/smolvlm.yaml (max_num_seqs: 1) so larger
        # decode graphs do not take KV memory unless a multi-seq caller opts in.
        config.max_capture_bs = int(extra.get("vlm_max_capture_bs", 1))
        # An image request is 1088 vision tokens before the prompt, so
        # the fork default (512) sends every image decode step to the
        # eager path. 2048 covers one image plus 512 generated tokens.
        config.graph_max_seq_len = 2048
        model_cls = model_class or SmolVLMForConditionalGeneration
        if backend.name == "ascend":
            # Plain transformers vision tower: eager attention avoids an
            # SDPA/flash backend dependency on torch.npu.
            model_cls = functools.partial(model_cls, vision_attn_implementation="eager")
        # The backend chooses the runner class; the model family only
        # supplies its MLX loader/cache/forward adapter.
        from .vlm_mlx import SmolVlmMlxFamily

        self._mlx_family = SmolVlmMlxFamily()
        self.stage_runner = backend.make_stage_runner(
            model_class=model_cls, config=config, family=self._mlx_family
        )
        self.model = self.stage_runner.model
        self.model.eval()
        if backend.capabilities.array_framework == "mlx":
            self._embed = self.model.language_model.embed_tokens
            self.vlm = self._mlx_family.make_support(self.stage_runner)
        else:
            self._embed = self.model.model.text_model.embed_tokens
            self.vlm = self._make_torch_support(
                model_id=model_id, dtype_str=dtype_str, allow_hf=allow_hf, transformers=transformers
            )
        self.processor = self.vlm.processor
        self.image_token_id = self.vlm.image_token_id
        self.eos_token_id = self.vlm.eos_token_id
        self._init_ar(
            self.stage_runner,
            execution=backend.make_ar_execution(),
            eos_id=self.eos_token_id,
        )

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

    def embed_tokens(self, token_ids: Any) -> Any:
        """Text embeddings in the backend's array framework."""
        return self._embed(token_ids)

    def prepare_ar_request(self, payload: Any, sampling: Any) -> ARRequest:
        """Tokenize and run vision prefill for one SmolVLM request."""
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
        max_new_tokens = getattr(sampling, "max_tokens", None)
        if max_new_tokens is None:
            max_new_tokens = 512
        max_new_tokens = int(max_new_tokens)
        temperature = float(getattr(sampling, "temperature", 0.0) or 0.0)
        top_p = float(getattr(sampling, "top_p", 1.0) or 1.0)
        seed = getattr(sampling, "seed", None)
        stop_strings = list(getattr(sampling, "stop", None) or [])
        ignore_eos = bool(extras.get("ignore_eos", False))

        stop_hit = None
        if stop_strings:

            def stop_hit(ids: list[int]) -> bool:
                text = self.processor.batch_decode([ids], skip_special_tokens=True)[0]
                return any(s in text for s in stop_strings)

        with profile_range(":tokenize"):
            input_ids, pixel_values = self.vlm.encode(prompt_text, images)

        with profile_range(":vlm-prefill"):
            merged_embeds = self._build_merged_embeddings(input_ids, pixel_values)

        return ARRequest(
            token_ids=input_ids[0].tolist(),
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            ignore_eos=ignore_eos,
            seed=seed,
            stop_hit=stop_hit,
            inputs_embeds=merged_embeds,
        )

    def step_ar(self) -> list[tuple[str, Any, Any]]:
        """Profile each incremental VLM decode step."""
        with profile_range(":vlm-decode"):
            return super().step_ar()

    def format_ar_output(self, request: Any, state: Any) -> str:
        """Decode one finished request's generated tokens into text."""
        return self.processor.batch_decode([state.generated], skip_special_tokens=True)[0]


__all__ = [
    "SmolVLMStage",
    "TorchVlmSupport",
    "_vlm_stage",
]
