"""Stage wiring for MiniMind-O (the per-stage classes and the helpers
they need). Mirrors the ``stage.py`` convention used by
``models/sd_turbo/`` / ``smolvla/`` / ``smolvlm/``.

The fork-AR-Engine adapter layer (``StageRunner`` /
``_ensure_dist`` / ``get_stage_config`` /
``stage_kwargs_from_args``) lives in
:mod:`nanovllm_omni.engine.stage_runner`. This module owns
only the MiniMind-O specific bits:

  - weight slicing for the thinker-only safetensors
    (``_THINKER_KEEP_PREFIX`` / ``_thinker_only_dir`` /
    ``_resolve_model_path``) and the converted ``mlx_lm`` directory
    (``_resolve_mlx_model_path``)
  - HuggingFace tokenizer loader for the MiniMind-3o snapshot
  - ``ThinkerStage`` and ``TalkerStage`` high-level stage classes
    invoked by ``PipelineRunner``'s ``_stage_factory``.

Lazy load via factory: import this module only from inside the stage factory
functions in ``thinker.py`` — never at the top
of a sibling module. ``ModelRunner.__init__`` (pulled in by
``ThinkerStage``) drags in ``triton`` / ``flash-attn``,
which aren't available on CPU-only hosts.

Fork imports stay lazy — ``ModelRunner`` pulls in ``triton`` /
``flash-attn``, which isn't available on CPU-only hosts. The factory
functions (``_thinker_stage`` in ``thinker.py`` / ``_talker_stage``
here) trigger the heavy ``ModelRunner.__init__``; smoke
tests that only import factory symbols don't.

nano-vllm is installed as an editable package via ``uv``
(``[tool.uv.sources]`` in the root ``pyproject.toml``), so
``from nanovllm...`` resolves through the normal package mechanism.
"""

from __future__ import annotations

from typing import Any

from nanovllm_omni.backend import get_backend
from nanovllm_omni.engine.ar_stage import ARRequest, ARStage, _ARSeqState
from nanovllm_omni.engine.stage_runner import _ensure_dist, stage_kwargs_from_args
from nanovllm_omni.models.minimind_omni.hf_config import register_minimind_config
from nanovllm_omni.models.minimind_omni.stage_runner import (
    _advance_thinker_token,
    _as_ar_request,
    _build_thinker_decoded,
    _collect_bridge_torch,
    _sampler_with_rp,
    _track_mlx_thinker,
)

# ---------------------------------------------------------------------------
# ThinkerStage.
# ---------------------------------------------------------------------------


_THINKER_KEEP_PREFIX = ("embed_tokens.", "layers.", "norm.", "lm_head.")
# Vendor ``stream_generate`` post-EOS filler tokens (``enter_token_id``
# then ``pad_token_id`` in ``model_omni.py``). They never reach the user;
# they only keep the forward pass clocking so the talker tail drains.
_THINKER_ENTER_TOKEN = 201
_THINKER_PAD_TOKEN = 0
# Vendor constant — single channel of the audio-buffer pad (model_omni.py).
# The vendor talker needs post-EOS filler rows to reach its own stop token;
# 64 covers the 56 frames measured for the teacher-forced reference.
_TALKER_TAIL = 64


def _resolve_model_path(args: Any) -> str:
    """Pull the model directory from ``OmniEngineArgs.model``.

    Fork ``Config.__post_init__`` asserts ``os.path.isdir(self.model)``.
    Resolves Hub IDs (``jingyaogong/minimind-3o``) to a local snapshot
    via ``_resolve_snapshot`` from ``bundle``. Local paths pass through.

    The directory is then shaped to the thinker: ``_thinker_only_dir``
    keeps only the keys ``MiniMindThinker`` consumes, because fork
    ``load_model`` walks every key and crashes on unknowns.
    """
    from .bundle import _resolve_snapshot

    model = getattr(args, "model", None)
    if not model:
        raise ValueError(
            "OmniEngineArgs.model is required to construct a StageRunner "
            "(fork Config validates the model path is a real directory)."
        )
    return _thinker_only_dir(_resolve_snapshot(model))


def _stage_backend(args: Any, extra: dict[str, Any]) -> str:
    """Which backend this stage runs on.

    ``args.backend`` is the declared knob (``OmniEngineArgs.backend``, also
    settable per stage in the deploy YAML); ``extra["backend"]`` stays as the
    older escape hatch so existing callers keep working. The declared value
    wins, because that is the one the argument validator checked.
    """
    declared = getattr(args, "backend", None)
    if declared:
        return str(declared)
    return str(extra.get("backend", "torch"))


def _resolve_mlx_model_path(args: Any, subdir: str = "mlx-thinker") -> str:
    """A converted MLX directory next to the checkpoint.

    ``scripts/convert_minimind_thinker_mlx.py`` writes ``<checkpoint>/mlx-thinker``
    and ``scripts/convert_minimind_talker_mlx.py`` writes
    ``<checkpoint>/mlx-talker``; the MLX backend loads those directories
    instead of the torch checkpoint.
    """
    import os

    from .bundle import _resolve_snapshot

    model = getattr(args, "model", None)
    if not model:
        raise ValueError("OmniEngineArgs.model is required to construct a StageRunner")
    path = os.path.join(_resolve_snapshot(model), subdir)
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"no {subdir} at {path}; run scripts/convert_minimind_{subdir.split('-')[-1]}_mlx.py"
        )
    return path


def _thinker_only_dir(src: str) -> str:
    """Build a sibling directory with only thinker-shaped weights.

    Keeps the ``model.`` prefix on the backbone keys: ``MiniMindThinker``
    holds its backbone at ``self.model`` (the upstream ``MiniMindForCausalLM``
    shape), so the fork loader looks up ``model.embed_tokens.weight`` /
    ``model.layers.*`` / ``model.norm.weight``. The bare ``lm_head.weight``
    stays bare because the thinker's head lives at ``self.lm_head``.
    """
    import glob
    import hashlib
    import os
    import shutil

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = os.path.abspath(src)
    # Part of the cache key so a differently shaped checkpoint is not reused.
    cache_key = hashlib.sha1(f"{src}\0model.".encode()).hexdigest()[:12]
    dst = os.path.join("/tmp", f"minimind-thinker-only-{cache_key}")
    target = os.path.join(dst, "model.safetensors")

    if os.path.isfile(target):
        return dst

    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        if name.endswith((".json", ".py", ".jinja", ".md", ".txt")):
            shutil.copy2(os.path.join(src, name), os.path.join(dst, name))

    def _keep(k: str) -> str | None:
        """The key to write, or None when the thinker does not consume it.

        Keeps the ``model.`` backbone prefix on the way out; bare top-level
        keys (``lm_head.weight`` in the HF MiniMind checkpoint) pass through.
        """
        stripped = k[len("model.") :] if k.startswith("model.") else k
        return k if stripped.startswith(_THINKER_KEEP_PREFIX) else None

    tensors: dict = {}
    seen: set = set()
    src_files = sorted(glob.glob(os.path.join(src, "*.safetensors")))
    if not src_files:
        src_bin = os.path.join(src, "pytorch_model.bin")
        if not os.path.isfile(src_bin):
            raise FileNotFoundError(f"no safetensors or pytorch_model.bin in {src}")
        state = torch.load(src_bin, map_location="cpu", weights_only=True)
        for k, v in state.items():
            if not torch.is_tensor(v):
                continue
            name = _keep(k)
            if name is None:
                continue
            ptr = v.untyped_storage().data_ptr()
            if ptr in seen:
                v = v.clone()
            else:
                seen.add(ptr)
            tensors[name] = v.contiguous()
        save_file(tensors, target)
        return dst

    for src_file in src_files:
        with safe_open(src_file, framework="pt", device="cpu") as f:
            for k in f.keys():  # noqa: SIM118 - safe_open is not iterable
                name = _keep(k)
                if name is None:
                    continue
                v = f.get_tensor(k)
                ptr = v.untyped_storage().data_ptr()
                if ptr in seen:
                    v = v.clone()
                else:
                    seen.add(ptr)
                tensors[name] = v.contiguous()
    save_file(tensors, target)
    return dst


def _load_tokenizer(model_path: str) -> Any:
    """Load a HuggingFace tokenizer from the model directory.

    The MiniMind snapshot ships a plain ``PreTrainedTokenizerFast``, so
    no remote code is involved.
    """
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)


_THINKER_CHAT_MARKER = "<|im_start|>"


def _format_prompt(tokenizer: Any, prompt: str, open_thinking: bool) -> str:
    """Wrap a raw user prompt in the checkpoint chat template."""
    if _THINKER_CHAT_MARKER in prompt:
        return prompt
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        open_thinking=open_thinking,
    )


class ThinkerStage(ARStage):
    """Stage 0 — MiniMind thinker AR decode on persistent ``ARStage``."""

    def __init__(self, deploy: Any, args: Any, model_class: Any = None) -> None:
        super().__init__()
        self.deploy = deploy
        self.args = args
        extra = dict(getattr(args, "extra", None) or {})
        self._backend_name = _stage_backend(args, extra)
        from .thinker import MiniMindThinker

        self.model_class = model_class or MiniMindThinker
        # The local config class replaces the hub's ``auto_map`` file, so
        # no remote code runs and the fork Config can ask for none.
        register_minimind_config()
        stage_kwargs = stage_kwargs_from_args(args)
        stage_kwargs["trust_remote_code"] = False
        # Effective cap is min(max_capture_bs, max_num_seqs); deploy yaml
        # pins max_num_seqs=1 so larger buckets stay opt-in.
        stage_kwargs["max_capture_bs"] = int(extra.get("thinker_max_capture_bs", 1))
        # Official eval_omni.py runs the released weights in fp16 (`.half()`).
        if stage_kwargs.get("dtype") is None:
            stage_kwargs["dtype"] = "float16"
        backend = get_backend(self._backend_name, dtype=stage_kwargs["dtype"])
        self._backend = backend
        from .bundle import _resolve_snapshot

        checkpoint = getattr(args, "model", None)
        if not checkpoint:
            raise ValueError("OmniEngineArgs.model is required to construct a StageRunner")
        model_path = backend.model_path(_resolve_snapshot(checkpoint), role="thinker")
        if backend.capabilities.dense_kv:
            self.model_class = model_class
        else:
            stage_kwargs["device"] = getattr(args, "device", None)
        self.config = backend.make_config(
            model_path=model_path,
            **stage_kwargs,
        )
        if not backend.capabilities.dense_kv:
            self.config.enforce_eager = not extra.get("use_thinker_cuda_graph", True)
            _ensure_dist()
        self.stage_runner = backend.make_stage_runner(
            model_class=self.model_class,
            config=self.config,
        )
        self._tokenizer_path = model_path
        self._tokenizer: Any = None
        self._mlx = None
        if self._backend_name == "mlx":
            from .mlx_decode import MlxDecode

            self._mlx = MlxDecode(self.stage_runner)
        eos_id = getattr(self.config, "eos", None)
        if eos_id is None and self._mlx is not None:
            eos_id = self._mlx.eos_id(self.stage_runner)
        self._init_ar(self.stage_runner, backend=self._backend_name, eos_id=eos_id)

    def prepare_ar_request(self, payload: Any, sampling: Any) -> ARRequest:
        """Tokenize one prompt and return an ``ARRequest`` carrying ``ThinkerDecode``."""
        tokenizer = self._get_tokenizer()
        return _as_ar_request(self._prepare_decode(payload, sampling, tokenizer))

    def format_ar_output(self, request: Any, state: _ARSeqState) -> Any:
        """Re-capture bridge rows and build ``ThinkerStageOutput``."""
        decoded = _build_thinker_decoded(self._runner, state, self._mlx)
        return self._stage_output(request, decoded, self._get_tokenizer())

    def state_slice(self, request_id: str) -> Any:
        """Bridge rows collected so far for ``request_id``."""
        for sequence, rid in self._request_ids.items():
            if rid != request_id:
                continue
            bridge = self._states[sequence].bridge_hidden
            if bridge is None:
                raise KeyError(request_id)
            return bridge
        raise KeyError(request_id)

    def _on_sequence_added(self, sequence: Any, request: ARRequest) -> None:
        _track_mlx_thinker(self._mlx, sequence, request.extra)

    def _on_forward_torch(self, seqs: list[Any], is_prefill: bool) -> None:
        _collect_bridge_torch(self._runner, seqs, self._states)

    def _on_forward_mlx(self, seqs: list[Any], is_prefill: bool) -> None:
        if self._mlx is not None:
            self._mlx.collect_bridge(seqs, is_prefill, self._states)

    def _sample_torch(self, seqs: list[Any], logits: Any, temperatures: Any) -> list[int]:
        return self._runner.sample(
            logits, temperatures, sampler=_sampler_with_rp(seqs, self._states)
        ).tolist()

    def _sample_mlx(self, mx: Any, seqs: list[Any], logits: Any, temperatures: Any) -> list[int]:
        return self._mlx.sample(seqs, logits, temperatures)

    def _partial_chunk_token(self) -> int:
        return _THINKER_PAD_TOKEN

    def _advance_token(
        self,
        sequence: Any,
        state: _ARSeqState,
        sampled_id: int,
        position: int,
        is_prefill: bool,
        logits: Any,
        per_sequence_decode: bool,
    ) -> int:
        return _advance_thinker_token(
            sequence,
            state,
            sampled_id,
            position,
            is_prefill,
            logits,
            per_sequence_decode=per_sequence_decode,
            eos_id=self._eos_id,
            enter_token=_THINKER_ENTER_TOKEN,
            pad_token=_THINKER_PAD_TOKEN,
            talker_tail=_TALKER_TAIL,
            mlx_helper=self._mlx,
        )

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = _load_tokenizer(self._tokenizer_path)
            tok_eos = getattr(self._tokenizer, "eos_token_id", None)
            if tok_eos is not None:
                self._eos_id = tok_eos
        return self._tokenizer

    def _stage_output(
        self,
        request: Any,
        result: Any,
        tokenizer: Any,
    ) -> Any:
        """Build the talker-facing output from one finished decode."""
        import torch

        from .stage_processors import ThinkerStageOutput

        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is None:
            eos_id = getattr(self.config, "eos", None)
        eos_index = next((i for i, token in enumerate(result.generated) if token == eos_id), None)
        content_len = len(result.generated) if eos_index is None else eos_index
        return ThinkerStageOutput(
            bridge_states=(
                result.bridge_hidden if result.bridge_hidden is not None else torch.empty(0)
            ),
            prompt_token_ids=tuple(request.token_ids),
            output_token_ids=tuple(result.generated),
            text_token_ids=tuple(request.token_ids + result.generated),
            text=tokenizer.decode(result.generated[:content_len], skip_special_tokens=True),
            text_state=result.text_state,
            request_id=getattr(request, "request_id", None),
            metadata={"content_len": content_len, "talker_tail": _TALKER_TAIL},
        )

    def _prepare_decode(
        self,
        payload: Any,
        sampling: Any,
        tokenizer: Any,
    ) -> Any:
        """Turn one prompt + ``SamplingParams`` into a ``ThinkerDecode``."""
        from .stage_runner import ThinkerDecode

        open_thinking = bool((getattr(sampling, "extra", None) or {}).get("open_thinking", False))
        prompt = _format_prompt(tokenizer, str(payload), open_thinking)
        token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not token_ids:
            token_ids = [tokenizer.eos_token_id or 0]

        max_tokens = getattr(sampling, "max_tokens", None)
        if max_tokens is None:
            max_tokens = (getattr(sampling, "extra", None) or {}).get("max_tokens", 512)

        temperature = getattr(sampling, "temperature", None)
        if temperature is None:
            temperature = (getattr(sampling, "extra", None) or {}).get("temperature", 0.7)
        temperature = float(temperature)
        if temperature <= 1e-10:
            temperature = 1e-5

        stop_strings = list(getattr(sampling, "stop", None) or [])

        def _stop_hit(ids: list[int]) -> bool:
            text = tokenizer.decode(ids, skip_special_tokens=True)
            return any(s in text for s in stop_strings)

        return ThinkerDecode(
            token_ids=token_ids,
            max_tokens=int(max_tokens),
            temperature=temperature,
            repetition_penalty=float(
                (getattr(sampling, "extra", None) or {}).get("repetition_penalty", 1.05) or 1.05
            ),
            top_p=float(getattr(sampling, "top_p", 1.0) or 1.0),
            seed=getattr(sampling, "seed", None),
            stop_hit=_stop_hit if stop_strings else None,
        )


__all__ = [
    "ThinkerStage",
]
