"""Module-wise SmolVLM parity probe: our NPU model vs HF CPU reference.

Diagnostic only (smoke, real NPU). It prints the actual dtypes, the
attention class, the imported module paths, and a per-module
``maxdiff/mean/scale`` table, then the first diverging module.
The pass/fail gate stays in ``test_parity_smolvlm.py``.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("PIL.Image")

MODEL = os.environ.get("SMOLVLM_MODEL_DIR", "HuggingFaceTB/SmolVLM-500M-Instruct")
PROMPT = "What is the capital of France?"
STAGE_DTYPE = os.environ.get("SMOLVLM_STAGE_DTYPE", "float32")
REF_DTYPE = os.environ.get("SMOLVLM_REF_DTYPE", "float32")


def _npu_ready() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return torch.npu.is_available()


requires_npu = pytest.mark.skipif(not _npu_ready(), reason="requires Ascend NPU")


def _load_hf() -> object:
    cls = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(
        transformers, "AutoModelForVision2Seq", None
    )
    if cls is None:
        pytest.skip("transformers has no vision-to-text auto class")
    return cls.from_pretrained(MODEL, local_files_only=True, dtype=getattr(torch, REF_DTYPE)).eval()


def _stage() -> object:
    from nanovllm_omni.models.smolvlm.stage import SmolVLMStage

    args = SimpleNamespace(
        model=MODEL,
        device="npu",
        backend="ascend",
        dtype=STAGE_DTYPE,
        gpu_memory_utilization=0.7,
        max_num_batched_tokens=8192,
        max_num_seqs=1,
        extra={"allow_hf_download": False},
    )
    return SmolVLMStage(None, args)


def _first(output):
    return output[0] if isinstance(output, tuple) else output


def _our_layer_output(output):
    hidden, residual = output
    return hidden + residual


def _capture(module, store: dict, name: str, combine) -> None:
    def hook(_module, _inputs, output):
        value = combine(output)
        if isinstance(value, tuple):
            value = value[0]
        store[name] = value.detach().float().cpu()

    module.register_forward_hook(hook)


def _capture_pre(module, store: dict, name: str, combine) -> None:
    def hook(_module, inputs):
        value = combine(inputs)
        if isinstance(value, tuple):
            value = value[0]
        store[name] = value.detach().float().cpu()

    module.register_forward_pre_hook(hook)


def _squeeze(value: torch.Tensor) -> torch.Tensor:
    return value.squeeze(0) if value.dim() == 3 else value


def _compare(name: str, ours: dict, ref: dict) -> tuple[float, float, float]:
    left = _squeeze(ours[name])
    right = _squeeze(ref[name])
    if name == "logits":
        # Our prefill head returns the last scheduled token; the HF hook
        # captures every position. Compare the same last row.
        left = left[-1:]
        right = right[-1:]
    if left.shape != right.shape:
        raise AssertionError(f"{name}: shape {left.shape} vs {right.shape}")
    diff = (left - right).abs()
    return diff.max().item(), diff.mean().item(), right.abs().max().item()


@requires_npu
@pytest.mark.smoke
def test_smolvlm_layerwise_divergence() -> None:
    import nanovllm_omni
    from nanovllm_omni.backend import ascend_attention

    stage = _stage()
    hf = _load_hf()
    our_text = stage.model.model.text_model
    hf_text = hf.model.text_model

    print(
        f"stage dtype env={STAGE_DTYPE!r} actual={next(stage.model.parameters()).dtype} "
        f"device={next(stage.model.parameters()).device}"
    )
    print(
        f"ref dtype env={REF_DTYPE!r} actual={next(hf.parameters()).dtype} "
        f"device={next(hf.parameters()).device}"
    )
    print(f"nanovllm_omni={nanovllm_omni.__file__}")
    print(f"ascend_attention={ascend_attention.__file__}")
    attn = our_text.layers[0].self_attn.attn
    print(f"attention class={type(attn).__module__}.{type(attn).__name__}")
    for name in ("input_layernorm", "post_attention_layernorm"):
        ours_w = getattr(our_text.layers[0], name).weight.detach().float().cpu()
        ref_w = getattr(hf_text.layers[0], name).weight.detach().float().cpu()
        print(f"weight {name} maxdiff={(ours_w - ref_w).abs().max().item():.6f}")

    ours: dict[str, torch.Tensor] = {}
    ref: dict[str, torch.Tensor] = {}
    _capture(our_text.embed_tokens, ours, "embed", _first)
    _capture(hf_text.embed_tokens, ref, "embed", _first)
    for index, (our_layer, hf_layer) in enumerate(
        zip(our_text.layers, hf_text.layers, strict=True)
    ):
        prefix = f"layer.{index}"
        _capture(our_layer.input_layernorm, ours, f"{prefix}.input_norm", _first)
        _capture(hf_layer.input_layernorm, ref, f"{prefix}.input_norm", _first)
        _capture(our_layer.self_attn, ours, f"{prefix}.attn", _first)
        _capture(hf_layer.self_attn, ref, f"{prefix}.attn", _first)
        _capture(
            our_layer.post_attention_layernorm,
            ours,
            f"{prefix}.post_norm",
            _first,
        )
        _capture_pre(
            our_layer.post_attention_layernorm,
            ours,
            f"{prefix}.post_in",
            lambda inputs: inputs[0] + inputs[1],
        )
        _capture(
            hf_layer.post_attention_layernorm,
            ref,
            f"{prefix}.post_norm",
            _first,
        )
        _capture_pre(
            hf_layer.post_attention_layernorm,
            ref,
            f"{prefix}.post_in",
            lambda inputs: inputs[0],
        )
        _capture(our_layer.mlp, ours, f"{prefix}.mlp", _first)
        _capture(hf_layer.mlp, ref, f"{prefix}.mlp", _first)
        _capture(our_layer, ours, f"{prefix}.out", _our_layer_output)
        _capture(hf_layer, ref, f"{prefix}.out", _first)
    _capture(our_text.norm, ours, "norm", _first)
    _capture(hf_text.norm, ref, "norm", _first)
    _capture(stage.model.lm_head, ours, "logits", _first)
    _capture(hf.lm_head, ref, "logits", _first)

    input_ids, pixel_values = stage.vlm.encode(PROMPT, [])
    assert pixel_values is None
    ids = input_ids.cpu()

    with torch.inference_mode():
        hf(input_ids=ids, use_cache=False)

    from nanovllm.engine.scheduler import Scheduler
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams as ForkSamplingParams

    sequence = Sequence(
        input_ids[0].tolist(),
        ForkSamplingParams(temperature=1e-5, max_tokens=1),
    )
    scheduler = Scheduler(stage.stage_runner.config)
    scheduler.add(sequence)
    seqs = scheduler.schedule()
    prefill_ids, positions = stage.stage_runner.prepare_prefill(seqs)
    stage.stage_runner.forward(prefill_ids, positions, seqs[0].is_prefill)
    stage.stage_runner.reset_context()

    names = ["embed"]
    for index in range(len(our_text.layers)):
        prefix = f"layer.{index}"
        names.extend(
            [
                f"{prefix}.input_norm",
                f"{prefix}.attn",
                f"{prefix}.post_in",
                f"{prefix}.post_norm",
                f"{prefix}.mlp",
                f"{prefix}.out",
            ]
        )
    names.extend(["norm", "logits"])

    print("module                            maxdiff       mean       scale")
    first = None
    for name in names:
        maxdiff, mean, scale = _compare(name, ours, ref)
        print(f"{name:<32} {maxdiff:12.6f} {mean:10.6f} {scale:10.6f}")
        if first is None and maxdiff > 1e-3 * max(scale, 1.0):
            first = name
    print(f"FIRST_DIVERGENCE: {first}")
    assert len(ours) == len(names), "a forward hook did not fire"
