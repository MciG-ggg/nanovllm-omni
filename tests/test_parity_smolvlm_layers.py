"""Layer-wise SmolVLM parity probe: our NPU model vs HF CPU reference.

Diagnostic only (smoke, real NPU). It prints the first diverging stage;
the pass/fail gate stays in ``test_parity_smolvlm.py``.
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
    return cls.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32).eval()


def _stage() -> object:
    from nanovllm_omni.models.smolvlm.stage import SmolVLMStage

    args = SimpleNamespace(
        model=MODEL,
        device="npu",
        backend="ascend",
        dtype="float32",
        gpu_memory_utilization=0.7,
        max_num_batched_tokens=8192,
        max_num_seqs=1,
        extra={"allow_hf_download": False},
    )
    return SmolVLMStage(None, args)


def _capture(module, store: dict, name: str, combine=None) -> None:
    def hook(_module, _inputs, output):
        value = combine(output) if combine is not None else output
        if isinstance(value, tuple):
            value = value[0]
        store[name] = value.detach().float().cpu()

    module.register_forward_hook(hook)


def _our_layer_output(output):
    hidden, residual = output
    return hidden + residual


def _hf_layer_output(output):
    return output[0]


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
    stage = _stage()
    hf = _load_hf()

    ours: dict[str, torch.Tensor] = {}
    ref: dict[str, torch.Tensor] = {}
    our_text = stage.model.model.text_model
    hf_text = hf.model.text_model
    _capture(our_text.embed_tokens, ours, "embed")
    _capture(hf_text.embed_tokens, ref, "embed")
    for index, (our_layer, hf_layer) in enumerate(
        zip(our_text.layers, hf_text.layers, strict=True)
    ):
        _capture(our_layer, ours, f"layer.{index}", combine=_our_layer_output)
        _capture(hf_layer, ref, f"layer.{index}", combine=_hf_layer_output)
    _capture(our_text.norm, ours, "norm")
    _capture(hf_text.norm, ref, "norm")
    _capture(stage.model.lm_head, ours, "logits")
    _capture(hf.lm_head, ref, "logits")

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

    names = ["embed"] + [f"layer.{i}" for i in range(len(our_text.layers))] + ["norm", "logits"]
    print("stage                 maxdiff       mean       scale")
    first = None
    for name in names:
        maxdiff, mean, scale = _compare(name, ours, ref)
        print(f"{name:<20} {maxdiff:12.6f} {mean:10.6f} {scale:10.6f}")
        if first is None and maxdiff > 1e-3 * max(scale, 1.0):
            first = name
    print(f"FIRST_DIVERGENCE: {first}")
    assert len(ours) == len(names), "a forward hook did not fire"
