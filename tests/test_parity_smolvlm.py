"""SmolVLM greedy text parity vs HF Idefics3 (docs/adr/0011-parity-standard.md P1)."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("PIL.Image")

MODEL = os.environ.get("SMOLVLM_MODEL_DIR", "HuggingFaceTB/SmolVLM-500M-Instruct")
MAX_NEW_TOKENS = 16
DEVICE = os.environ.get("SMOLVLM_DEVICE", "cuda")
REF_DEVICE = os.environ.get("SMOLVLM_REF_DEVICE", DEVICE)
STAGE_DTYPE = os.environ.get("SMOLVLM_STAGE_DTYPE")
REF_DTYPE = os.environ.get("SMOLVLM_REF_DTYPE")


def _stage_dtype(reference_dtype: str) -> str:
    """NPU production runs bf16; the CPU reference may be fp32."""
    if STAGE_DTYPE:
        return STAGE_DTYPE
    return "bfloat16" if DEVICE == "npu" else reference_dtype


def _device_ready(device: str) -> bool:
    if device == "cuda":
        return torch.cuda.is_available()
    if device == "npu":
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            return False
        return torch.npu.is_available()
    return device == "cpu"


def _skip_unless_ready() -> None:
    if not _device_ready(DEVICE):
        pytest.skip(f"{DEVICE} required for the stage")
    if not _device_ready(REF_DEVICE):
        pytest.skip(f"{REF_DEVICE} required for the reference")
    if os.path.isdir(MODEL):
        return
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(MODEL, local_files_only=True)
    except Exception:
        pytest.skip(f"SmolVLM checkpoint not cached locally: {MODEL}")


def _load_hf(device: str) -> object:
    cls = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(
        transformers, "AutoModelForVision2Seq", None
    )
    if cls is None:
        pytest.skip("transformers has no vision-to-text auto class")

    processor = transformers.AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    if REF_DTYPE:
        load_dtype = getattr(torch, REF_DTYPE)
    else:
        load_dtype = torch.float32 if device == "cpu" else "auto"
    try:
        model = cls.from_pretrained(MODEL, local_files_only=True, dtype=load_dtype)
    except TypeError:
        model = cls.from_pretrained(MODEL, local_files_only=True, torch_dtype=load_dtype)

    return processor, model.to(device).eval()


def _hf_answer(processor: object, model: object, prompt: str, image: object, device: str) -> str:
    content = ([{"type": "image"}] if image is not None else []) + [
        {"type": "text", "text": prompt}
    ]
    chat = processor.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True
    )
    inputs = processor(
        text=chat, images=None if image is None else [image], return_tensors="pt"
    ).to(device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

    return processor.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)


def _stage(dtype: str) -> object:
    from types import SimpleNamespace

    from nanovllm_omni.models.smolvlm.stage import SmolVLMStage

    args = SimpleNamespace(
        model=MODEL,
        device=DEVICE,
        dtype=dtype,
        gpu_memory_utilization=0.7,
        max_num_batched_tokens=8192,
        max_num_seqs=1,
        extra={"allow_hf_download": False},
    )

    return SmolVLMStage(None, args)


def _our_answer(stage: object, prompt: str, image: object) -> str:
    from nanovllm_omni import SamplingParams

    sampling = SamplingParams(
        max_tokens=MAX_NEW_TOKENS,
        temperature=0.0,
        extra={"images": [image]} if image is not None else {},
    )

    return stage(prompt, sampling)


def _empty_cache(device: str) -> None:
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "npu":
        torch.npu.empty_cache()


@pytest.mark.smoke
def test_smolvlm_greedy_matches_hf() -> None:
    _skip_unless_ready()
    from PIL import Image

    cases = [
        ("What is the capital of France?", None),
        ("Describe the image in one sentence.", Image.new("RGB", (384, 384), (200, 30, 30))),
    ]

    processor, model = _load_hf(REF_DEVICE)
    dtype = str(model.dtype).replace("torch.", "")
    expected = [_hf_answer(processor, model, prompt, image, REF_DEVICE) for prompt, image in cases]
    del model
    _empty_cache(REF_DEVICE)

    stage = _stage(_stage_dtype(dtype))
    actual = [_our_answer(stage, prompt, image) for prompt, image in cases]

    assert actual == expected


def _our_prefill_logits(stage: object, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
    from nanovllm.engine.scheduler import Scheduler
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams as ForkSamplingParams

    input_ids, pixel_values = stage.vlm.encode(prompt, [])
    merged = stage._build_merged_embeddings(input_ids, pixel_values)
    sequence = Sequence(
        input_ids[0].tolist(),
        ForkSamplingParams(temperature=1e-5, max_tokens=1),
    )
    scheduler = Scheduler(stage.stage_runner.config)
    scheduler.add(sequence)
    seqs = scheduler.schedule()
    ids, positions = stage.stage_runner.prepare_prefill(seqs)
    if merged is not None:
        logits = stage.stage_runner.forward(
            ids, positions, seqs[0].is_prefill, inputs_embeds=merged
        )
    else:
        logits = stage.stage_runner.forward(ids, positions, seqs[0].is_prefill)
    stage.stage_runner.reset_context()
    return logits[-1].float().cpu(), input_ids.cpu()


def _hf_prefill_logits(
    processor: object, model: object, prompt: str, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    chat = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        add_generation_prompt=True,
    )
    inputs = processor(text=chat, images=None, return_tensors="pt")
    with torch.inference_mode():
        logits = model(input_ids=inputs["input_ids"].to(device)).logits[0, -1].float().cpu()
    return logits, inputs["input_ids"].cpu()


@pytest.mark.smoke
def test_smolvlm_prefill_logits_match_the_reference() -> None:
    """P2 sanity: last-position logits vs the reference, text-only prompt."""
    _skip_unless_ready()
    prompt = "What is the capital of France?"

    processor, model = _load_hf(REF_DEVICE)
    dtype = str(model.dtype).replace("torch.", "")
    ref_logits, ref_ids = _hf_prefill_logits(processor, model, prompt, REF_DEVICE)
    del model
    _empty_cache(REF_DEVICE)

    stage = _stage(_stage_dtype(dtype))
    our_logits, our_ids = _our_prefill_logits(stage, prompt)

    assert torch.equal(our_ids, ref_ids), "tokenizer/chat-template input ids diverged"
    assert our_logits.argmax().item() == ref_logits.argmax().item()
    diff = (our_logits - ref_logits).abs()
    maxdiff = diff.max().item()
    scale = ref_logits.abs().max().item()
    top2 = torch.topk(ref_logits, 2).values
    ref_dtype = REF_DTYPE or ("float32" if REF_DEVICE == "cpu" else "auto")
    print(
        f"stage_dtype={_stage_dtype(dtype)} ref_dtype={ref_dtype} "
        f"maxdiff={maxdiff:.6f} mean={diff.mean().item():.6f} "
        f"p99={torch.quantile(diff, 0.99).item():.6f} "
        f"scale={scale:.6f} top1_margin={(top2[0] - top2[1]).item():.6f}"
    )
    # Logits are unbounded, so the bf16 bound is relative (ADR 0011 §1:
    # bf16 gets a measured bound + margin, not the fp32 absolute atol).
    assert maxdiff <= 5e-2 * max(scale, 1.0), f"maxdiff={maxdiff} scale={scale}"
