#!/usr/bin/env python3
"""Profile SmolVLM end to end on CUDA or Ascend NPU with one code path.

Wall-clock numbers use ``time.perf_counter`` and an explicit device
synchronize before and after every window. TTFT stops after the prefill
step returns and the first token is sampled, matching
``tools/probe_serial_ttft.py``.

Usage:
    python tools/bench_smolvlm_profile.py --device cuda --runs 5
    python tools/bench_smolvlm_profile.py --device npu --profile --trace-dir /tmp

The script mirrors ``SmolVLMStage.__call__`` (encode -> vision/connector ->
prefill -> decode) so it can time each phase. It does not modify the model
or the stage.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RunResult:
    ttft_s: float
    total_s: float
    tokens: int
    text: str
    phases: dict[str, float]
    peak_alloc_mib: float
    peak_reserved_mib: float


def _make_synthetic_image(path: Path) -> Path:
    """224x224 RGB gradient, same generator as the SmolVLM example."""
    from PIL import Image

    width = height = 224
    pixels = [
        (
            int(128 + 127 * math.sin(i / 16.0)),
            int(128 + 127 * math.sin(j / 16.0)),
            int(128 + 127 * math.cos((i + j) / 22.0)),
        )
        for j in range(height)
        for i in range(width)
    ]
    image = Image.new("RGB", (width, height))
    image.putdata(pixels)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    return path


def _sync(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "npu":
        torch.npu.synchronize()


def _reset_peak(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    elif device == "npu":
        torch.npu.reset_peak_memory_stats()


def _peak_memory(device: str) -> tuple[float, float]:
    import torch

    if device == "cuda":
        alloc = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
    elif device == "npu":
        alloc = torch.npu.max_memory_allocated()
        reserved = torch.npu.max_memory_reserved()
    else:
        return 0.0, 0.0
    return alloc / 2**20, reserved / 2**20


@contextlib.contextmanager
def _phase(name: str, phases: dict[str, float]):
    import torch

    start = time.perf_counter()
    with torch.profiler.record_function(f"smolvlm.{name}"):
        yield
    phases[name] = phases.get(name, 0.0) + (time.perf_counter() - start)


def _run_once(
    stage: Any,
    prompt: str,
    image: Any,
    max_new_tokens: int,
    ignore_eos: bool,
    seed: int,
    device: str,
) -> RunResult:
    import torch
    from nanovllm.engine.scheduler import Scheduler
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams as ForkSamplingParams

    phases: dict[str, float] = {}
    torch.manual_seed(seed)
    _sync(device)
    started = time.perf_counter()

    with _phase("encode", phases):
        images = [image] if image is not None else []
        input_ids, pixel_values = stage.vlm.encode(prompt, images)

    with _phase("vision_connector", phases):
        merged = stage._build_merged_embeddings(input_ids, pixel_values)

    fork_sp = ForkSamplingParams(
        temperature=1e-5,
        max_tokens=max_new_tokens,
        ignore_eos=ignore_eos,
    )
    sequence = Sequence(input_ids[0].tolist(), fork_sp)
    scheduler = Scheduler(stage.stage_runner.config)
    scheduler.add(sequence)

    with _phase("prefill", phases):
        seqs = scheduler.schedule()
        ids, positions = stage.stage_runner.prepare_prefill(seqs)
        temperatures = stage.stage_runner.prepare_sample(seqs)
        if merged is not None:
            logits = stage.stage_runner.forward(
                ids, positions, seqs[0].is_prefill, inputs_embeds=merged
            )
        else:
            logits = stage.stage_runner.forward(ids, positions, seqs[0].is_prefill)
        token_ids = stage.stage_runner.sample(logits, temperatures).tolist()
        scheduler.postprocess(seqs, token_ids)
        stage.stage_runner.reset_context()

    _sync(device)
    ttft_s = time.perf_counter() - started
    generated = list(token_ids)

    with _phase("decode", phases):
        while not scheduler.is_finished():
            seqs = scheduler.schedule()
            ids, positions = stage.stage_runner.prepare_decode(seqs)
            temperatures = stage.stage_runner.prepare_sample(seqs)
            logits = stage.stage_runner.forward(ids, positions, seqs[0].is_prefill)
            token_ids = stage.stage_runner.sample(logits, temperatures).tolist()
            scheduler.postprocess(seqs, token_ids)
            stage.stage_runner.reset_context()
            generated.extend(token_ids)
            if not ignore_eos and generated[-1] == stage.eos_token_id:
                break
            if sequence.num_completion_tokens >= max_new_tokens:
                break

    _sync(device)
    total_s = time.perf_counter() - started
    peak_alloc, peak_reserved = _peak_memory(device)
    text = stage.processor.batch_decode([generated], skip_special_tokens=True)[0]
    return RunResult(
        ttft_s=ttft_s,
        total_s=total_s,
        tokens=len(generated),
        text=text,
        phases=phases,
        peak_alloc_mib=peak_alloc,
        peak_reserved_mib=peak_reserved,
    )


def _stats(values: list[float]) -> tuple[float, float, float]:
    return min(values), statistics.median(values), max(values)


def _print_ms(label: str, values_s: list[float]) -> None:
    lo, mid, hi = _stats([value * 1000.0 for value in values_s])
    print(f"  {label:<16} min={lo:9.3f} median={mid:9.3f} max={hi:9.3f} ms")


def _print_rate(label: str, values: list[float]) -> None:
    lo, mid, hi = _stats(values)
    print(f"  {label:<16} min={lo:9.2f} median={mid:9.2f} max={hi:9.2f} tok/s")


def _environment_lines(device: str) -> list[str]:
    import torch

    lines = [
        f"python {sys.version.split()[0]}",
        f"platform {platform.platform()}",
        f"torch {torch.__version__}",
        f"HF_ENDPOINT {os.environ.get('HF_ENDPOINT', '(unset)')}",
    ]
    try:
        import transformers

        lines.append(f"transformers {transformers.__version__}")
    except ImportError:
        lines.append("transformers MISSING")
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        lines.append(f"cuda {props.name} total={props.total_memory / 2**30:.1f} GiB")
        lines.append(f"device_count {torch.cuda.device_count()}")
    elif device == "npu":
        import torch_npu

        free, total = torch.npu.mem_get_info()
        lines.append(f"torch_npu {torch_npu.__version__}")
        lines.append(f"npu {torch.npu.get_device_name(0)}")
        lines.append(f"hbm total={total / 2**20:.0f} MiB free={free / 2**20:.0f} MiB")
        lines.append(f"device_count {torch.npu.device_count()}")
    else:
        lines.append("device cpu")
    return lines


def _top_ops(prof: Any, limit: int = 20) -> list[tuple[str, int, float, float]]:
    rows: list[tuple[str, int, float, float]] = []
    for event in prof.key_averages():
        device_us = 0.0
        for attr in ("self_device_time_total", "self_npu_time_total", "self_cuda_time_total"):
            value = getattr(event, attr, None)
            if value:
                device_us = float(value)
                break
        if device_us <= 0.0:
            continue
        rows.append(
            (
                str(event.key),
                int(event.count),
                device_us / 1000.0,
                float(getattr(event, "self_cpu_time_total", 0.0)) / 1000.0,
            )
        )
    rows.sort(key=lambda row: row[2], reverse=True)
    return rows[:limit]


def _top_cpu_ops(prof: Any, limit: int = 15) -> list[tuple[str, int, float, float]]:
    rows: list[tuple[str, int, float, float]] = []
    for event in prof.key_averages():
        cpu_ms = float(getattr(event, "self_cpu_time_total", 0.0)) / 1000.0
        if cpu_ms <= 0.0:
            continue
        device_ms = 0.0
        for attr in ("self_device_time_total", "self_npu_time_total", "self_cuda_time_total"):
            value = getattr(event, attr, None)
            if value:
                device_ms = float(value) / 1000.0
                break
        rows.append((str(event.key), int(event.count), cpu_ms, device_ms))
    rows.sort(key=lambda row: row[2], reverse=True)
    return rows[:limit]


def _profile_totals(prof: Any) -> dict[str, float]:
    """CPU/device totals and the one-time part of each.

    CPU and device totals overlap (a kernel launch costs CPU time and
    produces device work), so the ratio is a trend indicator, not exact
    attribution. The one-time part is CUDA module loading on the device
    and dynamo/inductor compilation on the CPU.
    """
    totals = {
        "cpu_ms": 0.0,
        "device_ms": 0.0,
        "one_time_cpu_ms": 0.0,
        "one_time_device_ms": 0.0,
    }
    for event in prof.key_averages():
        key = str(event.key)
        cpu_ms = float(getattr(event, "self_cpu_time_total", 0.0)) / 1000.0
        device_ms = 0.0
        for attr in ("self_device_time_total", "self_npu_time_total", "self_cuda_time_total"):
            value = getattr(event, attr, None)
            if value:
                device_ms = float(value) / 1000.0
                break
        totals["cpu_ms"] += cpu_ms
        totals["device_ms"] += device_ms
        if "Lazy Function Loading" in key or "Runtime Triggered Module Loading" in key:
            totals["one_time_device_ms"] += device_ms
            totals["one_time_cpu_ms"] += cpu_ms
        if "dynamo" in key.lower():
            totals["one_time_cpu_ms"] += cpu_ms
    return totals


def _run_profile(
    stage: Any,
    prompt: str,
    image: Any,
    max_new_tokens: int,
    ignore_eos: bool,
    seed: int,
    device: str,
    trace_dir: Path,
) -> Path:
    if device == "cuda":
        from torch.profiler import ProfilerActivity, profile

        profiler = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
    else:
        import torch_npu

        profiler = torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ]
        )

    with profiler as prof:
        result = _run_once(stage, prompt, image, max_new_tokens, ignore_eos, seed, device)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    trace_path = trace_dir / f"smolvlm_profile_{device}_{stamp}.json"
    trace_dir.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(trace_path))

    print(
        f"  profiled run: ttft={result.ttft_s * 1000:.3f} ms "
        f"total={result.total_s * 1000:.3f} ms tokens={result.tokens}"
    )
    totals = _profile_totals(prof)
    cpu_ms = totals["cpu_ms"]
    device_ms = totals["device_ms"]
    adjusted_cpu = cpu_ms - totals["one_time_cpu_ms"]
    adjusted_device = device_ms - totals["one_time_device_ms"]
    ratio = adjusted_cpu / adjusted_device if adjusted_device > 0 else float("inf")
    print(
        f"  totals: cpu={cpu_ms:.3f} ms device={device_ms:.3f} ms "
        f"one_time_cpu={totals['one_time_cpu_ms']:.3f} ms "
        f"one_time_device={totals['one_time_device_ms']:.3f} ms"
    )
    print(
        f"  adjusted: cpu={adjusted_cpu:.3f} ms device={adjusted_device:.3f} ms "
        f"cpu/device={ratio:.3f} (overlapping totals; trend only)"
    )
    print("  top ops by self device time:")
    for name, count, device_ms, cpu_ms in _top_ops(prof):
        print(f"    {device_ms:10.3f} ms  x{count:<6} cpu={cpu_ms:9.3f} ms  {name}")
    print("  top ops by self CPU time:")
    for name, count, cpu_ms, device_ms in _top_cpu_ops(prof):
        print(f"    {cpu_ms:10.3f} ms  x{count:<6} device={device_ms:9.3f} ms  {name}")
    return trace_path


def _build_stage(model: str, device: str, backend: str, eager: bool) -> Any:
    from types import SimpleNamespace

    from nanovllm_omni.models.smolvlm.stage import SmolVLMStage

    dtype = "bfloat16" if device == "npu" else "float16"
    args = SimpleNamespace(
        model=model,
        device=device,
        backend=backend,
        dtype=dtype,
        gpu_memory_utilization=0.85,
        max_num_batched_tokens=8192,
        max_num_seqs=1,
        extra={"allow_hf_download": False, "use_cuda_graph": not eager},
    )
    return SmolVLMStage(None, args)


def _resolve_device(requested: str | None) -> str:
    import torch

    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass
    else:
        if torch.npu.is_available():
            return "npu"
    raise SystemExit("no CUDA/NPU device found; SmolVLM needs one of them")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    parser.add_argument("--device", choices=("cuda", "npu"), default=None)
    parser.add_argument(
        "--backend", default=None, help="torch on CUDA, ascend on NPU (default: auto)"
    )
    parser.add_argument("--prompt", default="Describe this image in one sentence.")
    parser.add_argument("--image", default=None)
    parser.add_argument("--no-image", action="store_true", help="text-only request")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--eager", action="store_true", help="disable CUDA graph capture")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--trace-dir", default="/tmp")
    args = parser.parse_args()

    device = _resolve_device(args.device)
    backend = args.backend or ("ascend" if device == "npu" else "torch")
    if args.no_image:
        image_path = None
        image = None
    else:
        image_path = (
            Path(args.image)
            if args.image
            else _make_synthetic_image(Path("/tmp/smolvlm_profile_synthetic.png"))
        )
        from PIL import Image

        image = Image.open(image_path).convert("RGB")

    print("== environment ==")
    for line in _environment_lines(device):
        print(f"  {line}")
    print(f"  backend {backend}")
    print(f"  model {args.model}")
    print(f"  image {image_path if image_path is not None else '(none, text-only)'}")

    print("== load stage ==", flush=True)
    stage = _build_stage(args.model, device, backend, args.eager)

    for index in range(args.warmup):
        print(f"  warmup {index + 1}/{args.warmup}", flush=True)
        _run_once(
            stage,
            args.prompt,
            image,
            args.max_new_tokens,
            args.ignore_eos,
            args.seed,
            device,
        )

    results: list[RunResult] = []
    print("== timed runs ==")
    for index in range(args.runs):
        _reset_peak(device)
        result = _run_once(
            stage,
            args.prompt,
            image,
            args.max_new_tokens,
            args.ignore_eos,
            args.seed,
            device,
        )
        results.append(result)
        decode_s = result.phases.get("decode", 0.0)
        decode_rate = max(result.tokens - 1, 0) / decode_s if decode_s > 0 else 0.0
        print(
            f"  run {index + 1}/{args.runs}: "
            f"ttft={result.ttft_s * 1000:8.3f} ms "
            f"total={result.total_s * 1000:9.3f} ms "
            f"tokens={result.tokens:3d} "
            f"tok/s={result.tokens / result.total_s:7.2f} "
            f"decode_tok/s={decode_rate:7.2f} "
            f"peak_alloc={result.peak_alloc_mib:8.1f} MiB "
            f"peak_reserved={result.peak_reserved_mib:8.1f} MiB",
            flush=True,
        )

    if not results:
        print("no timed runs (--runs 0)")
        return 0

    print("== summary ==")
    _print_ms("ttft", [result.ttft_s for result in results])
    _print_ms("total", [result.total_s for result in results])
    _print_rate("tok/s", [result.tokens / result.total_s for result in results])
    _print_rate(
        "decode tok/s",
        [
            (
                max(result.tokens - 1, 0) / result.phases["decode"]
                if result.phases.get("decode", 0.0) > 0
                else 0.0
            )
            for result in results
        ],
    )
    print(
        f"  peak alloc/reserved median: "
        f"{statistics.median([r.peak_alloc_mib for r in results]):.1f} / "
        f"{statistics.median([r.peak_reserved_mib for r in results]):.1f} MiB"
    )
    phase_names = ("encode", "vision_connector", "prefill", "decode")
    for name in phase_names:
        median_ms = statistics.median([result.phases.get(name, 0.0) for result in results]) * 1000
        print(f"  phase {name:<16} median={median_ms:9.3f} ms")
    print("  note: lm_head is inside the prefill/decode forward; it is not split out.")
    print(f"  text: {results[-1].text!r}")

    if args.profile:
        print("== profile ==", flush=True)
        try:
            trace_path = _run_profile(
                stage,
                args.prompt,
                image,
                args.max_new_tokens,
                args.ignore_eos,
                args.seed,
                device,
                Path(args.trace_dir),
            )
        except Exception as exc:  # noqa: BLE001 - optional diagnostic phase
            print(f"  profile FAILED: {exc!r}")
            return 1
        print(f"  trace: {trace_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
