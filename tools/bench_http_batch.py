"""Measure HTTP batching on the CUDA MiniMind-Omni adapter.

The default mode starts a server subprocess, posts n concurrent requests,
and prints one summary. ``--serve`` is that subprocess.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

PROMPT = "你好，请用一句话介绍你自己。"

# Bench-only deploy. The shipped yaml keeps max_num_seqs at 1; this file
# exists so the thinker can form the same 1/2/4/8 batches as the scheduler
# bench. It is written under /tmp and is not the deploy default.
_DEPLOY = """\
stages:
  - name: thinker
    max_num_batched_tokens: 512
    max_num_seqs: 8
    gpu_memory_utilization: 0.6
    default_sampling_params:
      temperature: 0.0
      top_p: 1.0
      repetition_penalty: 1.05
      max_tokens: 16
  - name: talker
    max_num_batched_tokens: 256
    max_num_seqs: 1
    gpu_memory_utilization: 0.2
    default_sampling_params:
      temperature: 0.2
      watchdog_limit: 192
  - name: code2wav
    max_num_batched_tokens: 64
    max_num_seqs: 1
    gpu_memory_utilization: 0.1
    default_sampling_params: {}
"""


def _p99(values: list[float]) -> float:
    """Linear interpolation at (n - 1) * 0.99, same definition as the scheduler bench."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * 0.99
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _install_scheduler_log() -> None:
    """Record the thinker batch the admission scheduler actually runs.

    Wrapping ``AdmissionScheduler.schedule`` (rather than the inner fork
    scheduler) reads the real waiting count after deferred waiters are
    restored, so a deferred step is not misreported as ``waiting=0``.
    """
    from nanovllm_omni.engine.admission import AdmissionScheduler

    orig = AdmissionScheduler.schedule

    def schedule(self):
        seqs = orig(self)
        inner = self._inner
        scheduled = sum(seq.num_scheduled_tokens for seq in seqs)
        n_prefill = sum(1 for seq in seqs if seq.is_prefill)
        print(
            f"sched batch_size={len(seqs)} waiting={len(inner.waiting)} "
            f"running={len(inner.running)} prefill={n_prefill} "
            f"decode={len(seqs) - n_prefill} "
            f"scheduled_tokens={scheduled}",
            flush=True,
        )
        return seqs

    AdmissionScheduler.schedule = schedule


def _serve(args: argparse.Namespace) -> None:
    import torch

    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    _install_scheduler_log()
    from nanovllm_omni import Omni, SamplingParams
    from nanovllm_omni.serving.openai_adapter import serve

    deploy_path = Path(args.deploy_path)
    deploy_path.write_text(_DEPLOY, encoding="utf-8")
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True
    ).strip()
    from nanovllm.layers.attention import _HAS_FLASH_ATTN

    flash_attn = _HAS_FLASH_ATTN
    print(
        f"bench_config commit={commit} torch={torch.__version__} cuda={torch.version.cuda} "
        f"gpu={torch.cuda.get_device_name(0)} flash_attn={flash_attn} "
        f"capture_bs=8 max_num_seqs=8 max_tokens=16 "
        f"ar_prefill_admission_min_batch={args.ar_prefill_admission_min_batch} "
        f"ar_prefill_admission_max_wait_ms={args.ar_prefill_admission_max_wait_ms} "
        f"ar_prefill_admission_min_running={args.ar_prefill_admission_min_running}",
        flush=True,
    )
    engine = Omni(
        args.model,
        device="cuda",
        mimi_model_id=args.mimi,
        extra={
            "deploy_config_path": str(deploy_path),
            "thinker_max_capture_bs": 8,
            "ar_prefill_admission_min_batch": args.ar_prefill_admission_min_batch,
            "ar_prefill_admission_max_wait_ms": args.ar_prefill_admission_max_wait_ms,
            "ar_prefill_admission_min_running": args.ar_prefill_admission_min_running,
        },
    )
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=16)
    serve((engine, sampling), args.host, args.port)


def _post(url: str, prompt: str) -> tuple[int, dict | None]:
    body = {
        "model": "minimind-o",
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=300) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def _wave(url: str, concurrency: int) -> list[tuple[float, int]]:
    """One burst of ``concurrency`` requests released together."""
    barrier = threading.Barrier(concurrency)
    results: list[tuple[float, int] | None] = [None] * concurrency

    def _one(index: int) -> None:
        barrier.wait()
        started = time.perf_counter()
        status, _body = _post(url, PROMPT)
        results[index] = ((time.perf_counter() - started) * 1000.0, status)

    threads = [threading.Thread(target=_one, args=(index,)) for index in range(concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return [item for item in results if item is not None]


def _read_new(log_path: Path, offset: int) -> tuple[str, int]:
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        handle.seek(offset)
        text = handle.read()
        return text, handle.tell()


def _parse_wave(text: str) -> dict:
    requests = []
    sched = []
    for line in text.splitlines():
        if line.startswith("request_latency_ms="):
            requests.append(dict(part.split("=", 1) for part in line.split()))
        elif line.startswith("sched "):
            sched.append(dict(part.split("=", 1) for part in line.split()[1:]))
    tokens = sum(int(row["scheduled_tokens"]) for row in sched)
    return {"requests": requests, "sched": sched, "tokens": tokens}


def _wait_ready(log_path: Path, proc: subprocess.Popen, timeout_s: float) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode} before listening")
        if "Omni adapter on" in log_path.read_text(encoding="utf-8", errors="replace"):
            return
        time.sleep(0.5)
    raise RuntimeError("server did not start listening")


def _client(args: argparse.Namespace) -> None:
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--serve",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--model",
        args.model,
        "--mimi",
        args.mimi,
        "--ar-prefill-admission-min-batch",
        str(args.ar_prefill_admission_min_batch),
        "--ar-prefill-admission-max-wait-ms",
        str(args.ar_prefill_admission_max_wait_ms),
        "--ar-prefill-admission-min-running",
        str(args.ar_prefill_admission_min_running),
        "--deploy-path",
        args.deploy_path,
    ]
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    with log_path.open("a", encoding="utf-8") as log:
        proc = subprocess.Popen(
            command,
            cwd=REPO,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        _wait_ready(log_path, proc, args.ready_timeout_s)
        url = f"http://{args.host}:{args.port}/v1/chat/completions"
        levels = [int(part) for part in args.levels.split(",") if part]
        summary = []
        for concurrency in levels:
            for _ in range(args.warmup):
                _wave(url, concurrency)
            e2e: list[float] = []
            walls: list[float] = []
            tokens: list[int] = []
            request_latencies: list[float] = []
            sched_batches: list[int] = []
            request_rows: list[dict] = []
            failures = 0
            for _ in range(args.runs):
                offset = log_path.stat().st_size
                started = time.perf_counter()
                wave = _wave(url, concurrency)
                wall = (time.perf_counter() - started) * 1000.0
                # The step line is flushed before the response is sent, but
                # the pipe can still deliver it a moment later.
                time.sleep(0.2)
                text, _end = _read_new(log_path, offset)
                parsed = _parse_wave(text)
                ok = [latency for latency, status in wave if status == 200]
                failures += len(wave) - len(ok)
                e2e.extend(ok)
                walls.append(wall)
                tokens.append(parsed["tokens"])
                request_latencies.extend(
                    float(row["request_latency_ms"]) for row in parsed["requests"]
                )
                sched_batches.extend(int(row["batch_size"]) for row in parsed["sched"])
                request_rows.extend(parsed["requests"])
            row = {
                "n": concurrency,
                "runs": args.runs,
                "failures": failures,
                "e2e_p50_ms": statistics.median(e2e) if e2e else None,
                "e2e_p99_ms": _p99(e2e) if e2e else None,
                "e2e_min_ms": min(e2e) if e2e else None,
                "e2e_max_ms": max(e2e) if e2e else None,
                "wall_p50_ms": statistics.median(walls) if walls else None,
                "wall_min_ms": min(walls) if walls else None,
                "wall_max_ms": max(walls) if walls else None,
                "tokens_per_wave": tokens,
                "request_latency_ms": request_latencies,
                "sched_batch_sizes": sched_batches,
                "http_requests": request_rows,
            }
            summary.append(row)
            print("level " + json.dumps(row), flush=True)
        print("summary " + json.dumps(summary), flush=True)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=30)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", default=os.path.expanduser("~/models/minimind-3o"))
    parser.add_argument("--mimi", default="kyutai/mimi")
    parser.add_argument("--levels", default="1,2,4,8")
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--ar-prefill-admission-min-batch", type=int, default=8)
    parser.add_argument("--ar-prefill-admission-max-wait-ms", type=float, default=8.0)
    parser.add_argument("--ar-prefill-admission-min-running", type=int, default=0)
    parser.add_argument("--deploy-path", default="/tmp/minimind-omni-http-bench.yaml")
    parser.add_argument(
        "--log",
        default=str(REPO / "docs/perf/cuda-http-batching-2026-12-12.txt"),
    )
    parser.add_argument("--ready-timeout-s", type=float, default=240.0)
    args = parser.parse_args(argv)
    if args.serve:
        _serve(args)
    else:
        _client(args)


if __name__ == "__main__":
    main()
