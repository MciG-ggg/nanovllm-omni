#!/usr/bin/env python3
"""Ascend 910B environment self-check (read-only).

Prints one line per check and a final verdict:
  GO                 target stack is usable as-is
  GO-WITH-FALLBACK   usable after the printed command / known caveat
  NO-GO              a critical check failed

Exit code: GO=0, GO-WITH-FALLBACK=2, NO-GO=1.
The probe never installs or changes anything.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

TARGET_TORCH = "2.11.0"
TARGET_TORCH_NPU = "2.11.0.post3"
TARGET_PYTHON = (3, 12)
# torch_npu package version -> the CANN major.minor it is built against.
NPU_BY_CANN = {"9.2": "2.11.0.post3", "9.1": "2.11.0.post2"}
MIN_DISK_GB = 20.0

RESULTS: list[tuple[str, str, str, str]] = []


def record(status: str, item: str, actual: str, expected: str) -> None:
    RESULTS.append((status, item, actual, expected))
    print(f"[{status}] {item}: actual={actual} expected={expected}", flush=True)


def _run(cmd: list[str], timeout: float = 8.0) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def check_python() -> None:
    version = ".".join(str(part) for part in sys.version_info[:3])
    if sys.version_info[:2] == TARGET_PYTHON:
        record("PASS", "python", version, "3.12")
    elif sys.version_info[:2] > TARGET_PYTHON:
        record("WARN", "python", version, "3.12 (nano-vllm fork requires <3.13)")
    else:
        record("FAIL", "python", version, ">=3.12")
    status = "PASS" if platform.system() == "Linux" else "WARN"
    record(status, "platform", f"{platform.system()} {platform.machine()}", "Linux")


def check_torch() -> tuple[object | None, object | None]:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - diagnostic probe
        record("FAIL", "torch import", repr(exc), "torch 2.11.0")
        return None, None
    torch_base = re.match(r"(\d+\.\d+\.\d+)", getattr(torch, "__version__", ""))
    status = "PASS" if torch_base and torch_base.group(1) == TARGET_TORCH else "WARN"
    record(status, "torch", torch.__version__, TARGET_TORCH)
    try:
        import torch_npu
    except Exception as exc:  # noqa: BLE001 - diagnostic probe
        record("FAIL", "torch_npu import", repr(exc), TARGET_TORCH_NPU)
        return torch, None
    record("PASS", "torch_npu", getattr(torch_npu, "__version__", "unknown"), TARGET_TORCH_NPU)
    try:
        available = bool(torch.npu.is_available())
    except Exception as exc:  # noqa: BLE001 - diagnostic probe
        record("FAIL", "torch.npu.is_available", repr(exc), "True")
    else:
        record("PASS" if available else "FAIL", "torch.npu.is_available", str(available), "True")
    return torch, torch_npu


def check_pairing(torch, torch_npu) -> None:
    if torch is None or torch_npu is None:
        record(
            "UNKNOWN",
            "torch/torch_npu pairing",
            "missing import",
            "2.11.0 <-> 2.11.0.post3/post2",
        )
        return
    torch_version = getattr(torch, "__version__", "")
    npu_version = getattr(torch_npu, "__version__", "")
    match = re.match(r"(\d+\.\d+\.\d+)", torch_version)
    torch_base = match.group(1) if match else torch_version
    npu_base = npu_version.split("+")[0]
    if torch_base == TARGET_TORCH and npu_base in NPU_BY_CANN.values():
        record("PASS", "pairing", f"{torch_base} <-> {npu_base}", "2.11.0 <-> 2.11.0.post3")
    else:
        record(
            "FAIL",
            "pairing",
            f"{torch_base} <-> {npu_version}",
            "2.11.0 <-> 2.11.0.post3",
        )
        record(
            "UNKNOWN",
            "pairing fix",
            f"pip install torch=={TARGET_TORCH} torch_npu=={TARGET_TORCH_NPU}",
            "run after confirming CANN 9.2.0",
        )


def _cann_candidates() -> list[Path]:
    candidates: list[Path] = []
    for env in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH"):
        value = os.environ.get(env)
        if value:
            candidates.append(Path(value))
    candidates.extend(
        [
            Path("/usr/local/Ascend/ascend-toolkit/latest"),
            Path("/usr/local/Ascend/latest"),
            Path("/usr/local/Ascend/ascend-toolkit"),
        ]
    )
    return candidates


def check_cann(torch_npu) -> str | None:
    for home in _cann_candidates():
        version_file = home / "version.cfg"
        if not version_file.is_file():
            continue
        try:
            text = version_file.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            record("UNKNOWN", "cann", f"{version_file}: {exc}", "readable version.cfg")
            continue
        match = re.search(r"(?im)^\s*version\s*[=:]\s*([^\s]+)", text)
        if not match:
            record("UNKNOWN", "cann", f"no version line in {version_file}", "9.2.0 or 9.1.X")
            continue
        version = match.group(1)
        status = "PASS" if version.startswith(("9.1", "9.2")) else "WARN"
        record(status, "cann", f"{version} ({version_file})", "9.2.0 or 9.1.X")
        expected_prefix = None
        if torch_npu is not None:
            npu_version = getattr(torch_npu, "__version__", "").split("+")[0]
            for cann_prefix, npu_package in NPU_BY_CANN.items():
                if npu_version == npu_package:
                    expected_prefix = cann_prefix
        if expected_prefix and not version.startswith(expected_prefix):
            record(
                "WARN",
                "cann/torch_npu pairing",
                f"CANN {version} with torch_npu {getattr(torch_npu, '__version__', '?')}",
                f"CANN {expected_prefix}.X",
            )
        return version
    record("UNKNOWN", "cann", "version.cfg not found", "ASCEND_HOME_PATH or /usr/local/Ascend")
    return None


def check_devices(torch) -> int:
    if shutil.which("npu-smi") is None:
        record("UNKNOWN", "npu-smi", "not found", "npu-smi info")
    else:
        result = _run(["npu-smi", "info"], timeout=10)
        if result is None or result.returncode != 0:
            detail = "timeout" if result is None else f"exit={result.returncode}"
            record("FAIL", "npu-smi", detail, "npu-smi info succeeds")
        else:
            text = result.stdout
            card_ids: set[int] = set()
            for line in text.splitlines():
                match = re.match(r"^\s*\|\s*(\d+)\s+(\S+)", line)
                if match and match.group(2) != "|":
                    card_ids.add(int(match.group(1)))
            has_910b = "910B" in text
            record(
                "PASS" if card_ids else "FAIL",
                "npu-smi",
                f"{len(card_ids)} card(s), 910B={'yes' if has_910b else 'no'}",
                "at least one 910B",
            )
            if not has_910b:
                record("WARN", "npu model", "910B not found in npu-smi output", "910B")
            for line in text.splitlines()[:12]:
                print(f"    | {line}", flush=True)
    if torch is None:
        return 0
    try:
        count = int(torch.npu.device_count())
    except Exception as exc:  # noqa: BLE001 - diagnostic probe
        record("UNKNOWN", "torch.npu.device_count", repr(exc), ">=1")
        return 0
    record("PASS" if count >= 1 else "FAIL", "torch.npu.device_count", str(count), ">=1")
    return count


def check_real_op(torch, count: int) -> bool:
    if torch is None or count < 1:
        record("UNKNOWN", "npu real op", "no device", "add + matmul")
        return False
    try:
        start = time.perf_counter()
        a = torch.tensor([1.0, 2.0], device="npu")
        b = torch.tensor([3.0, 4.0], device="npu")
        c = a + b
        torch.npu.synchronize()
        add_ms = (time.perf_counter() - start) * 1000.0
        ok_add = bool(torch.equal(c.cpu(), torch.tensor([4.0, 6.0])))

        start = time.perf_counter()
        m1 = torch.randn(16, 16, device="npu")
        m2 = torch.randn(16, 16, device="npu")
        product = m1 @ m2
        torch.npu.synchronize()
        matmul_ms = (time.perf_counter() - start) * 1000.0
        reference = m1.cpu() @ m2.cpu()
        ok_matmul = bool(torch.allclose(product.cpu(), reference, atol=1e-4, rtol=1e-4))
    except Exception as exc:  # noqa: BLE001 - diagnostic probe
        record("FAIL", "npu real op", repr(exc), "add + matmul on NPU")
        return False
    record(
        "PASS" if ok_add and ok_matmul else "FAIL",
        "npu real op",
        f"add_ok={ok_add} matmul_ok={ok_matmul} add_ms={add_ms:.2f} matmul_ms={matmul_ms:.2f}",
        "both correct",
    )
    return ok_add and ok_matmul


def check_multicard(torch, count: int) -> None:
    if torch is None or count < 2:
        record("UNKNOWN", "multi-card", f"devices={count}", ">=2 to test")
        return
    for index in (0, 1):
        try:
            torch.npu.set_device(index)
            value = (torch.ones(4, device="npu") * (index + 1)).sum().item()
            torch.npu.synchronize()
        except Exception as exc:  # noqa: BLE001 - diagnostic probe
            record("FAIL", f"multi-card device {index}", repr(exc), "ones().sum()")
            continue
        record("PASS", f"multi-card device {index}", f"sum={value:g}", f"{index + 1}")
    with contextlib.suppress(Exception):
        torch.npu.set_device(0)
    hccl = sorted(name for name in os.environ if name.startswith("HCCL_"))
    record(
        "UNKNOWN" if not hccl else "PASS",
        "HCCL env",
        ", ".join(hccl) if hccl else "none",
        "set only if the workload needs multi-process collectives",
    )


def check_deps() -> None:
    required = (
        "transformers",
        "numpy",
        "safetensors",
        "xxhash",
        "yaml",
        "tqdm",
        "huggingface_hub",
    )
    missing = [name for name in required if not _has_module(name)]
    record(
        "PASS" if not missing else "FAIL",
        "python deps",
        "all present" if not missing else "missing " + ", ".join(missing),
        ", ".join(required),
    )
    record("UNKNOWN", "flash_attn", "not applicable on NPU", "not required on Ascend")


def check_disk() -> bool:
    ok = True
    for label, path in (("/", "/"), ("home", os.path.expanduser("~"))):
        try:
            free_gb = shutil.disk_usage(path).free / 2**30
        except OSError as exc:
            record("UNKNOWN", f"disk {label}", repr(exc), f">={MIN_DISK_GB} GB")
            ok = False
            continue
        status = "PASS" if free_gb >= MIN_DISK_GB else "WARN"
        ok = ok and status == "PASS"
        record(status, f"disk {label}", f"{free_gb:.1f} GB free", f">={MIN_DISK_GB} GB")
    return ok


def check_network() -> None:
    if _has_module("pip"):
        command = [sys.executable, "-m", "pip", "index", "versions", "torch"]
    elif (pip_bin := shutil.which("pip")) is not None:
        command = [pip_bin, "index", "versions", "torch"]
    else:
        record("UNKNOWN", "pip network", "pip not found", "pip index versions torch")
        return
    # Offline Ascend boxes must not stall the probe; 8 s is enough to tell
    # "no network" from "slow index". Offline is reported as UNKNOWN.
    result = _run(command, timeout=8)
    if result is None:
        record(
            "UNKNOWN", "pip network", "timeout (>8s); offline is normal", "pip index versions torch"
        )
    elif result.returncode == 0:
        record("PASS", "pip network", "pip index reachable", "pip install torch==2.11.0")
    else:
        detail = (result.stderr or result.stdout or "").strip()
        last = detail.splitlines()[-1][:120] if detail else f"exit={result.returncode}"
        record(
            "UNKNOWN",
            "pip network",
            f"exit={result.returncode}: {last}",
            "pip index versions torch",
        )


def verdict(
    torch, torch_npu, cann_version: str | None, devices: int, real_ok: bool
) -> tuple[str, str]:
    failures = [item for status, item, _, _ in RESULTS if status == "FAIL"]
    warns = [item for status, item, _, _ in RESULTS if status == "WARN"]
    if "python" in failures:
        return (
            "NO-GO",
            "install Python 3.12 (nano-vllm fork requires >=3.10,<3.13), or use the standalone subset",
        )
    cann_prefix = (cann_version or "")[:3]
    if {"torch import", "torch_npu import", "pairing"} & set(failures):
        if cann_prefix in NPU_BY_CANN:
            return (
                "GO-WITH-FALLBACK",
                f"pip install torch=={TARGET_TORCH} torch_npu=={NPU_BY_CANN[cann_prefix]}",
            )
        return "NO-GO", "install CANN 9.2.0 + torch 2.11.0 + torch_npu 2.11.0.post3"
    if not real_ok or devices < 1:
        return "NO-GO", "check driver/firmware with npu-smi info, then rerun this probe"
    if warns:
        npu_version = getattr(torch_npu, "__version__", "").split("+")[0]
        if cann_prefix == "9.1" and npu_version == TARGET_TORCH_NPU:
            return "GO-WITH-FALLBACK", "CANN 9.1.X: pip install torch_npu==2.11.0.post2"
        return "GO-WITH-FALLBACK", "confirm CANN matches torch_npu before running the suite"
    if torch_npu is None:
        return "NO-GO", f"pip install torch=={TARGET_TORCH} torch_npu=={TARGET_TORCH_NPU}"
    return "GO", "run tests/test_ascend_multiseq.py and the 910B probe"


def main() -> int:
    print(f"ascend env probe | {platform.platform()} | python {sys.version.split()[0]}", flush=True)
    check_python()
    torch, torch_npu = check_torch()
    check_pairing(torch, torch_npu)
    cann_version = check_cann(torch_npu)
    devices = check_devices(torch)
    real_ok = check_real_op(torch, devices)
    check_multicard(torch, devices)
    check_deps()
    check_disk()
    check_network()

    result, next_step = verdict(torch, torch_npu, cann_version, devices, real_ok)
    print(flush=True)
    print(f"VERDICT: {result}", flush=True)
    print(f"NEXT: {next_step}", flush=True)
    return 0 if result == "GO" else (2 if result == "GO-WITH-FALLBACK" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
