"""Profiler aggregation shared by ``bench_smolvlm_profile.py``.

CUDA uses ``torch.profiler``'s ``key_averages``. The torch_npu profiler
has no equivalent, so its CANN ``op_statistic.csv`` / ``api_statistic.csv``
are read instead. Both paths produce the same rows so the two machines
can be compared.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def top_ops(prof: Any, limit: int = 20) -> list[tuple[str, int, float, float]]:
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


def top_cpu_ops(prof: Any, limit: int = 15) -> list[tuple[str, int, float, float]]:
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


def profile_totals(prof: Any) -> dict[str, float]:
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


def count_trace_device_events(path: Path) -> int:
    data = json.loads(path.read_text())
    events = data.get("traceEvents", data)
    device_cats = {"kernel", "gpu_memcpy", "gpu_memset", "Kernel", "Memcpy", "Memset"}
    return sum(1 for event in events if event.get("ph") == "X" and event.get("cat") in device_cats)


def find_stat_csv(root: Path, stem: str) -> Path | None:
    matches = sorted(root.rglob(f"{stem}*.csv"))
    return matches[0] if matches else None


def read_stat_csv(
    path: Path,
    name_keys: tuple[str, ...],
    time_keys: tuple[str, ...] = ("Total Time",),
    count_keys: tuple[str, ...] = ("Count",),
) -> list[tuple[str, int, float]]:
    """Read a CANN ``*_statistic.csv`` into (name, count, total_ms) rows."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []

        def pick(keys: tuple[str, ...]) -> str | None:
            for header in headers:
                if any(key.lower() in header.lower() for key in keys):
                    return header
            return None

        name_col = pick(name_keys)
        time_col = pick(time_keys)
        count_col = pick(count_keys)
        if name_col is None or time_col is None:
            return []
        rows = []
        for row in reader:
            try:
                total_us = float(str(row.get(time_col, "0")).replace(",", "") or 0)
                count = int(float(str(row.get(count_col or "", "0")).replace(",", "") or 0))
            except ValueError:
                continue
            rows.append((str(row.get(name_col, "")), count, total_us / 1000.0))
        return rows


def print_npu_stats(prof: Any) -> None:
    """NPU profiler has no ``key_averages``; use the CANN statistic CSVs."""
    raw_root = getattr(prof.prof_if, "prof_path", "") or ""
    root = Path(raw_root) if raw_root else None
    op_csv = find_stat_csv(root, "op_statistic") if root else None
    api_csv = find_stat_csv(root, "api_statistic") if root else None
    if op_csv is None and api_csv is None:
        print(
            "  NPU profiler: no op_statistic/api_statistic CSV under "
            f"{root if root is not None else '(unknown)'}"
        )
        print("  NPU profiler has no key_averages(); inspect the exported chrome trace instead.")
        return
    device_rows = (
        sorted(
            read_stat_csv(op_csv, ("OP Type", "Op Name", "Name")),
            key=lambda row: row[2],
            reverse=True,
        )
        if op_csv
        else []
    )
    cpu_rows = (
        sorted(
            read_stat_csv(api_csv, ("API Name", "API", "Name")),
            key=lambda row: row[2],
            reverse=True,
        )
        if api_csv
        else []
    )
    device_ms = sum(row[2] for row in device_rows)
    cpu_ms = sum(row[2] for row in cpu_rows)
    print(
        f"  totals: cpu={cpu_ms:.3f} ms device={device_ms:.3f} ms "
        f"one_time_cpu=0.000 ms one_time_device=0.000 ms"
    )
    ratio = cpu_ms / device_ms if device_ms > 0 else float("inf")
    print(
        f"  adjusted: cpu={cpu_ms:.3f} ms device={device_ms:.3f} ms "
        f"cpu/device={ratio:.3f} (overlapping totals; trend only)"
    )
    print(f"  npu op_statistic: {op_csv}")
    print(f"  npu api_statistic: {api_csv}")
    print(f"  device event count: {sum(row[1] for row in device_rows)}")
    print("  top ops by self device time:")
    for name, count, ms in device_rows[:20]:
        print(f"    {ms:10.3f} ms  x{count:<6} {name}")
    print("  top ops by self CPU time:")
    for name, count, ms in cpu_rows[:15]:
        print(f"    {ms:10.3f} ms  x{count:<6} {name}")
