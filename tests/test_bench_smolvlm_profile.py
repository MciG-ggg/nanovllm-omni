"""CPU-only contracts for ``tools/bench_smolvlm_profile.py``."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "bench_smolvlm_profile", REPO / "tools" / "bench_smolvlm_profile.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_synthetic_image_matches_the_example_size(tmp_path):
    from PIL import Image

    tool = _load_tool()
    path = tool._make_synthetic_image(tmp_path / "image.png")

    with Image.open(path) as image:
        assert image.size == (224, 224)


def test_stats_return_min_median_max():
    assert _load_tool()._stats([3.0, 1.0, 2.0]) == (1.0, 2.0, 3.0)


def test_top_ops_uses_device_time_and_skips_cpu_only_events():
    tool = _load_tool()
    events = [
        SimpleNamespace(
            key="a", count=2, self_device_time_total=3000.0, self_cpu_time_total=1000.0
        ),
        SimpleNamespace(key="b", count=1, self_npu_time_total=5000.0, self_cpu_time_total=2000.0),
        SimpleNamespace(key="c", count=1, self_cpu_time_total=9000.0),
    ]
    prof = SimpleNamespace(key_averages=lambda: events)

    rows = tool._top_ops(prof)

    assert [row[0] for row in rows] == ["b", "a"]
    assert rows[0][2] == 5.0


def test_profile_totals_split_out_one_time_events():
    tool = _load_tool()
    events = [
        SimpleNamespace(
            key="Lazy Function Loading",
            self_device_time_total=1000.0,
            self_cpu_time_total=100.0,
        ),
        SimpleNamespace(key="dynamo::compile", self_cpu_time_total=500.0),
        SimpleNamespace(key="aten::mm", self_device_time_total=2000.0, self_cpu_time_total=300.0),
    ]

    totals = tool._profile_totals(SimpleNamespace(key_averages=lambda: events))

    assert totals == pytest.approx(
        {
            "cpu_ms": 0.9,
            "device_ms": 3.0,
            "one_time_cpu_ms": 0.6,
            "one_time_device_ms": 1.0,
        }
    )


def test_top_cpu_ops_sorts_by_cpu_time():
    tool = _load_tool()
    events = [
        SimpleNamespace(
            key="a", count=1, self_cpu_time_total=3000.0, self_device_time_total=1000.0
        ),
        SimpleNamespace(key="b", count=2, self_cpu_time_total=5000.0),
    ]

    rows = tool._top_cpu_ops(SimpleNamespace(key_averages=lambda: events))

    assert [row[0] for row in rows] == ["b", "a"]
    assert rows[0][2] == 5.0


def test_cli_exposes_the_required_flags():
    result = subprocess.run(
        [sys.executable, "tools/bench_smolvlm_profile.py", "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )

    for flag in (
        "--model",
        "--device",
        "--prompt",
        "--image",
        "--no-image",
        "--max-new-tokens",
        "--runs",
        "--warmup",
        "--profile",
        "--trace-dir",
    ):
        assert flag in result.stdout
