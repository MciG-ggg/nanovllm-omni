"""CPU-only contracts for ``tools/bench_smolvlm_profile.py``."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_tool():
    sys.path.insert(0, str(REPO / "tools"))
    spec = importlib.util.spec_from_file_location(
        "bench_smolvlm_profile", REPO / "tools" / "bench_smolvlm_profile.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_synthetic_image_matches_the_example_size(tmp_path):
    pytest.importorskip("PIL.Image")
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


def test_read_stat_csv_uses_cann_headers(tmp_path):
    tool = _load_tool()
    path = tmp_path / "op_statistic_0.csv"
    path.write_text(
        "OP Type,Core Type,Count,Total Time(us),Min Time(us),Avg Time(us),Max Time(us),Ratio(%)\n"
        "MatMul,AI_CORE,10,2000,100,200,300,66.7\n"
        "Softmax,AI_CORE,5,1000,100,200,300,33.3\n"
    )

    rows = tool._read_stat_csv(path, ("OP Type", "Op Name", "Name"))

    assert rows == [("MatMul", 10, 2.0), ("Softmax", 5, 1.0)]


def test_print_npu_stats_reads_both_cann_csvs(tmp_path, capsys):
    tool = _load_tool()
    (tmp_path / "op_statistic_0.csv").write_text(
        "OP Type,Core Type,Count,Total Time(us)\nMatMul,AI_CORE,10,2000\n"
    )
    (tmp_path / "api_statistic_0.csv").write_text(
        "API Name,Count,Total Time(us)\naclnnMatmul,10,3000\n"
    )
    prof = SimpleNamespace(
        prof_if=SimpleNamespace(prof_path=str(tmp_path)),
        key_averages=lambda: (_ for _ in ()).throw(AssertionError("must not be called")),
    )

    tool._print_npu_stats(prof)

    out = capsys.readouterr().out
    assert "totals: cpu=3.000 ms device=2.000 ms" in out
    assert "MatMul" in out
    assert "aclnnMatmul" in out
    assert "device event count: 10" in out


def test_count_trace_device_events(tmp_path):
    tool = _load_tool()
    path = tmp_path / "trace.json"
    path.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {"ph": "X", "cat": "kernel", "name": "a"},
                    {"ph": "X", "cat": "gpu_memcpy", "name": "b"},
                    {"ph": "X", "cat": "cpu_op", "name": "c"},
                ]
            }
        )
    )

    assert tool._count_trace_device_events(path) == 2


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
