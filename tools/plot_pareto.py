#!/usr/bin/env python3
"""Draw the CUDA concurrency Pareto from the c55de6f retest.

The series below are copied from that run. This script does not read the
bench log and does not remeasure. matplotlib is not a package dependency.
"""

from __future__ import annotations

import os

# commit c55de6f, submodule c19ec99, runs=7, warmup=1.
# Source log: /tmp/stage3-wrap/pareto-c55de6f.log at that commit.
# Editing the bench does not update these tuples; edit them by hand.
# tok/s and TTFT are pooled the same way as tools/bench_cuda_scheduler.py.
# TPOT here is the steady gap: each request's last gap is omitted because
# step() runs recapture_bridge_minimind before it returns.
CONCURRENCY = (1, 2, 4, 8)
SERIES = {
    1: {
        "tok_s": (202.80, 120.42, 203.72, 321.52),
        "ttft_p50": (10.50, 13.65, 15.68, 20.29),
        "ttft_p99": (14.79, 22.10, 21.73, 22.75),
        "tpot_p50": (3.54, 14.50, 16.05, 18.20),
        "tpot_p99": (4.74, 24.06, 32.49, 38.11),
    },
    8: {
        "tok_s": (205.29, 270.93, 335.53, 378.57),
        "ttft_p50": (11.41, 11.99, 16.21, 32.81),
        "ttft_p99": (13.83, 23.64, 28.65, 36.10),
        "tpot_p50": (3.66, 5.19, 8.00, 13.38),
        "tpot_p99": (5.41, 7.86, 11.51, 19.11),
    },
}


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "docs", "perf", "cuda-pareto-2026-12-12.svg")
    colors = {1: "#4c78a8", 8: "#f58518"}
    figure, axes = plt.subplots(1, 3, figsize=(11.2, 4.6))

    for cap, series in SERIES.items():
        axes[0].plot(
            CONCURRENCY,
            series["tok_s"],
            marker="o",
            color=colors[cap],
            label=f"cap={cap} p50",
        )
        axes[1].plot(
            CONCURRENCY,
            series["ttft_p50"],
            marker="o",
            color=colors[cap],
            label=f"cap={cap} p50",
        )
        axes[1].plot(
            CONCURRENCY,
            series["ttft_p99"],
            marker="o",
            linestyle="--",
            color=colors[cap],
            label=f"cap={cap} p99",
        )
        axes[2].plot(
            CONCURRENCY,
            series["tpot_p50"],
            marker="o",
            color=colors[cap],
            label=f"cap={cap} p50",
        )
        axes[2].plot(
            CONCURRENCY,
            series["tpot_p99"],
            marker="o",
            linestyle="--",
            color=colors[cap],
            label=f"cap={cap} p99",
        )

    axes[0].set_ylabel("aggregate tok/s")
    axes[1].set_ylabel("TTFT (ms)")
    axes[2].set_ylabel("steady TPOT (ms)")
    for axis in axes:
        axis.set_xlabel("concurrency n")
        axis.set_xticks(CONCURRENCY)
        axis.grid(True, linewidth=0.4, alpha=0.6)
        axis.legend(fontsize=8)
    figure.suptitle("CUDA thinker concurrency, commit c55de6f, runs=7")
    figure.text(
        0.01,
        0.01,
        "cap=1 and cap=8 are bench switches and need max_num_seqs > 1. "
        "Factory yaml sets max_num_seqs = 1 on all three stages.\n"
        "TTFT and TPOT are measured on this workload "
        "(one 27-token prompt, max_tokens=16, greedy) and are not extrapolated.\n"
        "Plotted TPOT drops each request's last gap. That gap includes "
        "recapture_bridge_minimind inside step(). submodule c19ec99, warmup=1.",
        fontsize=7.5,
        va="bottom",
    )
    figure.tight_layout(rect=(0, 0.16, 1, 0.94))
    figure.savefig(out, format="svg")
    print(out)


if __name__ == "__main__":
    main()
