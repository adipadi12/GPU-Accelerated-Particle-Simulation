#!/usr/bin/env python3
"""Generate Flux's report figures from the checked-in measurements."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def read(directory, filename):
    with (directory / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def draw(ax, rows, metric, label, *, linestyle="-"):
    ordered = sorted(rows, key=lambda row: int(row["count"]))
    x = [int(row["count"]) for row in ordered]
    y = [float(row[metric]) for row in ordered]
    ax.plot(x, y, marker="o", markersize=4, linestyle=linestyle, label=label)


def count_axis(ax):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([10000, 100000, 500000, 1000000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: "1M" if n == 1e6 else f"{n / 1000:g}k"))
    ax.set_xlabel("Particles")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)


def save(fig, root, filename):
    fig.savefig(root / filename, dpi=150)
    plt.close(fig)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=project / "benchmarks")
    parser.add_argument("--output", type=Path, default=project / "docs" / "plots")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    baseline = read(args.input, "baseline.csv")
    resident = read(args.input, "layout-resident.csv")
    readback = read(args.input, "layout-readback.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    cpu = [row for row in baseline if row["backend"] == "cpu"]
    gpu = [row for row in baseline if row["backend"] == "aos"]
    draw(axes[0], cpu, "step_median_ms", "CPU step")
    draw(axes[0], gpu, "kernel_median_ms", "CUDA kernel")
    draw(axes[0], gpu, "total_median_ms", "CUDA step + readback", linestyle="--")
    axes[0].set(title="Packed AoS baseline", ylabel="Median latency (ms)")
    for name, label in (("aos", "Packed AoS"), ("aligned", "Aligned AoS"), ("soa", "SoA")):
        rows = [row for row in resident if row["backend"] == name and row["block"] == "256"]
        draw(axes[1], rows, "kernel_median_ms", label)
    axes[1].set(title="Device-resident layouts, 256 threads")
    for ax in axes:
        count_axis(ax)
    save(fig, args.output, "simulation.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for ax, data, metric, title in (
        (axes[0], resident, "kernel_median_ms", "Device-resident kernel"),
        (axes[1], readback, "total_median_ms", "Step and host-format readback"),
    ):
        for name, label in (("aos", "Packed AoS"), ("aligned", "Aligned AoS"), ("soa", "SoA")):
            rows = [row for row in data if row["backend"] == name and row["count"] == "1000000"]
            ax.plot([int(r["block"]) for r in rows], [float(r[metric]) for r in rows], "o-", label=label)
        ax.set(title=title, xlabel="Threads per block", xticks=[64, 128, 256, 512])
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Median latency (ms)")
    fig.suptitle("One million independent particles")
    save(fig, args.output, "block-size.png")

    fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
    for filename, label in (
        ("grid-indexed-gpu.csv", "CUDA indexed positions"),
        ("grid-contiguous-gpu.csv", "CUDA contiguous positions"),
    ):
        draw(ax, read(args.input, filename), "step_median_ms", label)
    cpu_grid = [row for row in read(args.input, "grid.csv") if row["backend"] == "cpu-grid"]
    draw(ax, cpu_grid, "step_median_ms", "CPU grid")
    ax.set(title="Bounded-radius interactions", ylabel="Median step latency (ms)")
    count_axis(ax)
    save(fig, args.output, "grid.png")

    rendering = read(args.input, "render.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for name, label in (("cpu", "CPU"), ("staged", "CUDA host staging"),
                        ("interop", "CUDA–GL interop"), ("fused", "Fused interop")):
        rows = [row for row in rendering if row["mode"] == name]
        draw(axes[0], rows, "frame_median_ms", label)
        draw(axes[1], rows, "draw_median_ms", label)
    axes[0].set(title="Step, present, and completed draw", ylabel="Median latency (ms)")
    axes[1].set(title="OpenGL timer query")
    for ax in axes:
        count_axis(ax)
    save(fig, args.output, "render.png")


if __name__ == "__main__":
    main()
