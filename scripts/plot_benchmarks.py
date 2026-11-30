"""Generate the project report figures from saved benchmark results."""

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def chart(title, grid_axis):
    """Create a benchmark figure and axes with the specified grid direction."""
    figure, axes = plt.subplots(figsize=(7.5, 3.65), layout="constrained")
    axes.set_title(title, loc="left", fontweight="bold", pad=14)
    axes.spines[["top", "right"]].set_visible(False)
    axes.set_axisbelow(True)
    axes.grid(axis=grid_axis, color="#dce3e9")
    return figure, axes


def main():
    """Generate the benchmark charts."""
    benchmark = Path(__file__).resolve().parents[1] / "docs" / "benchmark"
    output = benchmark / "figures"
    output.mkdir(exist_ok=True)

    times = []
    for mode in ("scalar", "simd", "multicore"):
        log = (benchmark / f"{mode}.md").read_text(encoding="utf-8")
        match = re.search(r"query_median_ms=([\d.]+)", log)
        if match is None:
            raise ValueError(f"Missing query_median_ms in {mode}.md")
        times.append(float(match[1]))

    with (benchmark / "synthetic" / "synthetic_results.csv").open(
        encoding="utf-8", newline=""
    ) as source:
        sweep = sorted(
            (int(row["threads_used"]), float(row["query_median_ms"]))
            for row in csv.DictReader(source)
            if "workers" in row["sweeps"].split(",")
        )
    if [workers for workers, _ in sweep] != [1, 2, 4, 8]:
        raise ValueError("Expected worker sweep results for 1, 2, 4, and 8 workers")
    workers, worker_times = zip(*sweep)

    figure, axes = chart("Full-corpus search | 42,207 movies", "x")
    bars = axes.barh(
        ["Scalar", "SIMD", "Multicore (4 workers)"],
        times,
        color=["#65758a", "#35669b", "#097a72"],
        height=0.55,
    )
    axes.invert_yaxis()
    axes.set_xlim(0, 18)
    axes.bar_label(bars, labels=[f"{value:.2f} ms" for value in times], padding=6)
    axes.set_xlabel("Median query time (ms, lower is better)")
    figure.savefig(output / "full-corpus-query-time.png", dpi=180)
    plt.close(figure)

    figure, axes = chart("Multicore scaling | 40,000 candidates, 384 dimensions, K=10", "y")
    axes.plot(workers, worker_times, color="#097a72", marker="o", linewidth=2)
    axes.set(
        xticks=workers,
        ylim=(0, 5),
        xlim=(0.55, 8.6),
        xlabel="Workers used",
        ylabel="Median query time (ms)",
    )
    for count, value in sweep:
        axes.annotate(
            f"{value:.2f}", (count, value), xytext=(0, 9),
            textcoords="offset points", ha="center", fontsize=9,
        )
    figure.savefig(output / "query-time-by-worker-count.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
