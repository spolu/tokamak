"""Rebuild the public coverage and error figure from summary tables, not raw fields."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK = "#173037"
GOOD = "#006E68"
BAD = "#AD4A08"
GRAY = "#506870"
ORDER = (("00194", "cold"), ("00222", "cold"), ("00194", "radial"), ("00222", "radial"))
LABELS = ["NT · cold", "PT · cold", "NT · measured slopes", "PT · measured slopes"]
METRICS = ("ne", "Te", "Ti", "exb_turb", "Qe", "Qi")


def rows(folder, name, key):
    with (folder / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if (r["run"], r["arm"]) == key]


def draw(folder, target):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": GRAY,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(11.4, 7.8))
    fig.subplots_adjust(left=0.247, right=0.954, top=0.81, bottom=0.139, hspace=0.67)
    fig.text(0.046, 0.935, "Four-moment shaping pilot", weight="bold", size=21)
    fig.text(
        0.046,
        0.883,
        "All four trajectories stopped before 19 µs. The earliest target window starts at 870 µs.",
        size=12,
    )
    ax = axes[0]
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8e7")
    ax.set_xlim(-0.15, 20.2)
    ax.set_xticks(np.arange(0, 21, 2))
    ax.set_xlabel("Simulation time (µs)", labelpad=5)
    ax.set_ylim(3.55, -0.55)
    ax.set_yticks(range(4), LABELS)
    ax.tick_params(length=0, pad=10)
    ax.legend(
        handles=[
            Line2D([], [], lw=3, color=GOOD, label="Screen passed"),
            Line2D([], [], lw=3, color=BAD, label="Flagged"),
            Line2D([], [], ls="", color=INK, marker="o", mfc="white", label="Matched snapshot"),
            Line2D([], [], ls="", color=BAD, marker="X", label="Numerical stop"),
        ],
        ncol=4,
        frameon=False,
        bbox_to_anchor=(-0.01, 1.015),
        loc="lower left",
        borderaxespad=0,
        columnspacing=1.5,
        handlelength=1.7,
        fontsize=10,
    )
    data = []
    times = []
    for i, key in enumerate(ORDER):
        (run,) = rows(folder, "runs", key)
        trace = rows(folder, "trace", key)
        assert run["status"] == "stopped" and trace[-1]["physical"] == "0"
        a, b = float(run["start_us"]), float(run["last_us"])
        boundary = float(run["first_new_trace_us"]) if int(run["prior_physical"]) else a
        ax.plot([a, boundary], [i, i], color=GOOD, lw=3.5)
        ax.plot([boundary, b], [i, i], color=BAD, lw=3.5)
        for t in trace:
            ax.plot(
                1e6 * float(t["time_s"]),
                i,
                "o",
                ms=6.5,
                color=GOOD if int(t["physical"]) else BAD,
                mew=1.5,
                mfc="white",
            )
        ax.plot(b, i, "X", color=BAD, ms=9)
        ax.text(b + 0.29, i, f"{b:.2f}", va="center", size=10, weight="bold")
        frame = run["last_frame"]
        err = {
            r["metric"]: float(r["relative_l1"]) * 100
            for r in rows(folder, "errors", key)
            if r["kind"] == "snapshot" and r["last"] == frame and r["support"] == "34"
        }
        times.append(f"{float(run['last_saved_us']):.1f} µs")
        data.append([err[m] for m in METRICS])
    fig.text(
        0.046, 0.445, "Radial error at the last matched snapshots · all flagged", size=14, weight="bold"
    )
    ax = axes[1]
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(-1.5, 5.5)
    ax.set_yticks(range(4), LABELS)
    ax.set_xticks(range(-1, 6), ["Time", "nₑ", "Tₑ", "Tᵢ", "Γ", "Qₑ", "Qᵢ"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    for i, vals in enumerate(data):
        ax.text(-1, i, times[i], color=GRAY, ha="center", va="center")
        for j, value in enumerate(vals):
            tint = plt.get_cmap("Oranges")(0.035 + 0.59 * min(value / 125, 1))
            ax.add_patch(plt.Rectangle((j - 0.49, i - 0.48), 0.98, 0.96, facecolor=tint))
            ax.text(
                j,
                i,
                f"{value:.2f}%" if value < 10 else f"{value:.1f}%",
                color=INK,
                ha="center",
                va="center",
                size=11,
                weight="bold",
            )
    ax.axvline(2.5, color="white", lw=4)
    fig.text(
        0.046,
        0.066,
        "Relative L1 across 34 interior radii. Fluxes are instantaneous binormal covariances, not 200 µs means.",
        size=10,
    )
    fig.text(
        0.046,
        0.036,
        "The lines start at the verified continuation states. PT with measured slopes was already flagged.",
        size=10,
        color=GRAY,
    )
    fig.savefig(target, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    draw(*map(Path, sys.argv[1:]))
