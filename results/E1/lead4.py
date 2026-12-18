"""Draw +8 µs checkpoint curves: uv run --no-project --with matplotlib==3.11.2 results/E1/lead4.py"""

import csv
import itertools
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#14283d", "#52667b", "#dde6ed"
WARM, DIRECT = "#075f9d", "#c74a10"


def load(path):
    with path.open() as f:
        data = list(csv.DictReader(f))
    groups = {}
    for scope in ("monitor", "full"):
        for stage in ("h1", "warm", "scratch"):
            rows = [r for r in data if r["stage"] == stage and r["scope"] == scope]
            h1 = stage == "h1"
            if scope == "monitor":
                steps = list(range(500, 25001, 500) if h1 else range(0, 3126, 125))
                if any(
                    int(r["train_windows"]) != 512 or int(r["valid_windows"]) != 256 for r in rows
                ):
                    raise ValueError("Wrong fixed windows")
            else:
                steps = [1000, 5000, 10000, 15000, 20000, 25000] if h1 else [625, 1875, 3125]
                if any(int(r["valid_windows"]) != 12480 or r["train_lead4"] for r in rows):
                    raise ValueError("Wrong full windows")
            if [int(r["step"]) for r in rows] != steps:
                raise ValueError(f"Incomplete checkpoints: {stage}, {scope}")
            for i, row in zip(steps, rows, strict=True):
                expected = (4 if h1 else 32) * i + (100000 if stage == "warm" else 0)
                if int(row["frames"]) != expected:
                    raise ValueError("Incorrect cumulative training work")
                for field in ("valid_lead4", "train_lead4"):
                    if row[field] and not 0 < float(row[field]) < math.inf:
                        raise ValueError("Invalid error")
            if any(
                float(a["training_s"]) >= float(b["training_s"])
                for a, b in itertools.pairwise(rows)
            ):
                raise ValueError("Nonmonotone training time")
            groups[scope, stage] = rows
    before, after = groups["monitor", "h1"][-1], groups["monitor", "warm"][0]
    for k in ("frames", "training_s", "train_lead4", "valid_lead4"):
        if not math.isclose(float(before[k]), float(after[k]), rel_tol=1e-5, abs_tol=1e-8):
            raise ValueError("H=1 and H=4 switch mismatch")
    return groups


def plot(data, output, *, minutes=False):
    """Both paths share one compute origin. Never connect full and monitor windows."""

    def x(row):
        return float(row["training_s"]) / 60 if minutes else int(row["frames"]) / 1000

    def y(rows, field):
        return [float(r[field]) for r in rows]

    parent = data["monitor", "h1"]
    continuation = data["monitor", "warm"]
    direct = data["monitor", "scratch"][1:]  # omit random initialization, not a trained snapshot
    boundary = x(parent[-1])
    end = x(continuation[-1])
    mpl.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig = plt.figure(figsize=(12.8, 9.3), facecolor="white")
    fig.text(0.041, 0.942, "Forecast loss at +8 μs", weight="bold", size=23)
    fig.text(
        0.041,
        0.903,
        "Fourth prediction from eight true frames   ·   Standardized MSE   ·   Lower is better",
        size=11,
        color=MUTED,
    )
    handles = [
        Line2D([], [], color=WARM, lw=2.6, label="H=1 → H=4"),
        Line2D([], [], color=DIRECT, lw=2.6, ls="--", label="H=4 from scratch"),
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.975, 0.95),
        fontsize=12,
        ncol=2,
        frameon=False,
    )
    fieldnames = ("valid_lead4", "train_lead4")
    scores = [r for stage in ("h1", "warm", "scratch") for r in data["full", stage]]
    values = y(scores, "valid_lead4")
    for field in fieldnames:
        values.extend(y(parent + continuation + direct, field))
    bottom = min(0.05, min(values) * 0.92)
    top = max(0.17, max(values) * 1.12)
    for j, (field, title) in enumerate(zip(fieldnames, ("Validation", "Training"), strict=True)):
        base = 0.55 if j == 0 else 0.17
        ax = fig.add_axes((0.084, base, 0.862, 0.268))
        fig.text(0.041, base + 0.29, title, size=14, weight="bold")
        caption = (
            "256 fixed windows   /   hollow circles: all 12,480 windows"
            if j == 0
            else "512 fixed windows"
        )
        fig.text(0.19, base + 0.29, caption, size=10.4, color=MUTED)
        ax.set_xlim(0, end * 1.018)
        ax.set_yscale("log")
        ax.set_ylim(bottom, top)
        ticks = [
            v
            for v in (
                0.01,
                0.02,
                0.03,
                0.04,
                0.05,
                0.06,
                0.07,
                0.08,
                0.10,
                0.12,
                0.15,
                0.20,
                0.25,
                0.3,
                0.4,
            )
            if bottom <= v <= top
        ]
        if len(ticks) > 9:
            ticks = [v for v in ticks if v not in (0.07, 0.12, 0.25)]
        ax.set_yticks(ticks, labels=[f"{v:.2f}" for v in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        if minutes:
            ax.xaxis.set_major_locator(MaxNLocator(8))
        else:
            ax.set_xticks(range(0, 201, 25))
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10)
        ax.axvspan(boundary, ax.get_xlim()[1], color="#edf5fa", zorder=-3)
        ax.axvline(boundary, ls=(0, (3, 3)), color=MUTED, lw=1.1)
        ax.text(
            boundary + end * 0.015,
            0.90,
            "Switch to H=4",
            transform=ax.get_xaxis_transform(),
            color=MUTED,
            fontsize=10.5,
            weight="bold",
        )
        ax.spines[:].set_visible(False)
        ax.grid(color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        for rows, color, style in (
            (parent + continuation[1:], WARM, "-"),
            (direct, DIRECT, (0, (4, 2))),
        ):
            ax.plot(
                [x(r) for r in rows],
                y(rows, field),
                color=color,
                lw=2.1,
                ls=style,
                marker="o",
                ms=2.9,
                mew=0,
            )
        if j == 0:
            for stage in ("h1", "warm", "scratch"):
                rows = data["full", stage]
                ax.scatter(
                    [x(r) for r in rows],
                    y(rows, field),
                    edgecolors=DIRECT if stage == "scratch" else WARM,
                    facecolors="white",
                    s=56,
                    linewidths=1.9,
                    zorder=6,
                )
        else:
            unit = (
                "Cumulative training time (GPU-minutes)"
                if minutes
                else "Cumulative training compute (thousands of predicted frames)"
            )
            ax.set_xlabel(unit, labelpad=9, fontsize=11.5, color=MUTED)
    if minutes:
        caption = "Training time excludes evaluation and setup. H=1 used an RTX 4500. Both H=4 stages used H100s."
    else:
        caption = "At 100k frames, compare H=1 with direct H=4. The shaded region is additional H=4 training for the continuation only."
    fig.text(0.041, 0.074, caption, fontsize=10.9, color=MUTED)
    fig.text(
        0.041,
        0.042,
        "Same four-step rollout at every checkpoint, including H=1. Lines show fixed windows without smoothing. Log scales.",
        fontsize=10.9,
        color=MUTED,
    )
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    points = load(HERE / "lead4.csv")
    plot(points, HERE / "lead4.png")
    plot(points, HERE / "lead4-gpu.png", minutes=True)
