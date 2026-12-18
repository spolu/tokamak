"""Plot the fourth lead against training work, overlaying train and validation.

uv run --no-project --with matplotlib==3.11.2 results/E1/h4_stages.py
"""

import csv
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
BLUE, ORANGE = "#135f98", "#ba4816"
INK, MUTED = "#14283d", "#52667b"


def load(path):
    replay = path.name == "lead4.csv"
    with path.open() as f:
        data = list(csv.DictReader(f))
    groups = {}
    for stage in ("h1", "scratch", "warm"):
        if stage == "h1" and not replay:
            continue
        for scope in ("monitor", "full"):
            rows = [r for r in data if r["scope"] == scope and r["stage"] == stage]
            points = []
            for row in rows:
                x = int(row["frames"]) / 1000

                def value(which, row=row):
                    return float(row[which + ("_lead4" if replay else "_lead_4")])

                points.append((x, value("valid"), value("train") if scope == "monitor" else None))
            if stage == "h1":
                expected = (
                    list(range(2, 101, 2)) if scope == "monitor" else [4, 20, 40, 60, 80, 100]
                )
            else:
                steps = range(0, 101, 4) if scope == "monitor" else [20, 60, 100]
                expected = [i + 100 * (stage == "warm") for i in steps]
            if [x for x, _, _ in points] != expected:
                raise ValueError(f"Unexpected checkpoints: {stage}, {scope}")
            groups[stage, scope] = points
    if replay:
        for a, b in zip(groups["h1", "monitor"][-1], groups["warm", "monitor"][0], strict=True):
            if not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-8):
                raise ValueError("Handoff changed")
    return groups


def draw(src, dest):
    groups = load(src)
    early = groups.get(("h1", "monitor"), [])
    warm = groups["warm", "monitor"]
    direct = groups["scratch", "monitor"][1:]
    lines = [(early + warm[1:] if early else warm, BLUE), (direct, ORANGE)]
    markers = [
        (groups.get(("h1", "full"), []) + groups["warm", "full"], BLUE),
        (groups["scratch", "full"], ORANGE),
    ]
    fig = plt.figure(figsize=(13, 8.2), facecolor="white")
    fig.text(
        0.045, 0.935, "Train and validation loss at +8 μs", fontsize=22, weight="bold", color=INK
    )
    fig.text(
        0.045,
        0.89,
        "Fourth forecast only   ·   Standardized MSE   ·   Both axes logarithmic   ·   Lower is better",
        fontsize=11.5,
        color=MUTED,
    )
    marks = [
        Line2D([], [], color=BLUE, lw=3, label="H=1 → H=4"),
        Line2D([], [], color=ORANGE, lw=3, label="Direct H=4"),
        Line2D([], [], color=INK, lw=2.3, label="Validation"),
        Line2D([], [], color=INK, lw=1.8, ls=(0, (4, 2)), label="Train"),
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            ms=7,
            mfc="white",
            mec=INK,
            mew=1.7,
            label="Full validation",
        ),
    ]
    fig.legend(
        handles=marks,
        loc="center left",
        bbox_to_anchor=(0.034, 0.837),
        ncol=5,
        frameon=False,
        fontsize=11.5,
        columnspacing=2.25,
        labelcolor=INK,
    )
    ax = fig.add_axes((0.084, 0.275, 0.872, 0.508))
    highest = max(
        [max(y, z) for pts, _ in lines for _, y, z in pts]
        + [y for pts, _ in markers for _, y, _ in pts]
    )
    ax.set_xscale("log")
    ax.set_xlim(1.86 if early else 3.75, 211)
    ax.set_yscale("log")
    lowest = min(
        [min(y, z) for pts, _ in lines for _, y, z in pts]
        + [y for pts, _ in markers for _, y, _ in pts]
    )
    ax.set_ylim(min(0.052, lowest * 0.94), max(0.184, highest * 1.10))
    xticks = ([2] if early else []) + [4, 6, 10, 15, 20, 30, 50, 75, 100, 150, 200]
    ax.set_xticks(xticks, labels=[f"{t}k" for t in xticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ticks = [
        v
        for v in (0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.14, 0.16, 0.18, 0.22, 0.28, 0.35, 0.45)
        if v <= ax.get_ylim()[1]
    ]
    ax.set_yticks(ticks, labels=[f"{v:.2f}" for v in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=11)
    ax.spines[:].set_visible(False)
    ax.grid(color="#dfe6ec", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(
        "Cumulative training compute (predicted frames, log scale)",
        size=12,
        labelpad=9,
        color=INK,
    )
    ax.axvspan(100, 211, color="#f2f7fb", zorder=-2)
    ax.axvline(100, lw=1, color=MUTED, ls=(0, (4, 3)))
    ax.text(
        103,
        0.9,
        "Switch to H=4",
        transform=ax.get_xaxis_transform(),
        fontsize=11,
        color=BLUE,
        weight="bold",
    )
    for pts, color in lines:
        x, y, z = zip(*pts, strict=True)
        ax.plot(x, z, ls=(0, (4, 2.4)), color=color, lw=1.8)
        ax.plot(x, y, color=color, lw=2.4)
    for pts, color in markers:
        ax.scatter(
            [v[0] for v in pts],
            [v[1] for v in pts],
            s=61,
            facecolor="white",
            edgecolor=color,
            lw=1.9,
            zorder=6,
        )
    for x, label, obs, color in (
        (0.045, "H=1 parent  ·  100k", warm[0], BLUE),
        (0.372, "Direct H=4  ·  100k", direct[-1], ORANGE),
        (0.687, "H=1 → H=4  ·  200k", warm[-1], BLUE),
    ):
        fig.text(x, 0.144, label, fontsize=12, weight="bold", color=color)
        fig.text(x, 0.108, f"Train {obs[2]:.5f}   /   Valid {obs[1]:.5f}", fontsize=11.5, color=INK)
    fig.text(
        0.045,
        0.054,
        "Lines and numbers: 512 fixed training windows and 256 fixed validation windows. Circles: all 12,480 validation windows.",
        fontsize=10.6,
        color=MUTED,
    )
    note = (
        "H=1 checkpoints were replayed for four free steps. The warm curve includes the 100k H=1 frames."
        if early
        else "Only H=4 training stages are shown. The first blue point is the H=1 checkpoint before fine-tuning."
    )
    fig.text(0.045, 0.026, note, fontsize=10.6, color=MUTED)
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw(HERE / "h4-loss.csv", HERE / "h4-stages.png")
    if (HERE / "lead4.csv").exists():
        draw(HERE / "lead4.csv", HERE / "lead4-overlay.png")
