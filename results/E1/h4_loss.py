"""Draw paired Axial-T learning curves from aggregate measurements only.

uv run --no-project --with matplotlib==3.11.2 results/E1/h4_loss.py
"""

import csv
import itertools
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#14283d", "#52667b", "#dde6ed"
TRAIN, VALID = "#155da1", "#c84b13"
REF = "#795691"
REFERENCES = [("A vs archive", 0.006500), ("A vs B", 0.002781)]


def series(path):
    with path.open() as f:
        data = list(csv.DictReader(f))
    groups = {
        name: [r for r in data if r["stage"] == name and r["scope"] == "monitor"]
        for name in ("h1", "warm", "scratch")
    }
    for key, rows in groups.items():
        if not rows or int(rows[0]["step"]) != 0:
            raise ValueError(f"Missing initial measurement in {key}")
        for field in ("frames", "training_s"):
            axis = [float(r[field]) for r in rows]
            if any(a >= b for a, b in itertools.pairwise(axis)):
                raise ValueError("Nonmonotone compute axis")
        if key == "warm":
            for field in ("frames", "training_s"):
                if rows[0][field] != groups["h1"][-1][field]:
                    raise ValueError("Missing H=1 compute before the switch")
    return groups


def draw(src, output, *, time_axis=False):
    groups = series(src)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig = plt.figure(figsize=(14, 9.3), facecolor="white")
    fig.text(
        0.038, 0.948, "Axial-T   /   Training through four forecast steps", weight="bold", size=21
    )
    fig.text(
        0.04,
        0.912,
        "Fixed windows   ·   Standardized MSE on log scales   ·   Lower is better",
        color=MUTED,
        size=11.5,
    )
    handles = [
        Line2D([], [], color=TRAIN, lw=2.5, label="Train"),
        Line2D([], [], color=VALID, lw=2.5, ls="--", label="Validation"),
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.975, 0.95),
        fontsize=12,
        ncol=2,
        frameon=False,
    )

    def x(row):
        return float(row["training_s"]) / 60 if time_axis else int(row["frames"]) / 1000

    switch = x(groups["h1"][-1])
    x_title = (
        "Cumulative training time (GPU-minutes)"
        if time_axis
        else "Cumulative predicted frames (thousands)"
    )
    paths = [
        ("H=1 → H=4   /   Continue from checkpoint", groups["h1"][1:] + groups["warm"]),
        ("H=4   /   Train from scratch", groups["scratch"][1:]),
    ]
    controls = "Reset +2 μs MSE"
    objective = "Training objective"
    for col, (name, rows) in enumerate(paths):
        left = 0.078 + 0.477 * col
        width = 0.419
        last = groups["scratch" if col else "warm"][-1]
        if not rows:
            raise ValueError("Await the first post-update measurement")
        fig.text(left, 0.852, name, size=13.7, weight="bold")
        for top in (True, False):
            bottom = 0.553 if top else 0.167
            height = 0.235
            ax = fig.add_axes((left, bottom, width, height))
            ax.set_yscale("log")
            ax.set_xlim(0, max(1, x(last)) * 1.018)
            if not time_axis:
                ax.set_xticks(range(0, int(x(last)) + 1, 20 if col else 25))
            if top:
                # Never draw +2 μs reference lines as bounds for the H=4 objective.
                ticks = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
                ax.set_ylim(0.002, 0.25)
                for title, y in REFERENCES:
                    ax.axhline(y, ls=(0, (3, 3)), color=REF, lw=1.2)
                    ax.text(
                        0.985,
                        y * 1.07,
                        f"{title}   {y:.6f}",
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="bottom",
                        color=REF,
                        size=10,
                        backgroundcolor="white",
                    )
            else:
                ticks = [0.02, 0.03, 0.05, 0.08, 0.12, 0.2]
                ax.set_ylim(0.016, 0.25)
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.set_yticklabels([f"{v:g}" for v in ticks])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
            ax.grid(color=GRID, linewidth=0.7)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            if not col:
                ax.axvspan(switch, ax.get_xlim()[1], color="#eff5f8", zorder=-2)
                ax.axvline(switch, color=MUTED, lw=1.1, ls=(0, (3, 3)))
                ax.text(
                    switch,
                    0.94,
                    " H=4 starts" if switch < 0.8 * x(last) else "H=4 starts ",
                    ha="left" if switch < 0.8 * x(last) else "right",
                    color=MUTED,
                    size=10,
                    va="top",
                    transform=ax.get_xaxis_transform(),
                )
            if not top:
                ax.set_xlabel(x_title, color=MUTED, labelpad=9, fontsize=11)
            label_y = bottom + height + 0.016
            fig.text(left, label_y, controls if top else objective, size=11.5, weight="bold")
            for j, (prefix, color) in enumerate((("train", TRAIN), ("valid", VALID))):

                def metric(row, prefix=prefix, top=top):
                    suffix = "loss" if top or row["stage"] == "h1" else "h4_loss"
                    return float(row[f"{prefix}_{suffix}"])

                for segment in [rows] if col else [groups["h1"][1:], groups["warm"]]:
                    values = [metric(row) for row in segment]
                    if any(
                        not math.isfinite(y) or not ax.get_ylim()[0] <= y <= ax.get_ylim()[1]
                        for y in values
                    ):
                        raise ValueError("Measurement outside plotting limits")
                    ax.plot(
                        [x(r) for r in segment],
                        values,
                        color=color,
                        lw=2.1,
                        ls="-" if j == 0 else (0, (4, 2)),
                        marker="o",
                        ms=2.5,
                        mew=0,
                    )
                fig.text(
                    left + width - 0.108 * (1 - j),
                    label_y,
                    f"{prefix.capitalize()}   {metric(last):.5f}",
                    ha="right",
                    color=color,
                    size=10.6,
                    weight="bold",
                )
    note = (
        "GPU time excludes evaluation and setup. H=1 used an RTX 4500; both H=4 stages used H100s."
        if time_axis
        else "One H=1 example counts as one predicted frame; H=4 counts as four. The warm run includes the first 100k frames."
    )
    fig.text(0.04, 0.078, note, color=MUTED, size=10.8)
    fig.text(
        0.04,
        0.051,
        "Top: same +2 μs task throughout. Purple: Gkeyll restart references on three starts, not lower bounds.",
        color=MUTED,
        size=10.8,
    )
    fig.text(
        0.04,
        0.024,
        "Bottom: at the switch the loss changes from +2 μs to the average of +2, +4, +6 and +8 μs. Random initialization omitted.",
        color=MUTED,
        size=10.8,
    )
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    for time_axis in (False, True):
        name = "h4-gpu.png" if time_axis else "h4-loss.png"
        draw(HERE / "h4-loss.csv", HERE / name, time_axis=time_axis)
