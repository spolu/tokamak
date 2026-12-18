"""Render from aggregate scores: uv run --no-project --with matplotlib==3.11.2 results/E1/h1_loss.py"""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#14283d", "#52667b", "#dde6ed"
TRAIN, VALID = "#155da1", "#c84b13"
BASE, RESTART = "#13766d", "#785996"
# E1 full-validation controls; E0 restart pairs on train32 scales (results/E0/train32.md).
CONTROLS = [("Persistence", 0.15904346958385035), ("Last binormal mean", 0.07969993528048919)]
PAIRS = [
    ("A vs archive", 0.006500),
    ("A vs B  ·  tiny change", 0.002781),
    ("A vs C  ·  hidden state", 0.001367),
]


def data():
    with (HERE / "h1-loss.csv").open() as f:
        rows = list(csv.DictReader(f))
    return {
        scope: [
            (int(r["step"]), float(r["train_loss"]), float(r["valid_loss"]))
            for r in rows
            if r["scope"] == scope and int(r["step"]) > 0
        ]
        for scope in ("full", "monitor")
    }


def axes(fig, bottom, height, end, limits, ticks):
    ax = fig.add_axes((0.087, bottom, 0.615, height))
    ax.set_yscale("log")
    ax.set_ylim(*limits)
    ax.set_xlim(0, end * 1.015)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.set_yticklabels([f"{v:g}" for v in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    steps = list(range(0, end + 1, 5000))
    ax.set_xticks(steps, [f"{s // 1000}k" if s else "0" for s in steps])
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", color=GRID, lw=0.65)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    return ax


def label(ax, name, value, y, color, digits=5):
    style = {"transform": ax.get_yaxis_transform(), "va": "center", "color": color, "size": 11}
    ax.text(1.035, y, name, **style)
    ax.text(1.435, y, f"{value:.{digits}f}", ha="right", weight="bold", **style)


def model(ax, rows, offsets, checkpoints):
    step, train, valid = zip(*rows, strict=True)
    for i, (name, values, color, symbol) in enumerate(
        [("Train", train, TRAIN, "s"), ("Validation", valid, VALID, "o")]
    ):
        ax.plot(
            step,
            values,
            color=color,
            lw=2.3,
            ls="-" if i == 0 else (0, (4, 2)),
            marker=symbol,
            ms=(8 if i == 0 else 6) if checkpoints else 3.4,
            mec="white" if checkpoints else color,
            mew=0.8 if checkpoints else 0,
            zorder=4 + i,
            clip_on=False,
        )
        last = values[-1]
        location = last * offsets[i]
        ax.plot(
            [step[-1], ax.get_xlim()[1] * 1.025],
            [last, location],
            lw=1.1,
            color=color,
            clip_on=False,
            zorder=3,
        )
        label(ax, name, last, location, color)


def draw():
    curves = data()
    end = curves["full"][-1][0]
    assert end == curves["monitor"][-1][0]
    mpl.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig = plt.figure(figsize=(12.8, 9.6), facecolor="white")
    fig.text(0.038, 0.947, "Train and validation loss at +2 μs", fontsize=23, weight="bold")
    fig.text(
        0.97, 0.95, f"Axial-T   /   H = 1   /   {end:,} updates", ha="right", size=12, weight="bold"
    )
    fig.text(
        0.039,
        0.908,
        "Nine-field standardized MSE   ·   Log scales   ·   Lower is better",
        color=MUTED,
        size=12,
    )
    handles = [
        Line2D([], [], lw=2.4, marker="s", color=TRAIN, label="Train"),
        Line2D([], [], lw=2.4, marker="o", ls="--", color=VALID, label="Validation"),
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.98, 0.913),
        fontsize=11,
        ncol=2,
        frameon=False,
        handlelength=2.1,
        columnspacing=1.8,
    )

    fig.text(0.039, 0.85, "Full checkpoints", weight="bold", size=14)
    fig.text(0.225, 0.85, "26,870 training and 12,528 validation windows", color=MUTED, size=11)
    main = axes(
        fig, 0.455, 0.371, end, (0.001, 0.222), [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
    )
    for entries, color, dash, digits in [(CONTROLS, BASE, (6, 3), 5), (PAIRS, RESTART, (2, 3), 6)]:
        for name, value in entries:
            main.axhline(value, ls=(0, dash), color=color, lw=1.45)
            label(main, name, value, value, color, digits)
    model(main, curves["full"], (1.29, 0.77), True)

    fig.text(0.039, 0.38, "Fixed windows", weight="bold", size=14)
    fig.text(
        0.225,
        0.38,
        "512 train and 256 validation windows every 500 updates, starting at 500",
        color=MUTED,
        size=11,
    )
    detail = axes(fig, 0.151, 0.208, end, (0.018, 0.104), [0.1, 0.08, 0.06, 0.04, 0.03, 0.02])
    model(detail, curves["monitor"], (1.125, 0.90), False)
    detail.set_xlabel("Optimizer updates", fontsize=11, labelpad=8, color=MUTED)
    fig.text(
        0.039,
        0.053,
        "Green: validation baselines. Purple: Gkeyll restart comparisons at three starts of training run 00193.",
        size=11,
        color=MUTED,
    )
    fig.text(
        0.039,
        0.026,
        "All use train32 normalization. The restart values are empirical references, not lower bounds on forecast error.",
        size=11,
        color=MUTED,
    )
    fig.savefig(HERE / "h1-loss.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    draw()
