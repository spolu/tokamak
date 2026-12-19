"""Render verified E1 H=1 scans with the actual early stopping boundaries.

uv run --no-project --with matplotlib==3.11.2 results/E1/scan_loss.py context
uv run --no-project --with matplotlib==3.11.2 results/E1/scan_loss.py batch
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator

HERE = Path(__file__).resolve().parent
COLORS = {4: "#125d9d", 8: "#c05217", 16: "#007b68", 32: "#894891"}
CONTEXT_COLORS = {1: "#ac214b", 2: "#9b7905", 3: "#1884a1", **COLORS}
INK, MUTED = "#14283d", "#52667b"
METRICS = (
    ("loss", "H=1 loss", "Reset at +2 μs"),
    ("h4_loss", "H=4 loss", "Mean of +2, +4, +6 and +8 μs"),
    ("lead_4", "Fourth step only", "Forecast at +8 μs"),
)


def load(path, axis):
    with path.open() as f:
        data = list(csv.DictReader(f))
    expected = CONTEXT_COLORS if axis == "context" else COLORS
    groups = {v: {"monitor": [], "full": []} for v in expected}
    for r in data:
        value = int(r["value"])
        history, batch, support = (value, 4, 32) if axis == "context" else (8, value, 8)
        frames = int(r["frames"])
        if (
            frames % 1000
            or r["axis"] != axis
            or (int(r["history"]), int(r["batch"]), int(r["support_history"]))
            != (history, batch, support)
            or frames != int(r["step"]) * batch
        ):
            raise ValueError("Mismatched scan")
        full = r["scope"] == "full"
        if int(r["valid_reset_windows"]) != (12528 - 16 * (support - 8) if full else 256) or int(
            r["valid_four_windows"]
        ) != (12480 - 16 * (support - 8) if full else 256):
            raise ValueError("Mismatched evaluation windows")
        scores = {}
        for split in ("train", "valid"):
            scores[split + "_loss"] = float(r[split + "_loss"])
            if split == "train" and full:
                if r["train_h4_loss"] or r["train_lead_4"]:
                    raise ValueError("Unexpected full four-step train data")
                continue
            leads = [float(r[f"{split}_lead_{i}"]) for i in range(1, 5)]
            avg = float(r[split + "_h4_loss"])
            if not math.isclose(sum(leads) / 4, avg, rel_tol=1e-10):
                raise ValueError("Wrong lead reduction")
            scores[split + "_h4_loss"] = avg
            scores[split + "_lead_4"] = leads[3]
        if not all(math.isfinite(v) and v > 0 for v in scores.values()):
            raise ValueError("Invalid losses")
        seconds = float(r["training_s"])
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid training time")
        groups[value][r["scope"]].append((frames // 1000, seconds / 60, scores))
    for value, group in groups.items():
        end = (152 if axis == "context" else 124) if value == 32 else 200
        if [x for x, _, _ in group["monitor"]] != list(range(0, end + 1, 4)) or [
            x for x, _, _ in group["full"]
        ] != [x for x in (40, 100, 200) if x <= end]:
            raise ValueError("Incomplete series")
        times = {x: t for x, t, _ in group["monitor"]}
        if any(t <= times[x - 4] for x, t in times.items() if x) or any(
            t != times[x] for x, t, _ in group["full"]
        ):
            raise ValueError("Training time mismatch")
    return groups


def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#dfe6ec", lw=0.8)
    ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())


def render(axis, groups, out):
    context = axis == "context"
    variable = "Context frames" if context else "Batch size"
    title = "Context length" if context else "Batch size"
    fixed = (
        "Batch 4   ·   Common 32-frame support"
        if context
        else "8-frame context   ·   Same ordered training examples"
    )
    colors = CONTEXT_COLORS if context else COLORS
    fig, axes = plt.subplots(3, 3, figsize=(16, 14), gridspec_kw={"height_ratios": [0.85, 1, 1]})
    fig.subplots_adjust(left=0.067, right=0.97, top=0.845, bottom=0.092, hspace=0.58, wspace=0.265)
    fig.text(0.037, 0.95, f"H=1 training  /  {title} scan", fontsize=23, weight="bold", color=INK)
    fig.text(
        0.037, 0.918, f"{fixed}   ·   Standardized MSE, lower is better", fontsize=13, color=MUTED
    )
    end = groups[32]["monitor"][-1][0]
    fig.text(
        0.972,
        0.95,
        f"Early stop: {variable.lower()} 32",
        ha="right",
        fontsize=14,
        weight="bold",
        color=colors[32],
    )
    fig.text(
        0.972,
        0.918,
        f"Last score: {end}k examples   ·   Others: 200k",
        ha="right",
        fontsize=12,
        color=MUTED,
    )
    fig.text(0.037, 0.878, "Full validation", fontsize=14, weight="bold", color=INK)
    for x, filled, label in (
        (0.22, False, "100k examples · all settings"),
        (0.48, True, "200k examples · completed fits"),
    ):
        fig.add_artist(
            Line2D(
                [x],
                [0.882],
                marker="o",
                mfc=INK if filled else "white",
                mec=INK,
                mew=1.5,
                ms=7,
                transform=fig.transFigure,
            )
        )
        fig.text(x + 0.014, 0.878, label, fontsize=12, color=INK)
    handles = [
        Line2D(
            [],
            [],
            lw=3,
            color=c,
            label=f"{v} frame{'s' if v != 1 else ''}" if context else f"Batch {v}",
        )
        for v, c in colors.items()
    ]
    handles += [
        Line2D([], [], color=INK, lw=2, label="Validation"),
        Line2D([], [], color=INK, lw=1.6, ls=(0, (4, 2)), label="Train"),
        Line2D(
            [],
            [],
            color=INK,
            ls="none",
            marker="o",
            ms=6,
            mfc="white",
            mew=1.6,
            label="Full validation",
        ),
    ]
    fig.text(0.037, 0.614, "Learning curves", fontsize=14, weight="bold", color=INK)
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.19, 0.618),
        ncol=len(handles),
        frameon=False,
        labelcolor=INK,
        fontsize=9.6 if context else 10.6,
        columnspacing=0.9 if context else 1.2,
    )
    for (top, data, gpu), (metric, heading, detail) in zip(axes.T, METRICS, strict=True):
        top.set_title(heading + "  ·  " + detail, loc="left", size=11, color=INK, pad=10)
        # Equally spaced categories keep adjacent short histories legible.
        if context:
            positions = dict(zip(colors, range(len(colors)), strict=True))
            top.set_xlim(-0.55, len(colors) - 0.45)
        else:
            positions = {v: v for v in colors}
            top.set_xscale("log", base=2)
            top.set_xlim(min(colors) / 1.52, 49)
        top.set_xticks(list(positions.values()), labels=list(map(str, colors)))
        top.set_xlabel(variable, size=11, color=MUTED, labelpad=7)
        top.yaxis.set_major_locator(MaxNLocator(nbins=5))
        endpoints = []
        for v, group in groups.items():
            for n, _, s in group["full"]:
                if n < 100:
                    continue
                y = s["valid_" + metric]
                endpoints.append(y)
                top.scatter(
                    [positions[v]],
                    [y],
                    s=56,
                    edgecolors=colors[v],
                    facecolors="white" if n == 100 else colors[v],
                    linewidths=1.7,
                    zorder=4,
                )
                top.annotate(
                    f"{y:.5f}",
                    (positions[v], y),
                    xytext=(0, 10 if n == 100 else -17),
                    textcoords="offset points",
                    ha="center",
                    color=colors[v],
                    weight="bold",
                    size=8.2 if context else 9.6,
                )
        gap = max(endpoints) - min(endpoints)
        top.set_ylim(max(0, min(endpoints) - 0.24 * gap), max(endpoints) + 0.22 * gap)
        style(top)
        for i, ax in enumerate((data, gpu)):
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(heading, loc="left", size=12, color=INK, pad=8, weight="bold")
            xs, ys = [], []
            for v, group in groups.items():
                points = group["monitor"][1:]
                x = [row[i] for row in points]
                xs += x
                for k, ls, lw in [("train", (0, (4, 2.4)), 1.15), ("valid", "-", 1.95)]:
                    y = [r[k + "_" + metric] for _, _, r in points]
                    ys += y
                    ax.plot(x, y, ls=ls, color=colors[v], lw=lw)
                for row in group["full"]:
                    y = row[2]["valid_" + metric]
                    ys.append(y)
                    ax.plot(
                        row[i], y, marker="o", ms=5.5, mfc="white", mec=colors[v], mew=1.5, zorder=4
                    )
            ax.set_xlim(min(xs) * 0.9, max(xs) * 1.12)
            ticks = [0.5, 1, 2, 4, 8, 15, 30, 60, 120, 200] if i else [4, 8, 16, 32, 60, 100, 200]
            ticks = [x for x in ticks if min(xs) * 0.9 <= x <= max(xs) * 1.12]
            ax.set_xticks(ticks, labels=[str(x) if i else f"{x}k" for x in ticks])
            ax.set_xlabel(
                ("H100 training minutes" if i else "Training examples") + " · log scale",
                size=11,
                labelpad=7,
                color=MUTED,
            )
            low, high = min(ys) * 0.9, max(ys) * 1.1
            ax.set_ylim(low, high)
            yt = [
                i / 100
                for i in (
                    1,
                    1.5,
                    2,
                    2.5,
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    9,
                    10,
                    12,
                    14,
                    16,
                    20,
                    25,
                    30,
                    40,
                    50,
                    60,
                    80,
                    100,
                    150,
                )
                if low <= i / 100 <= high
            ]
            yt = yt[:: max(1, math.ceil(len(yt) / 8))]
            if len(yt) > 1:
                ax.set_yticks(yt, labels=[f"{t:.3f}".rstrip("0") for t in yt])
            style(ax)
    n = 12144 if context else 12528
    fig.text(
        0.037,
        0.036,
        f"Curves: 512 train and 256 validation windows, both axes logarithmic. Full validation: {n:,} reset and {n - 48:,} four-step windows. Equal run weights.",
        fontsize=11,
        color=MUTED,
    )
    fig.text(
        0.037,
        0.014,
        "Only the next frame enters the training loss. Four-step forecasts use predicted feedback. GPU time excludes evaluation, transfers and setup.",
        fontsize=11,
        color=MUTED,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("axis", choices=("context", "batch"))
    axis = parser.parse_args().axis
    render(axis, load(HERE / f"{axis}-scan.csv", axis), HERE / f"{axis}-scan.png")
