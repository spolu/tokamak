"""Render either completed E1 H=1 scan from verified aggregate CSV files.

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
INK, MUTED = "#14283d", "#52667b"
METRICS = (
    ("loss", "H=1 loss", "Reset at +2 μs"),
    ("h4_loss", "H=4 loss", "Mean of +2, +4, +6 and +8 μs"),
    ("lead_4", "Fourth step only", "Forecast at +8 μs"),
)


def load(path, axis):
    with path.open() as f:
        data = list(csv.DictReader(f))
    seen = {int(r["value"]) for r in data}
    if not seen or not seen.issubset(COLORS):
        raise ValueError("Unknown scan settings")
    groups = {v: {"monitor": [], "full": []} for v in COLORS if v in seen}
    for r in data:
        value = int(r["value"])
        history, batch, support = (value, 4, 32) if axis == "context" else (8, value, 8)
        frames = int(r["frames"])
        if (
            r["axis"] != axis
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
        groups[value][r["scope"]].append((frames / 1000, scores))
    for group in groups.values():
        if [x for x, _ in group["monitor"]] != list(range(0, 201, 4)) or [
            x for x, _ in group["full"]
        ] != [40, 100, 200]:
            raise ValueError("Incomplete series")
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
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 11.3), gridspec_kw={"height_ratios": [1, 1.35]})
    fig.subplots_adjust(left=0.066, right=0.97, top=0.81, bottom=0.117, hspace=0.61, wspace=0.265)
    fig.text(0.035, 0.946, f"H=1 training  /  {title} scan", fontsize=22, weight="bold", color=INK)
    fig.text(
        0.035,
        0.911,
        f"{fixed}   ·   200k predicted frames per model   ·   Standardized MSE, lower is better",
        fontsize=12,
        color=MUTED,
    )
    fig.text(0.035, 0.865, "Full validation at 200k frames", fontsize=14, weight="bold", color=INK)
    fig.text(0.035, 0.477, "Train and validation over time", fontsize=14, weight="bold", color=INK)
    handles = [
        Line2D([], [], lw=3, color=COLORS[v], label=f"{v} frames" if context else f"Batch {v}")
        for v in groups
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
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.288, 0.482),
        ncol=len(handles),
        frameon=False,
        labelcolor=INK,
        fontsize=10.4,
        columnspacing=1.2,
    )
    for (top, bot), (metric, heading, detail) in zip(axes.T, METRICS, strict=True):
        top.set_title(heading + "  ·  " + detail, loc="left", size=11, color=INK, pad=10)
        top.set_xscale("log", base=2)
        top.set_xlim(3, 43)
        top.set_xticks(list(COLORS), labels=list(map(str, COLORS)))
        top.set_xlabel(variable, size=11, color=MUTED, labelpad=7)
        endpoints = [group["full"][-1][1]["valid_" + metric] for group in groups.values()]
        lo, hi = min(endpoints), max(endpoints)
        pad = max(0.05 * lo, (hi - lo) * 0.3)
        top.set_ylim(max(0, lo - pad), hi + 1.6 * pad)
        top.yaxis.set_major_locator(MaxNLocator(nbins=5))
        bot.set_xscale("log")
        bot.set_yscale("log")
        bot.set_xlim(3.65, 222)
        ticks = [4, 8, 16, 32, 60, 100, 200]
        bot.set_xticks(ticks, labels=[f"{k}k" for k in ticks])
        bot.set_xlabel("Predicted frames · log scale", color=MUTED, size=11, labelpad=7)
        bot.set_title(heading, loc="left", size=12, color=INK, pad=8, weight="bold")
        values = []
        for (v, group), score in zip(groups.items(), endpoints, strict=True):
            c = COLORS[v]
            top.scatter([v], [score], s=64, color=c, zorder=4)
            top.annotate(
                f"{score:.5f}",
                (v, score),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=c,
                weight="bold",
                size=10.5,
            )
            x, points = zip(*group["monitor"][1:], strict=True)
            for k, ls, lw in [("train", (0, (4, 2.4)), 1.25), ("valid", "-", 2.05)]:
                y = [r[k + "_" + metric] for r in points]
                values += y
                bot.plot(x, y, ls=ls, color=c, lw=lw)
            for a, r in group["full"]:
                y = r["valid_" + metric]
                values.append(y)
                bot.plot(a, y, marker="o", ms=5.8, mfc="white", mec=c, mew=1.5, zorder=4)
        low, high = min(values) * 0.9, max(values) * 1.1
        bot.set_ylim(low, high)
        ticks = [
            t / 100
            for t in (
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
            if low <= t / 100 <= high
        ]
        stride = max(1, math.ceil(len(ticks) / 9))
        ticks = ticks[::stride]
        if len(ticks) >= 2:
            bot.set_yticks(ticks, labels=[f"{v:.3f}".rstrip("0") for v in ticks])
        style(top)
        style(bot)
    n = 12144 if context else 12528
    fig.text(
        0.035,
        0.052,
        f"Bottom: fixed windows (512 train, 256 validation), both axes logarithmic. Full validation: {n:,} reset windows, {n - 48:,} four-step windows. Equal run weights.",
        fontsize=10.8,
        color=MUTED,
    )
    missing = sorted(set(COLORS) - groups.keys())
    note = (
        "No full result for: " + ", ".join(map(str, missing)) + ". See report for memory checks."
        if missing
        else "Only H=1 enters the optimizer. Four-step forecasts use the model’s own outputs. Zero-compute initialization not shown."
    )
    fig.text(0.035, 0.024, note, fontsize=10.8, color=MUTED)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("axis", choices=("context", "batch"))
    axis = parser.parse_args().axis
    render(axis, load(HERE / f"{axis}-scan.csv", axis), HERE / f"{axis}-scan.png")
