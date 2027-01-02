"""Render aggregate CSVs only: no private packets or individual radial profiles."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

INK = "#152f40"
MID = "#516779"
GRID = "#dae4e9"
C = {"N": "#778393", "P": "#165e98", "X": "#c5481a", "M": "#007767"}
ARMS = tuple(C)
NAMES = ["N   Shared nodes", "P   Projected", "X   Remove transfer", "M   Max speed"]


def table(src, file, keys="scheme sub"):
    with (src / f"{file}.csv").open() as f:
        raw = list(csv.DictReader(f))
    out = {tuple(row[k] for k in keys.split()): row for row in raw}
    if len(out) != len(raw):
        raise ValueError(file)
    return out


def format_axis(ax, grid="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def header(fig, title, subtitle):
    fig.text(0.035, 0.928, title, fontsize=19, weight="bold", color=INK)
    fig.text(0.035, 0.874, subtitle, fontsize=11.6, color=MID)


def save(fig, path):
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


def response(src, dest):
    rows = table(src, "scores")
    if any(rows[s, t]["eligible"] != "1" for s in ARMS for t in ("1000", "2000")):
        raise ValueError("ineligible score")
    target = float(rows["P", "2000"]["mean_native_gain"])
    x0 = float(rows["P", "2000"]["even_native_facing"])
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7))
    fig.subplots_adjust(left=0.195, right=0.95, top=0.75, bottom=0.15, wspace=0.27, hspace=0.74)
    header(
        fig,
        "What changes when the jump penalty stops feeding k11?",
        "Measured NT start    /    8 → 10 µs    /    No time, amplitude or phase alignment",
    )
    for i, (ax, key, name, scale, ref, suffix) in enumerate(
        zip(
            axes.ravel(),
            ["mean_gain", "mean_phase_deg", "joint_rel", "even_facing"],
            [
                "Whole-wave amplitude gain",
                "Phase of Gkeyll relative to model",
                "Joint radial coefficient error",
                "Density concentrated on facing traces",
            ],
            [1, 1, 100, 100],
            [target, 0, 0, x0 * 100],
            ["×", "°", "%", "%"],
            strict=True,
        )
    ):
        format_axis(ax)
        ax.set_title(name, loc="left", size=12, weight="bold", pad=10)
        raw = np.array([[scale * float(rows[s, t][key]) for t in ("1000", "2000")] for s in ARMS])
        lo = min(0, raw.min(), ref)
        hi = max(0, raw.max(), ref)
        span = hi - lo or 1
        ax.set_xlim(lo - 0.05 * span, hi + 0.20 * span)
        ax.set_ylim(3.55, -0.55)
        ax.axvline(ref, color=INK, lw=1.8, ls=(0, (4, 2)))
        for j, s in enumerate(ARMS):
            v = raw[j, 1]
            ax.plot([0, v], [j, j], lw=2, color=C[s], alpha=0.48)
            ax.scatter(*[raw[j, 0], j], s=88, facecolor="white", edgecolor=C[s], lw=1.6, zorder=3)
            ax.scatter(v, j, s=36, color=C[s], lw=0, zorder=4)
            ax.text(
                v + 0.029 * span,
                j,
                f"{v:.1f}{suffix}",
                color=C[s],
                weight="bold",
                va="center",
                size=10,
                bbox={"fc": "white", "alpha": 0.88, "ec": "none", "pad": 0.6},
            )
        ax.set_yticks(range(4), NAMES if not i % 2 else [""] * 4)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.legend(
        handles=[
            Line2D([], [], color=INK, ls="--", label="Gkeyll"),
            Line2D([], [], color=MID, marker="o", ms=8, mfc="white", ls="", label="1,000 steps"),
            Line2D([], [], color=MID, marker="o", ls="", label="2,000 steps (labels)"),
        ],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.04),
        frameon=False,
    )
    fig.text(
        0.035,
        0.018,
        "Joint error compares common x and opposite xy. Facing concentration tests both traces of the cell mean polynomial.",
        size=10,
        color=MID,
    )
    save(fig, dest / "response.png")


def transfer(src, dest):
    snap = table(src, "instant", "scheme sub frame term")
    stages = table(src, "transfer", "scheme sub tick term")
    total = table(src, "changes", "scheme sub tick")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.75))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.745, bottom=0.24, wspace=0.26)
    header(
        fig,
        "First radial interface   /   signed k11 density power",
        "Positive adds to the wave. Negative removes power. Neither measures particle creation or heating.",
    )
    for i, ax in enumerate(axes):
        format_axis(ax, "y")
        ax.axhline(0, color=INK, lw=0.9)
        ax.set_title(
            ["At 10 µs   ·   rate per µs", "8 → 10 µs   ·   integrated action / net gain"][i],
            loc="left",
            weight="bold",
            fontsize=12,
            pad=11,
        )
        terms = ["local", "deleted", "actual"]
        vals = []
        for k in terms:
            vals.append(
                [
                    float(snap[s, "2000", "5", k]["k11"])
                    if not i
                    else float(stages[s, "2000", "0", k]["k11"])
                    / float(total[s, "2000", "0"]["observed_k11"])
                    for s in "PXM"
                ]
            )
        extent = max(abs(np.array(vals)).max(), 1.0e-10)
        for j, (k, color) in enumerate(zip(terms, ["#8093a4", "#d2703d", "#096356"], strict=True)):
            for x, v in enumerate(vals[j]):
                b = x + 0.247 * (j - 1)
                ax.bar(b, v, color=color, width=0.216)
                ax.text(
                    b,
                    v + (0.04 if v >= 0 else -0.04) * extent,
                    f"{v:+.2f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=9.6,
                    weight="bold",
                    color=color,
                )
        ax.set_ylim(min(0, np.min(vals)) - 0.18 * extent, max(0, np.max(vals)) + 0.18 * extent)
        ax.set_xticks(range(3), ["P   Projected", "X   Removal", "M   Max speed"])
        ax.yaxis.set_major_locator(MaxNLocator(6))
    fig.legend(
        handles=[
            Line2D([], [], color=c, lw=7, label=t)
            for c, t in zip(
                ["#8093a4", "#d2703d", "#096356"],
                ["Original on this state", "Subtract background term", "Actually applied"],
                strict=True,
            )
        ],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.086),
        frameon=False,
    )
    fig.text(
        0.035,
        0.04,
        "All eight density coefficients, x0 + x1, J weighted. Each group uses its own trajectory. Only green enters the simulation.",
        size=10,
        color=MID,
    )
    save(fig, dest / "transfer.png")


def space(src, dest):
    data = table(src, "subspace", "quantity scheme sub vector")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8), sharey=True)
    fig.subplots_adjust(left=0.215, right=0.955, top=0.755, bottom=0.22, wspace=0.18)
    header(
        fig,
        "How much of the wave fits a single face transfer?",
        "At fixed state this part changes the discontinuous plasma, but cancels exactly when the field solver assembles its source.",
    )
    cases = [
        ("kinetic", "endpoint"),
        ("P", "error"),
        ("X", "error"),
        ("M", "error"),
        ("X", "change_vs_P"),
        ("M", "change_vs_P"),
    ]
    labels = ["Gkeyll wave", "P − Gkeyll", "X − Gkeyll", "M − Gkeyll", "X − P", "M − P"]
    for i, (ax, key, title) in enumerate(
        zip(
            axes,
            ["density", "charge"],
            ["Electron density", "Ion minus electron density"],
            strict=True,
        )
    ):
        format_axis(ax)
        ax.grid(False)
        ax.set_title(title, loc="left", size=12, weight="bold", pad=10)
        ys = [0, 1.4, 2.4, 3.4, 4.8, 5.8]
        for j, ((s, v), y) in enumerate(zip(cases, ys, strict=True)):
            f = float(data[key, s, "0" if s == "kinetic" else "2000", v]["direct_fraction"])
            ax.barh(y, 1.0, height=0.66, color="#dfebf0")
            ax.barh(y, f, height=0.66, color="#145e89")
            ax.text(
                f - 0.028 if f > 0.20 else f + 0.023,
                y,
                f"{100 * f:.1f}%",
                ha="right" if f > 0.20 else "left",
                va="center",
                size=10,
                color="white" if f > 0.20 else INK,
                weight="bold",
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(6.32, -0.6)
        ax.set_yticks(ys, labels)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    fig.text(
        0.035,
        0.097,
        "Dark = fraction of squared J-weighted k11 norm in the first-face direction. Light = remainder with zero jump across this face.",
        size=10,
        color=MID,
    )
    fig.text(
        0.035,
        0.052,
        "Two radial cells, all spatial coefficients, 10 µs. An evolving solver can move power between both parts.",
        size=10,
        color=MID,
    )
    save(fig, dest / "subspace.png")


def timing(src, dest):
    history = table(src, "history", "scheme sub bin")
    scores = table(src, "scores")
    t = [float(history["P", "2000", str(i)]["time_us"]) for i in range(11)]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.75))
    fig.subplots_adjust(left=0.085, right=0.96, top=0.74, bottom=0.245, wspace=0.26)
    header(
        fig,
        "Loss of radial structure starts in the first 0.2 µs",
        "k11 electron density    /    Two innermost cells    /    Gkeyll observed only at the two endpoints",
    )
    settings = [
        ("x_common_gain", "Common radial slope   ·   amplitude gain", "x_common_native_gain"),
        ("odd_facing", "Share of squared binormal slope on facing traces", "odd_native_facing"),
    ]
    for ax, (key, title, target) in zip(axes, settings, strict=True):
        format_axis(ax, "y")
        ax.set_title(title, loc="left", size=11.6, pad=12, weight="bold")
        ax.set_xticks(np.arange(8, 10.1, 0.5))
        ax.set_xlabel("Time (µs)", color=MID)
        for s in "PXM":
            v = [float(history[s, "2000", str(i)][key]) for i in range(11)]
            ax.plot(t, v, color=C[s], lw=2.3, marker="o", ms=4.5, mec="white", mew=0.7)
        first = float(history["P", "2000", "0"][key])
        last = float(scores["P", "2000"][target])
        ax.scatter(
            [t[0], t[-1]],
            [first, last],
            marker="D",
            s=47,
            color=INK,
            edgecolor="white",
            lw=0.8,
            zorder=4,
        )
        if key == "x_common_gain":
            ax.set_yscale("log")
            ax.set_ylim(0.16, 240)
            ax.set_yticks([0.2, 1, 5, 20, 100], ["0.2×", "1×", "5×", "20×", "100×"])
            ax.minorticks_off()
        else:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(0.2, 1.03)
    fig.legend(
        handles=[
            Line2D([], [], color=C[s], lw=3, label=n) for s, n in zip("PXM", NAMES[1:], strict=True)
        ]
        + [Line2D([], [], color=INK, marker="D", ls="", label="Gkeyll")],
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.04),
        frameon=False,
    )
    fig.text(
        0.035,
        0.025,
        "2,000 steps. The projected control and both changes use the same starting state and field solve.",
        size=10,
        color=MID,
    )
    save(fig, dest / "timing.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    args.dest.mkdir(exist_ok=False)
    plt.rcParams.update(
        {
            "text.color": INK,
            "font.size": 11,
            "axes.titlecolor": INK,
            "ytick.color": MID,
            "xtick.color": MID,
        }
    )
    for f in (response, transfer, space, timing):
        f(args.source, args.dest)


if __name__ == "__main__":
    main()
