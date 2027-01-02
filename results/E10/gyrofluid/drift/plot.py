"""Render the drift test and static diagnostics from aggregate CSVs only."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, PercentFormatter

INK = "#182f40"
MUTED = "#455b6a"
GRID = "#dce4e8"
RED = "#af393b"
BLUE = "#3566ab"
TEAL = "#006e61"
GOLD = "#ba7402"
COLORS = {"N": INK, "Z": MUTED, "C": BLUE, "S": TEAL, "K": GOLD}


def data(folder, name, **filters):
    with (folder / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items())]


def one(folder, name, key, **filters):
    (r,) = data(folder, name, **filters)
    return float(r[key])


def page(title, description):
    fig = plt.figure(figsize=(12, 5.9))
    fig.text(0.05, 0.903, title, weight="bold", size=18)
    fig.text(0.05, 0.84, description, color=MUTED, size=11)
    return fig


def grid(ax, axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.9)
    ax.tick_params(length=0, pad=6)


def finish(fig, out, name, note):
    fig.text(0.05, 0.042, note, color=MUTED, size=9.6)
    fig.savefig(out / (name + ".png"), dpi=165, facecolor="white")
    plt.close(fig)


def dynamics(folder, out):
    fig = page(
        "Removing the drift difference stops k11 growth",
        "Negative triangularity, 8 → 10 µs. Keeping only the velocity difference restores the inner peak by a narrow margin.",
    )
    left = fig.add_axes([0.19, 0.224, 0.285, 0.48])
    right = fig.add_axes([0.57, 0.224, 0.393, 0.48])
    grid(left)
    grid(right, "y")
    left.set_title("Amplitude gain · log scale", loc="left", pad=16)
    left.set_xscale("log")
    left.set_xlim(0.2, 410)
    left.set_ylim(-0.45, 4.52)
    left.set_yticks(
        range(5),
        [
            "Z    Neither",
            "C    Shared only",
            "N    Both (baseline)",
            "Gkeyll",
            "S    Difference only",
        ],
    )
    left.set_xticks([0.3, 1, 3, 10, 30, 100, 300], ["0.3", "1", "3", "10", "30", "100", "300"])
    left.xaxis.set_minor_locator(NullLocator())
    left.axvspan(0.2, 1, color="#f3f5f7", zorder=-3)
    left.axvline(1, lw=1, color=MUTED)
    for i, arm in enumerate("ZCNKS"):
        key = "kinetic_gain" if arm == "K" else "gain"
        for step, ms, fc in [("1000", 10, "white"), ("2000", 5.5, COLORS[arm])]:
            value = one(folder, "scores", key, scheme=arm if arm != "K" else "N", sub=step)
            left.plot(value, i, "o", mec=COLORS[arm], mew=1.5, mfc=fc, ms=ms)
        shift = -11 if value > 10 else 11
        left.annotate(
            f"{value:.2f}×" if value < 1 else f"{value:.1f}×",
            (value, i),
            xytext=(shift, 0),
            textcoords="offset points",
            ha="left" if shift > 0 else "right",
            va="center",
            color=COLORS[arm],
            bbox={"fc": "white", "ec": "none", "pad": 0.6},
            weight="bold",
            size=10,
        )
    left.set_xlabel("Below 1: the mode shrinks", labelpad=11)
    right.set_title("x0 share of power in the two cells", loc="left", pad=16)
    right.axhspan(0.5, 0.685, color="#edf6f1", zorder=-2)
    right.axhline(0.5, ls="--", color=MUTED, lw=1.2)
    for arm, label in [("N", "Baseline"), ("S", "Difference only")]:
        rows = data(folder, "history", scheme=arm, sub="2000")
        right.plot(
            [float(r["time_us"]) for r in rows],
            [float(r["x0_pair"]) for r in rows],
            "-o",
            color=COLORS[arm],
            lw=2.3,
            ms=4.5,
            label=label,
        )
    k = [r for r in rows if r["kinetic_x0_pair"]]
    right.scatter(
        [float(r["time_us"]) for r in k],
        [float(r["kinetic_x0_pair"]) for r in k],
        marker="D",
        color=GOLD,
        s=50,
        zorder=4,
        label="Gkeyll",
    )
    for val, color, vec in [
        (float(k[-1]["kinetic_x0_pair"]), GOLD, 12),
        (float(rows[-1]["x0_pair"]), TEAL, -16),
    ]:
        right.annotate(
            f"{val:.1%}",
            (10, val),
            xytext=(-3, vec),
            textcoords="offset points",
            color=color,
            ha="right",
            weight="bold",
        )
    right.set_xlim(7.95, 10.06)
    right.set_ylim(0.185, 0.683)
    right.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6])
    right.yaxis.set_major_formatter(PercentFormatter(1, 0))
    right.set_xticks([8, 8.5, 9, 9.5, 10])
    right.legend(
        loc="upper left",
        bbox_to_anchor=(-0.08, -0.115),
        ncol=3,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.35,
        fontsize=9.7,
    )
    finish(
        fig,
        out,
        "growth",
        "Left: 1,000 and 2,000 steps overlap. Right: time (µs); only the diamonds are kinetic observations. Green region: x0 stronger than x1.",
    )


def doses(folder, out):
    fig = page(
        "Small changes move growth and radial preference differently",
        "With ±10% changes, alignment responds 27× more to the second radial face than to mean advection.",
    )
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.097, right=0.952, wspace=0.31, top=0.70, bottom=0.235)
    for ax, key, title, ylim in [
        (left, "gain", "k11 amplitude gain", (63, 142)),
        (right, "q", "Common–opposite alignment q", (-0.887, -0.628)),
    ]:
        grid(ax, "y")
        ax.set_title(title, loc="left", pad=16)
        for arms, col, marker, label in [
            ("LNH", BLUE, "o", "Mean y advection"),
            ("RNT", RED, "s", "Second radial face"),
        ]:
            y = [one(folder, "scores", key, scheme=a, sub="2000") for a in arms]
            ax.plot([-1, 0, 1], y, marker=marker, color=col, lw=2.4, ms=6.7, label=label)
            for i, idx in enumerate([-1, 1]):
                value = y[2 * i]
                offset = 11 if (value > y[1]) else -18
                ax.annotate(
                    f"{value:.1f}×" if key == "gain" else f"{value:+.3f}",
                    (idx, value),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    weight="bold",
                    color=col,
                )
        ax.plot(0, y[1], "o", ms=7, color=INK)
        ax.set_xticks([-1, 0, 1], ["−10%", "Original", "+10%"])
        ax.set_xlim(-1.32, 1.32)
        ax.set_ylim(*ylim)
    left.yaxis.set_major_formatter("{x:.0f}×")
    left.legend(
        ncol=2, loc="upper left", bbox_to_anchor=(0.43, -0.151), frameon=False, columnspacing=2.8
    )
    finish(
        fig,
        out,
        "response",
        "Fine step shown. More positive q favors x0. All four variants still favor x1. Compare half the high-minus-low response, not the axis scales.",
    )


def stencil(folder, out):
    fig = page(
        "Correcting velocity alone leaves the rate error nearly unchanged",
        "Static diagnostics at 10 µs. Replace selected inputs to a single calculation, not to the evolving solver. Lower error is better.",
    )
    left = fig.add_axes([0.201, 0.23, 0.26, 0.455])
    right = fig.add_axes([0.685, 0.23, 0.27, 0.455])
    for ax in (left, right):
        grid(ax)
        ax.set_xlim(0, 0.745)
        ax.set_xticks([0, 0.2, 0.4, 0.6])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_ylim(-0.5, 4.5)
    left.set_title("Mean velocity error", loc="left", pad=18)
    right.set_title("Common-wave rate error", loc="left", pad=18)
    left.set_yticks(
        range(5), ["All charge", "Only x1", "Only x0", "Only x0 and x1", "No substitution"]
    )
    right.set_yticks(
        range(5),
        [
            "Velocity + slopes",
            "Only density slopes",
            "Only y-even density",
            "Only velocity",
            "No substitution",
        ],
    )

    def sources(key, region):
        return one(folder, "sources", key, sub="2000", mode="all", part="both", region=region)

    vals = [sources("remove_rel", region) for region in ("domain", "x1", "x0", "inner")] + [
        sources("total_rel", "domain")
    ]
    left.set_xlim(0, 1.035)
    left.set_xticks([0, 0.25, 0.5, 0.75, 1])
    other = [
        one(folder, "swaps", "rel_l2", sub="2000", frame="5", velocity=v, density=n, channel="c")
        for v, n in [
            ("kinetic", "odd"),
            ("model", "odd"),
            ("model", "even"),
            ("kinetic", "model"),
            ("model", "model"),
        ]
    ]
    for ax, err in [(left, vals), (right, other)]:
        for i, v in enumerate(err):
            color = INK if i == 4 else TEAL if i == 0 else BLUE if v < err[-1] else RED
            ax.barh(i, v, color=color, height=0.5)
            ax.annotate(
                f"{v:.1%}",
                (v, i),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                color=color,
                weight="bold",
            )
    left.set_xlabel("Charge replaced by Gkeyll’s", labelpad=13)
    right.set_xlabel("Inputs replaced by Gkeyll’s", labelpad=13)
    finish(
        fig,
        out,
        "stencil",
        "Left: error across both cells. Right: mean-advection contribution to the density sum, using the same fluid stencil. Slopes = y-odd coefficients.",
    )


def render(folder, out):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            **{"axes.spines." + side: False for side in ["top", "right", "bottom", "left"]},
        }
    )
    out.mkdir(exist_ok=True, parents=True)
    for f in (dynamics, doses, stencil):
        f(folder, out)


if __name__ == "__main__":
    import sys

    render(*map(Path, sys.argv[1:]))
