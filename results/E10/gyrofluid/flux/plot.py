"""Render the NT face contrasts, number budget and post hoc pair diagnostic from CSVs."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter

INK = "#182f40"
MUTED = "#455b6a"
GRID = "#dce4e8"
RED = "#ae3a3f"
BLUE = "#3566ab"
TEAL = "#006e61"
GOLD = "#c57c0b"
ARMS = "NIOXYMDB"
NAMES = [
    "N   Original",
    "I     First radial face",
    "O   Second radial face",
    "X   Both radial faces",
    "Y   Binormal faces",
    "M   Radial + binormal",
    "D   Half radial penalty",
    "B   Half binormal penalty",
]
COLORS = {"N": INK, "I": RED, "O": BLUE, "X": BLUE, "Y": BLUE, "M": BLUE, "D": TEAL, "B": TEAL}


def data(folder, name, **filters):
    with (folder / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items())]


def ordered(rows, sub, key):
    return np.array(
        [float(r[key]) for s in ARMS for r in rows if r["scheme"] == s and r["sub"] == sub]
    )


def page(height, title, description):
    fig = plt.figure(figsize=(11.8, height))
    fig.text(0.05, 1 - 0.48 / height, title, weight="bold", size=18)
    fig.text(0.05, 1 - 0.82 / height, description, color=MUTED, size=11)
    return fig


def grid(ax, axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.9)
    ax.tick_params(length=0, pad=6)


def finish(fig, out, name, note):
    fig.text(0.05, 0.2 / fig.get_figheight(), note, color=MUTED, size=9.6)
    fig.savefig(out / (name + ".png"), dpi=165, facecolor="white")
    plt.close(fig)


def contrast(folder, out):
    rows = data(folder, "scores")
    assert len(rows) == 16 and all(r["paired"] == "1" for r in rows)
    fig = page(
        6.45,
        "One radial interface changes k11 growth almost tenfold",
        "Negative triangularity, 8 → 10 µs. No change puts the most power in the innermost cell or beats persistence.",
    )
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.15, 1, 1]})
    fig.subplots_adjust(left=0.218, right=0.966, top=0.707, bottom=0.17, wspace=0.24)
    y = np.arange(8)[::-1]
    for i, (ax, key, title, target) in enumerate(
        zip(
            axes,
            ["gain", "x0_share", "cosine"],
            ["Amplitude gain", "Inner share of k11", "Signed cosine"],
            ["kinetic_gain", "kinetic_x0_share", "persistence_cosine"],
            strict=True,
        )
    ):
        grid(ax)
        ax.set_ylim(-0.5, 7.5)
        ax.set_yticks(y, NAMES if not i else [""] * 8)
        if not i:
            ax.set_xscale("log")
            ax.set_xlim(34, 1800)
            ax.xaxis.set_major_locator(FixedLocator([50, 100, 200, 500, 1000]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticks([50, 100, 200, 500, 1000], ["50", "100", "200", "500", "1,000"])
        elif i == 1:
            ax.set_xlim(0.17, 0.58)
            ax.set_xticks([0.2, 0.3, 0.4, 0.5])
            ax.xaxis.set_major_formatter(PercentFormatter(1))
        else:
            ax.set_xlim(0.65, 0.975)
            ax.set_xticks([0.7, 0.8, 0.9])
            ax.xaxis.set_major_formatter("{x:.1f}")
        ax.set_title(title, pad=18)
        ref = float(rows[0][target])
        label = ["Gkeyll 148×", "Gkeyll 53.7%", "Held wave 0.928"][i]
        ax.axvline(ref, ls="--", color=GOLD, lw=1.6)
        ax.text(
            0.5,
            -0.172,
            label,
            ha="center",
            transform=ax.transAxes,
            color="#875403",
            weight="bold",
            size=10,
        )
        ax.axhspan(5.55, 6.45, color="#fcf1ec", zorder=-2)
        ax.axhline(1.5, color=GRID)
        if not i:
            ax.tick_params(axis="y", pad=17)
        for j, s in enumerate(ARMS):
            val = ordered(rows, "2000", key)[j]
            coarse = ordered(rows, "1000", key)[j]
            ax.plot(coarse, y[j], marker="o", ms=9, mfc="white", mec=COLORS[s], mew=1.2)
            ax.plot(val, y[j], marker="o", ms=5, color=COLORS[s])
            text = [f"{val:,.1f}×", f"{val:.1%}", f"{val:.3f}"][i]
            to_left = (i == 0 and (70 < val < 150 or val > 700)) or (i == 2 and val > 0.85)
            shift = -11 if to_left else 11
            ax.annotate(
                text,
                (val, y[j]),
                xytext=(shift, 0),
                textcoords="offset points",
                ha="left" if shift > 0 else "right",
                va="center",
                color=COLORS[s],
                weight="bold" if s in "IN" else "normal",
                size=9.5,
            )
    fig.text(
        0.05,
        0.797,
        "I, O, X, Y, M: multiply after tracing to the face.     D, B: change only the indicated jump penalty.",
        color=MUTED,
        fontsize=10,
    )
    finish(
        fig,
        out,
        "contrast",
        "Circles: 1,000 steps. Dots and labels: 2,000 steps. Marks overlap. The inner share uses k11 power across the full domain.",
    )


def pair(folder, out):
    rows = data(folder, "pair", sample="end", weights="mean")
    fig = page(
        6.4,
        "The weaker part of k11 selects the stronger cell",
        "At 10 µs the two cells fluctuate nearly in opposition. Swap one part of the final wave at a time, without evolving it.",
    )
    top = fig.add_axes([0.075, 0.575, 0.34, 0.19])
    low = fig.add_axes([0.075, 0.217, 0.34, 0.19])
    right = fig.add_axes([0.552, 0.218, 0.41, 0.544])
    for ax in (top, low, right):
        grid(ax)
    n = next(r for r in rows if r["scheme"] == "N" and r["sub"] == "2000")
    opposite = np.array([float(n[k]) for k in ("opposite_ref_share", "opposite_share")])
    near = 1 - opposite
    top.set_title("Power in the pair", loc="left", pad=13)
    top.set_xlim(0, 1)
    top.set_xticks([0, 0.25, 0.5, 0.75, 1])
    top.xaxis.set_major_formatter(PercentFormatter(1))
    top.barh([1, 0], opposite, color=BLUE, height=0.64)
    top.barh([1, 0], near, left=opposite, color=TEAL, height=0.64)
    for i, label in enumerate(["Gkeyll", "N"]):
        top.text(
            0.035,
            1 - i,
            f"{label}   {opposite[i]:.2%} opposite",
            ha="left",
            va="center",
            color="white",
            weight="bold",
            fontsize=10.4,
        )
    top.set_yticks([])
    top.legend(
        handles=[Patch(color=BLUE, label="Opposite"), Patch(color=TEAL, label="Common")],
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(-0.03, -0.20),
        frameon=False,
        fontsize=9.6,
    )
    low.set_title("Cosine between the two parts", loc="left", pad=10)
    low.set_xlim(-1, 1)
    low.set_xticks([-1, -0.5, 0, 0.5, 1])
    low.set_yticks([])
    low.axvline(0, color=INK, lw=1)
    for y, key, color, label in [
        (1, "kinetic_cd_cos", TEAL, "Gkeyll"),
        (0, "model_cd_cos", RED, "N"),
    ]:
        val = float(n[key])
        low.barh(y, val, height=0.59, color=color)
        low.text(
            max(0, val) + 0.055,
            y,
            f"{label}  {val:+.3f}",
            va="center",
            weight="bold",
            color=color,
            size=10,
        )
    low.set_xlabel("Negative favors x1; positive favors x0")
    right.set_title("Inner share of two-cell power", loc="left", pad=14)
    right.set_xlim(0.10, 0.71)
    right.set_ylim(-0.55, 7.65)
    right.set_yticks(np.arange(8)[::-1], list(ARMS))
    right.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    right.xaxis.set_major_formatter(PercentFormatter(1))
    right.axvspan(0.5, 0.71, color="#e7f3ed", zorder=-3)
    right.axvline(0.5, lw=1.1, color=INK)
    right.axvline(float(n["kinetic_x0_pair"]), color=GOLD, lw=1.5, ls="--")
    for col, c, marker, label in [
        ("model_x0_pair", INK, "o", "Model"),
        ("model_c_kinetic_d", BLUE, "^", "Swap opposite"),
        ("kinetic_c_model_d", TEAL, "s", "Swap common"),
    ]:
        right.scatter(
            ordered(rows, "2000", col),
            np.arange(8)[::-1],
            color=c,
            s=49,
            marker=marker,
            label=label,
        )
    right.legend(
        loc="upper left",
        bbox_to_anchor=(-0.08, -0.095),
        frameon=False,
        fontsize=9.4,
        ncol=3,
        handletextpad=0.2,
        columnspacing=0.8,
    )
    finish(
        fig,
        out,
        "pair",
        "N: shared nodes. Green region: x0 stronger. Dashed line: Gkeyll. All eight arms shown at 2,000 steps; same cell wins at 1,000.",
    )


def balance(folder, out):
    fig = page(
        5.8,
        "Large opposing fluxes leave a small k11 signal",
        "Original shared-node model, 2,000 steps. Each contribution is projected onto the measured change in that cell.",
    )
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.119, right=0.963, top=0.71, bottom=0.217, wspace=0.31)
    grid(left)
    grid(right, axis="y")
    left.set_title("Contribution along the Gkeyll change", loc="left", pad=14)
    terms = data(folder, "terms", sub="2000", scheme="N")
    y = np.arange(5)[::-1]
    for x, color, label in [("0", TEAL, "x0 · inner"), ("1", BLUE, "x1 · second")]:
        t = {int(r["term"]): float(r["kinetic_re"]) for r in terms if r["x"] == x}
        xs = [
            sum(t[i] for i in idx)
            for idx in (range(24), range(24, 32), range(32, 48), (48, 49), (50,))
        ]
        np.testing.assert_allclose(sum(xs[:-1]), xs[-1], atol=2e-10)
        yy = y + (0.17 if x == "0" else -0.17)
        left.barh(yy, xs, height=0.3, color=color, label=label)
        for i, v in enumerate(xs):
            left.text(
                v + (0.26 if v >= 0 else -0.26),
                yy[i],
                ("0" if v == 0 else f"{v:+.4f}" if abs(v) < 0.005 else f"{v:+.2f}"),
                color=color,
                ha="left" if v >= 0 else "right",
                va="center",
                fontsize=9,
            )
    left.axvline(0, color=INK, lw=1)
    left.axhline(0.5, color=GRID)
    left.set_xlim(-10.8, 10.8)
    left.set_xticks([-10, -5, 0, 5, 10])
    left.set_yticks(y, ["Radial", "Binormal", "Parallel", "Loss + source", "Total"])
    left.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.116))
    right.set_title("Inner share of two-cell k11 power", loc="left", pad=14)
    rows = data(folder, "progress", sub="2000")
    pairs = data(folder, "pair", sub="2000", weights="mean", sample="end")
    right.axhline(0.5, color=MUTED, lw=1, ls=":")
    for arm, color in [("N", INK), ("I", RED)]:
        series = [r for r in rows if r["scheme"] == arm]
        clock = [float(r["time_us"]) for r in series]
        p = [float(r["x0_pair_share"]) for r in series]
        start = p[0] - float(series[0]["share_change"])
        clock0 = clock[0] - (clock[1] - clock[0])
        right.plot(
            [clock0, *clock],
            [start, *p],
            "-o",
            color=color,
            lw=2,
            ms=4.5,
            label="N · original" if arm == "N" else "I · first face",
        )
    right.scatter(
        [clock0, clock[-1]],
        [start, float(pairs[0]["kinetic_x0_pair"])],
        marker="D",
        s=49,
        color=GOLD,
        zorder=3,
        label="Gkeyll",
    )
    right.set_xlim(7.93, 10.08)
    right.set_xticks([8, 8.5, 9, 9.5, 10])
    right.set_ylim(0.19, 0.686)
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(-0.06, -0.116),
        ncol=3,
        handlelength=1.6,
        handletextpad=0.4,
        columnspacing=1.05,
        fontsize=9.6,
    )
    finish(
        fig,
        out,
        "balance",
        "Left: 1 = measured increment along its own direction. Right: time (µs); only the two gold points are kinetic measurements.",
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
    for f in (contrast, pair, balance):
        f(folder, out)


if __name__ == "__main__":
    import sys

    render(*map(Path, sys.argv[1:]))
