"""Paired amplitude and phase for measured-density-slope trajectories."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

CASES = (
    ("00194", 24, 4, 11),
    ("00194", 48, 4, 11),
    ("00194", 48, 4, 22),
    ("00222", 24, 6, 7),
    ("00222", 48, 6, 7),
    ("00222", 48, 5, 22),
)
INK = "#193147"
COLORS = {4: "#006A80", 6: "#AD4B18"}
BG = "#E3EFE6"


def rows(src, name):
    with (src / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def case(row):
    return row["run"], int(row["ny"]), int(row["frame"]), int(row["k"])


def growth(src, dest):
    attempts = rows(src, "gains")
    screen = {
        (r["run"], r["ny"], r["frame"], r["arm"], r["moments"], r["steps"]): int(r["screen_pass"])
        for r in rows(src, "runs")
    }
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#98A4AE",
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "font.family": "DejaVu Sans",
        }
    )
    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(11.4, 7.4), sharex=True, gridspec_kw={"height_ratios": [1.8, 1]}, layout=None
    )
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.17, top=0.81, hspace=0.095)
    fig.text(0.055, 0.949, "Can the fluid amplify the same density waves?", size=20, weight="bold")
    fig.text(
        0.055,
        0.904,
        "Measured radial slopes  ·  2 µs from a kinetic perturbation  ·  fixed binormal modes",
        size=12,
    )
    target = []
    for i, c in enumerate(CASES):
        group = [r for r in attempts if r["arm"] == "radial" and case(r) == c]
        assert len(group) == 4
        low, high, ref = [float(group[0][q]) for q in ("min_gain", "max_gain", "ref_gain")]
        target.append(ref)
        ax.fill_between([i - 0.42, i + 0.42], [low] * 2, [high] * 2, color=BG, zorder=1)
        ax.plot([i - 0.42, i + 0.42], [ref] * 2, color=INK, lw=2, zorder=2)
        ax.text(i, high * 1.12, f"{ref:.1f}×", ha="center", va="bottom", weight="bold", size=10)
        for r in group:
            d, n = int(r["moments"]), int(r["steps"])
            good = screen[tuple(r[k] for k in ("run", "ny", "frame", "arm", "moments", "steps"))]
            x = i + (-0.17 if d == 4 else 0.17) + (-0.058 if n == 1000 else 0.058)
            if not r["gain"]:
                ax.text(
                    x,
                    0.025,
                    "–",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="center",
                    color=COLORS[d],
                )
                continue
            for panel, k in [(ax, "gain"), (bx, "cosine")]:
                if not r[k]:
                    continue
                panel.plot(
                    x,
                    float(r[k]),
                    marker=("o" if good else "X"),
                    markersize=9,
                    ls="none",
                    markeredgewidth=1.6,
                    markeredgecolor=COLORS[d],
                    markerfacecolor=COLORS[d] if n == 2000 else "white",
                    zorder=4,
                )
    for panel in [ax, bx]:
        panel.set_xlim(-0.52, len(CASES) - 0.48)
        panel.tick_params(axis="both", length=0, pad=7)
        panel.axvline(2.5, lw=1, color="#B2BFCB", zorder=0)
        panel.grid(axis="y", color="#DDE4EB", zorder=0)
        panel.set_axisbelow(True)
    ax.set_yscale("log")
    gains = [float(r["gain"]) for r in attempts if r["arm"] == "radial" and r["gain"]]
    ax.set_ylim(
        min([0.5] + [v * 0.65 for v in gains]), max([3.9 * max(target)] + [v * 1.35 for v in gains])
    )
    ax.axhline(1, ls="--", color="#758392", lw=1)
    ax.set_ylabel("Amplitude gain  (log scale)")
    bx.set_ylim(-1.06, 1.06)
    bx.set_ylabel("Signed spatial cosine")
    bx.axhline(0, color="#98A4AE", lw=1)
    bx.set_yticks([-1, -0.5, 0, 0.5, 1])
    bx.set_xticks(
        np.arange(len(CASES)),
        [f"{'NT' if s == '00194' else 'PT'}  ·  Ny {ny}\nk = {k}" for s, ny, _, k in CASES],
    )
    fig.legend(
        handles=[
            Line2D([], [], color=INK, lw=2, label="Gkeyll"),
            Patch(color=BG, label="Target band"),
            *[
                Line2D([], [], marker="o", ls="none", color=c, label=f"{d} moments")
                for d, c in COLORS.items()
            ],
            Line2D([], [], marker="o", markerfacecolor="white", ls="none", color=INK, label="≈2 ns"),
            Line2D([], [], marker="o", ls="none", color=INK, label="≈1 ns"),
            Line2D([], [], marker="X", ls="none", color=INK, label="Flagged"),
        ],
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.045, 0.884),
        ncol=7,
        handlelength=1.5,
        columnspacing=1.25,
        fontsize=10,
    )
    fig.text(
        0.055,
        0.036,
        "Cosine compares complex mode vectors over x and z. Both time steps must pass the physical and gain tests.",
        size=10,
    )
    fig.savefig(dest / "growth.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    growth(*map(Path, sys.argv[1:]))
