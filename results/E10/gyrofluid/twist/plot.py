"""Plot the prespecified 4 µs signed responses and spatial marginals from aggregate tables."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter

INK = "#142d39"
MUTED = "#455b62"
GRID = "#dfe6e2"
C, N, R = "#a13740", "#006c64", "#4465aa"
SHAPES = [("00194", "Negative triangularity", 11), ("00222", "Positive triangularity", 7)]
STYLE = {
    "C": (C, "o", "Original field"),
    "N": (N, "s", "Shared radial nodes"),
    "R": (R, "^", "Reverse overwrite"),
}


def primary(folder, name):
    with (folder / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if r["factor"] == "1" and r["sub"] == "1000"]


def figure(title, subtitle, schemes):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
        }
    )
    fig = plt.figure(figsize=(11.6, 7.6))
    fig.text(0.055, 0.93, title, fontsize=18, weight="bold")
    fig.text(0.055, 0.884, subtitle, fontsize=11, color=MUTED)
    handles = [
        Line2D([], [], lw=2.3, color=c, marker=m, ms=6, label=l)
        for c, m, l in (STYLE[s] for s in schemes)
    ]
    fig.legend(
        handles=handles,
        ncol=len(schemes),
        loc="upper left",
        bbox_to_anchor=(0.045, 0.861),
        frameon=False,
        fontsize=11,
    )
    return fig


def axis(fig, col, row, name, unit):
    ax = fig.add_axes(
        (0.096 + 0.477 * col, 0.493 if row == 0 else 0.17, 0.382, 0.246 if row == 0 else 0.212)
    )
    ax.tick_params(pad=6, length=0)
    ax.grid(axis="y", color=GRID, lw=0.85)
    ax.set_axisbelow(True)
    if row == 0:
        ax.set_title(name, loc="left", size=12, pad=14)
    ax.set_ylabel(unit, labelpad=10)
    return ax


def line(ax, s, x, y):
    color, marker, _ = STYLE[s]
    ax.plot(
        x,
        y,
        color=color,
        lw=2.1,
        marker=marker,
        ms=5 if s != "C" else 6.5,
        mfc=color if s != "C" else "white",
        mec=color,
        mew=1.5 if s == "C" else 0.8,
        clip_on=False,
    )


def gains(src, dest):
    data = primary(src, "quarters")
    fig = figure(
        "A shared shift cuts k4 growth without suppressing the target modes",
        "Electron density amplitude relative to its own seed  ·  Same plasma transport, different field interpolation",
        "CN",
    )
    for col, (sid, name, k) in enumerate(SHAPES):
        for row, mode in enumerate((4, k)):
            ax = axis(fig, col, row, name, f"k{mode} gain")
            ax.set_xlim(0, 4.14)
            ax.set_xticks(range(5))
            ax.axhline(1, lw=1, color="#88999c")
            if row == 0:
                ax.set_yscale("log")
                ax.set_ylim(0.47, 3000)
                ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
                ax.yaxis.set_minor_locator(NullLocator())
            else:
                ax.set_ylim(0.16, 1.08)
                ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1])
                ax.set_xlabel("Time from seed (µs)", labelpad=7)
            end = {}
            for s in "CN":
                values = [
                    v for v in data if v["run"] == sid and int(v["k"]) == mode and v["scheme"] == s
                ]
                assert [int(r["quarter"]) for r in values] == list(range(9))
                y = [float(r["gain"]) for r in values]
                x = [float(r["time_us"]) for r in values]
                line(ax, s, x, y)
                end[s] = y[-1]
            if row == 0:
                text = f"{end['C'] / end['N']:,.0f}× lower k4 gain"
                ax.text(0.028, 0.88, text, transform=ax.transAxes, size=12, weight="bold", color=N)
                ax.text(
                    0.028,
                    0.72,
                    f"{end['C']:,.2f} → {end['N']:.3f}",
                    transform=ax.transAxes,
                    fontsize=11,
                )
            else:
                x0 = 0.035 if col else 0.485
                y0 = 0.15 if col else 0.76
                ax.text(
                    x0,
                    y0,
                    f"k{mode}:  {end['C']:.3f} → {end['N']:.3f}  ({end['N'] / end['C'] - 1:+.1%})",
                    transform=ax.transAxes,
                    size=11,
                    weight="bold",
                    color=INK,
                )
    fig.text(
        0.055,
        0.047,
        "Top: logarithmic scale. Bottom: linear scale. The targets are fluid waves at the Gkeyll peak wavenumbers, not kinetic measurements.",
        size=10,
        color=MUTED,
    )
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


def locations(src, dest):
    data = [r for r in primary(src, "marginals") if r["frame"] == "2" and r["k"] == "4"]
    fig = figure(
        "The k4 peak follows the end that receives the copied field",
        "Share of each response’s own k4 power after 4 µs  ·  Equal cell weights, no phase or position adjustment",
        "CRN",
    )
    for col, (sid, name, _) in enumerate(SHAPES):
        for row, dim in enumerate(("z", "x")):
            ax = axis(fig, col, row, name, "Power share")
            ax.set_xlim(-0.4, 15.4 if not row else 35.4)
            ax.set_ylim(0, 0.78 if not row else 0.6)
            ax.yaxis.set_major_locator(FixedLocator(np.arange(0, 0.8 if not row else 0.61, 0.2)))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if not row:
                ax.set_xticks([0, 3, 6, 9, 12, 15], ["z0", "3", "6", "9", "12", "z15"])
            else:
                ax.set_xticks([0, 3, 6, 9, 12, 18, 24, 30, 35])
                ax.set_xlabel("Radial cell x", labelpad=7)
                ax.axvspan(11.5, 35.4, color="#f2f5f4", zorder=-1)
                ax.text(22, 0.455, "Open field lines", ha="center", color=MUTED)
            for s in "CRN":
                v = [r for r in data if r["run"] == sid and r["scheme"] == s and r["axis"] == dim]
                x = [int(r["cell"]) for r in v]
                y = [float(r["share"]) for r in v]
                assert x == list(range(36 if row else 16)) and np.isclose(sum(y), 1)
                line(ax, s, x, y)
                if not row and s in "CR":
                    peak = int(np.argmax(y))
                    assert peak == (0 if s == "C" else 15)
                    ax.annotate(
                        f"{y[peak]:.1%}",
                        (peak, y[peak]),
                        xytext=(10 if not peak else -10, 0),
                        textcoords="offset points",
                        ha="left" if not peak else "right",
                        va="center",
                        weight="bold",
                        color=STYLE[s][0],
                    )
    fig.text(
        0.055,
        0.047,
        "Top: parallel cells along the field. Bottom: radius. Each curve sums to 100%; a large local share need not mean a large absolute signal.",
        size=10,
        color=MUTED,
    )
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


def draw(src, dest):
    checks = [r for r in primary(src, "responses") if r["frame"] == "2" and r["scheme"] in "CRN"]
    assert len(checks) == 12 and all(r["usable"] == "1" for r in checks)
    gains(src, dest / "gain.png")
    locations(src, dest / "location.png")


if __name__ == "__main__":
    import sys

    draw(*map(Path, sys.argv[1:]))
