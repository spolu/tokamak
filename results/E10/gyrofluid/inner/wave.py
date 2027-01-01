"""Which wave grows? Use the same cold frames for both power and location."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

INK = "#17323a"
FAINT = "#dce4e4"
GREEN = "#007769"
BLUE = "#3957b0"
ORANGE = "#b7480c"


def load(folder, name):
    with (folder / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if r["arm"] == "cold" and r["scheme"] == "V"]


def draw(folder, dest):
    waves = load(folder, "spectrum")
    place = load(folder, "location")
    timing = load(folder, "runs")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
        }
    )
    fig = plt.figure(figsize=(11.4, 8.35))
    fig.text(
        0.067,
        0.936,
        "The cold fluid grows the wrong wave before the repair starts",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.067,
        0.89,
        "Electron density fluctuation power · 24 binormal cells · each spectrum sums to 100%",
        fontsize=11,
    )
    handles = [
        Patch(color=c, label=t)
        for c, t in ((INK, "Gkeyll"), (GREEN, "V · 1,000 steps"), (BLUE, "V · 2,000 steps"))
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(0.057, 0.878),
        frameon=False,
        columnspacing=2.7,
    )
    for i, (sid, name) in enumerate([("00194", "NT"), ("00222", "PT")]):
        x0 = 0.098 + 0.464 * i
        ax = fig.add_axes((x0, 0.546, 0.378, 0.21))
        bx = fig.add_axes((x0, 0.14, 0.378, 0.213))
        samples = [r for r in place if r["run"] == sid]
        last = min(max(int(m["frame"]) for m in samples if m["sub"] == sub) for sub in ("1000", "2000"))
        spectrum = [r for r in waves if r["run"] == sid and int(r["frame"]) == last]
        assert len(spectrum) == 24 and all(int(v["physical"]) == 1 for v in spectrum)
        idx = np.arange(1, 13)
        for step, metric, off, col in [
            ("1000", "ref_share", -0.25, INK),
            ("1000", "share", 0, GREEN),
            ("2000", "share", 0.25, BLUE),
        ]:
            rows = [r for r in spectrum if r["sub"] == step]
            assert list(map(int, (r["k"] for r in rows))) == list(idx)
            shares = np.array([float(v[metric]) for v in rows])
            np.testing.assert_allclose(shares.sum(), 1.0)
            ax.bar(idx + off, shares, width=0.24, color=col)
            if metric == "ref_share":
                k = int(shares.argmax()) + 1
                ax.text(k - 0.25, shares.max() + 0.044, f"k{k}", ha="center", color=col, weight="bold")
        ax.text(4.12, 1.05, "k4", ha="center", color=GREEN, weight="bold")
        clock = float(spectrum[0]["time_us"])
        ax.set_title(f"{name}   /   last common snapshot · {clock:.3f} µs", loc="left", pad=11)
        ax.set_xticks(idx)
        ax.set_xlim(0.38, 12.62)
        ax.set_ylim(0, 1.15)
        ax.set_xlabel("Binormal mode k")
        for step, prefix, col, marker in [
            ("1000", "ref_", INK, "o"),
            ("1000", "", GREEN, "o"),
            ("2000", "", BLUE, "x"),
        ]:
            rows = [r for r in samples if r["sub"] == step and 3 <= int(r["frame"]) <= last]
            assert min(float(r[prefix + "rms"]) for r in rows) > 1.0e-13
            bx.plot(
                [float(r["time_us"]) for r in rows],
                [float(r[prefix + "x01"]) for r in rows],
                marker=marker,
                ms=7 if col == GREEN else 6,
                mfc="white" if col == GREEN else col,
                color=col,
                lw=1.6,
                mew=1.5,
                ls="--" if col == BLUE else "-",
            )
        first = [float(r["first_inner_us"]) for r in timing if r["run"] == sid]
        assert min(first) > float(rows[0]["time_us"]) and max(first) - min(first) < 0.002
        bx.axvline(first[0], color=ORANGE, ls=":", lw=1.4)
        bx.text(first[0] + 0.20, 0.575, f"First repair\n{first[0]:.3f} µs", color=ORANGE, fontsize=9.8)
        bx.set_title(f"{name}   /   share in inner cells x0 and x1", loc="left", pad=12)
        bx.set_xlim(5.5, 16.5)
        bx.set_ylim(0, 1.04)
        bx.set_xticks(np.arange(6, 17, 2))
        bx.set_xlabel("Simulation time (µs)")
        for a in (ax, bx):
            a.set_yticks([0, 0.25, 0.5, 0.75, 1])
            a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            a.set_axisbelow(True)
            a.grid(axis="y", color=FAINT)
            a.tick_params(length=0, pad=6)
    fig.text(
        0.067,
        0.42,
        "By 6 µs, k4 already holds 84–98% of fluid power. Gkeyll fluctuations concentrate closer to the boundary.",
        size=11,
        weight="bold",
    )
    fig.text(
        0.067,
        0.037,
        "Cold starts only. Power shares describe shape, not amplitude. Last common samples precede the solver stops.",
        color=INK,
        size=10,
    )
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    draw(*map(Path, sys.argv[1:]))
