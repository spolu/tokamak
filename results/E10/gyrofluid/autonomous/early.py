"""Native density fluctuations at each radius. No time averaging or spatial interpolation."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def draw(path, out):
    curves = rows(path / "rings.csv")
    cases = {r["run"]: r for r in rows(path / "timing.csv") if float(r["MW"]) == 1}
    peaks = {
        r["run"]: r
        for r in rows(path / "crossing.csv")
        if r["field"] == "ne" and float(r["threshold"]) == 1e-4
    }
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.084, right=0.975, bottom=0.158, top=0.828, wspace=0.07, hspace=0.39)
    fig.text(
        0.028,
        0.942,
        "Gkeyll  /  The first density disturbance is at the inner boundary",
        size=16.5,
        weight="bold",
        color="#112943",
    )
    fig.text(
        0.028,
        0.894,
        "Six 1 MW simulations   ·   binormal RMS at each radius, divided by reference density   ·   first 200 µs",
        size=11,
        color="#455b73",
    )
    cmap = plt.get_cmap("magma").copy()
    cmap.set_under("#030615")
    cmap.set_bad("#030615")
    for ax, sid in zip(
        axes.ravel(), ("00046", "00050", "00194", "00222", "00226", "00254"), strict=True
    ):
        case = cases[sid]
        data = [r for r in curves if r["run"] == sid]
        np.testing.assert_array_equal([int(r["frame"]) for r in data], np.arange(101))
        amp = np.array([[float(r[f"x{i}"]) for i in range(36)] for r in data])
        # Include the exactly symmetric start in the lowest display color.
        image = ax.imshow(
            amp.T,
            origin="lower",
            extent=(-1, 201, -4, 8),
            aspect="auto",
            cmap=cmap,
            norm=LogNorm(vmin=0.00001, vmax=1),
            interpolation="nearest",
        )
        ax.axhline(0, color="white", lw=0.9, ls=(0, (4, 4)), alpha=0.93)
        a, b = [float(case[k + "_us"]) for k in ("inner", "open")]
        ax.scatter(
            [a, b],
            [-4 + 1 / 3, 2 / 3],
            facecolors="none",
            edgecolors="#56f4f3",
            s=63,
            lw=1.6,
            zorder=3,
            clip_on=False,
        )
        ax.set_xticks(np.arange(0, 201, 40))
        ax.set_yticks([-4, 0, 4, 8])
        ax.tick_params(length=0, pad=5, colors="#42546a", labelsize=9.6)
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.set_title(
            f"{sid}   ·   κ {case['kappa']}   ·   δ {float(case['delta']):+.2f}",
            loc="left",
            fontsize=10.6,
            pad=7,
            color="#142940",
        )
        ax.set_title(
            f"k = {peaks[sid]['mode']}    /    lag {b - a:.0f} µs",
            loc="right",
            fontsize=10.1,
            pad=7,
            color="#42546a",
        )
    fig.text(
        0.024,
        0.493,
        "Distance from separatrix (cm)",
        rotation=90,
        ha="center",
        va="center",
        size=11,
        color="#283e54",
    )
    fig.text(0.527, 0.092, "Nominal age (µs)", ha="center", size=10.6, color="#283e54")
    cax = fig.add_axes((0.083, 0.048, 0.31, 0.015))
    cb = fig.colorbar(image, cax=cax, orientation="horizontal", extend="min")
    cb.ax.tick_params(length=0, labelsize=9)
    cb.set_ticks(
        [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1], labels=["0.001%", "0.01%", "0.1%", "1%", "10%", "100%"]
    )
    cb.minorticks_off()
    fig.text(
        0.45,
        0.051,
        "Cyan rings: first 1% crossing in the inner and open strips",
        fontsize=10.3,
        color="#263f59",
    )
    fig.text(
        0.45,
        0.021,
        "Dashed: separatrix   ·   k: dominant early binormal mode",
        fontsize=10.3,
        color="#263f59",
    )
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    draw(a.data, a.out)
