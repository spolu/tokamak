"""Draw the matched 200 µs endpoint comparison from aggregate CSVs only."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .plot import MODELS

HERE = Path(__file__).parent / "physics"
IDS = ("faft-zero-xl-400k", "faft-zero-xl-400k-moment13")
SITES = ("edge", "separatrix", "SOL")
INK, GRAY, GRID = "#142e47", "#435e70", "#dbe5ed"


def load(folder, table, model):
    with (folder / (table + ".csv")).open() as stream:
        return [
            r
            for r in csv.DictReader(stream)
            if r["checkpoint"] == model and r.get("group", "all") == "all"
        ]


def dots(ax, folder, table, signals, labels, value):
    key = "metric" if table == "power" else "flux"
    y = np.arange(12)[::-1]
    values = []
    for model in IDS:
        rows = load(folder, table, model)
        panel = {(r["site"], r[key]): float(r[value]) for r in rows if r["n"] == "16"}
        values.append([panel[s, k] for s in SITES for k in signals])
    ax.hlines(y, *values, lw=2, color="#a1b4c3")
    for series, (_, _, color) in zip(values, MODELS, strict=True):
        ax.scatter(series, y, color=color, s=48, edgecolors="white", lw=0.8, zorder=3)
    ax.set_yticks(y, labels * 3)
    for j, site in enumerate(("Edge", "Sep.", "SOL")):
        ax.text(-0.19, 9.5 - j * 4, site, transform=ax.get_yaxis_transform(), va="center", color=INK)
    for boundary in (3.5, 7.5):
        ax.axhline(boundary, color=GRID, lw=0.8)
    ax.set_ylim(-0.6, 11.6)
    ax.set_xlim(0, 1.05)
    ax.grid(axis="x", color=GRID)


def draw(folder):
    fig, grid = plt.subplots(2, 2, figsize=(12.8, 9.1), height_ratios=(0.76, 1))
    fig.subplots_adjust(left=0.115, right=0.96, top=0.815, bottom=0.117, wspace=0.36, hspace=0.53)
    fig.text(
        0.035,
        0.943,
        "FAFT zero-shift XL · 200 µs without solver updates",
        color=INK,
        fontsize=19,
        weight="bold",
    )
    handles = [Line2D([], [], lw=2.2, marker="o", color=c, label=name) for _, name, c in MODELS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.029, 0.924), ncols=2, frameon=False)
    corr, bad, power, transport = grid.flat
    titles = (
        "Electron density · fluctuation correlation",
        "Nonpositive electron parallel temperature",
        "Fluctuation power / Gkeyll · median ratio",
        "Signed transport · scaled mean absolute error",
    )
    for ax, title in zip(grid.flat, titles, strict=True):
        ax.set_title(title, fontsize=12, color=INK, weight="bold", loc="left", pad=10)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=GRAY, labelsize=10)
    for j, (model, (_, _, color)) in enumerate(zip(IDS, MODELS, strict=True)):
        rows = [r for r in load(folder, "horizon", model) if r["field"] == "elc_M0"]
        times = [int(r["lead_us"]) for r in rows]
        if times != [2, 4, 8, 16, 32, 64, 128, 200] or any(r["rho_n"] != "16" for r in rows):
            raise ValueError("Incomplete correlation panel")
        corr.plot(times, [float(r["median_rho"]) for r in rows], "o-", color=color, lw=2, ms=5)
        counts = {
            int(r["index"]): int(r["Tpar_e"])
            for r in load(folder, "invalid_support", model)
            if r["axis"] == "cell"
        }
        cells = np.arange(26, 36)
        pct = np.array([counts[i] for i in cells]) / (16 * 100 * 24 * 16)
        bad.bar(cells + (j - 0.5) * 0.39, pct, width=0.38, color=color)
    corr.set_xscale("log", base=2)
    corr.set_xticks(times, times)
    corr.set_xlabel("Forecast lead (µs)", color=GRAY)
    corr.axhline(0.5, ls="--", color=GRAY, lw=1)
    corr.set_ylim(-0.1, 1.05)
    corr.set_yticks([0, 0.25, 0.5, 0.75, 1])
    corr.grid(color=GRID, lw=0.8)
    bad.set_xticks(cells)
    bad.yaxis.set_major_formatter(PercentFormatter(1))
    bad.grid(axis="y", color=GRID, lw=0.8)
    bad.set_xlabel("Outer radial cell · fraction of all samples in that cell", color=GRAY)
    dots(
        power,
        folder,
        "power",
        ("ne_rms", "phi_rms", "E_y", "E_t"),
        ["nₑ", "φ", "Eᵧ", "Eₜ"],
        "median_power_ratio",
    )
    power.axvline(1, color=GRAY, lw=1.1, ls="--")
    dots(
        transport,
        folder,
        "transport",
        ("Gammae", "Gammai", "Qe", "Qi"),
        ["Γₑ", "Γᵢ", "Qₑ", "Qᵢ"],
        "scaled_mae",
    )
    power.set_xlabel("1 = matched power", color=GRAY)
    transport.set_xlabel("0 = exact signed flux", color=GRAY)
    fig.text(
        0.034,
        0.024,
        "16 matched validation runs · 400k endpoints. Eᵧ and Eₜ: binormal and temporal E×B energy. Flux errors use fixed training scales.",
        fontsize=10,
        color=GRAY,
    )
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, default=HERE, nargs="?")
    draw(cli.parse_args().folder)
