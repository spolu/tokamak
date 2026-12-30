"""Paired grid and penalty tests at fixed physical Fourier mode."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PANELS = (("00194", "Negative triangularity", 11), ("00222", "Positive triangularity", 7))
MODES = (2, 7, 11)
COLORS = ("#597088", "#136c6a", "#ce501f")


def read(path):
    with (path / "gain.csv").open() as f:
        rows = list(csv.DictReader(f))
    keyed = {(r["run"], int(r["k"]), r["test"]): r for r in rows}
    if len(rows) != 68 or len(keyed) != 68:
        raise ValueError("Incomplete panel")
    return keyed


def draw(path, dest):
    rows = read(path)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.25), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.235, top=0.75, wspace=0.065)
    fig.text(0.028, 0.924, "What survives after 14 µs of fluid evolution?", weight="bold", fontsize=16)
    request = rows["00194", 2, "base"]["request"]
    power = {"sector": "0.167", "deck": "1.0"}[request]
    fig.text(
        0.03,
        0.864,
        f"Core target: {power} MW per species   /   initial relative perturbation 10⁻⁶   /   comparison runs, not unforced cold starts",
        color="#485866",
        fontsize=10,
    )
    labels = ("24", "48", "96", "¼ x", "¼ y", "¼ z", "Shift", "Seal")
    keys = ("base", "y48", "y96", "weak-x", "weak-y", "weak-z", "shift", "sealed")
    for ax, (sid, title, native) in zip(axes, PANELS, strict=True):
        ax.set_title(f"{title}   /   Gkeyll early peak k = {native}", fontsize=11, loc="left")
        ax.axhline(1, lw=1, ls="--", color="#596e7c")
        for j, (k, c) in enumerate(zip(MODES, COLORS, strict=True)):
            group = [rows[sid, k, label] for label in keys]
            xpos = np.arange(len(group)) + (j - 1) * 0.19
            val = np.array([float(r["gain"]) if r["gain"] else np.nan for r in group])
            if not all(np.isfinite(val) & (val > 0)):
                raise ValueError("Include explicit failure symbols before plotting incomplete runs")
            style = np.array([r["resolved"] == "1" for r in group])
            ax.scatter(xpos[style], val[style], s=40, c=c, label=f"k = {k}", zorder=3)
            ax.scatter(xpos[~style], val[~style], s=38, edgecolor=c, facecolor="none", lw=1.5, zorder=3)
        ax.axvspan(2.5, 5.5, color="#d8e6e9", alpha=0.38, lw=0)
        ax.set(yscale="log", xticks=range(8), xticklabels=labels, xlim=(-0.55, 7.55))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", lw=0.5, alpha=0.27)
        for x, t in ((1, "y cells"), (4, "Weaker damping"), (6.5, "Source / wall")):
            ax.text(
                x,
                -0.15,
                t,
                transform=ax.get_xaxis_transform(),
                ha="center",
                fontsize=9,
                color="#435564",
            )
    axes[0].set_ylabel("Electron density amplitude / initial amplitude", fontsize=10)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.50, 0.033),
        frameon=False,
        ncol=3,
        fontsize=9.5,
    )
    fig.text(
        0.033,
        0.023,
        "Dashed: no net change. Open symbols: final amplitude below the analysis threshold. All non-grid controls use 24 y cells.",
        color="#475965",
        fontsize=9,
    )
    fig.savefig(dest, dpi=160)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    draw(args.path, args.dest)
