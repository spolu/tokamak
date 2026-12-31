"""Render both fixed-mode growth challenges from the aggregate comparison table."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

INK, NT, PT = "#17334b", "#006c76", "#b04924"


def draw(path, out):
    with (path / "comparison.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["test"] == "growth"]
    mpl.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#9faebb",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7), sharey=True)
    fig.subplots_adjust(left=0.116, right=0.978, top=0.75, bottom=0.23, wspace=0.22)
    fig.text(
        0.028,
        0.927,
        "Gkeyll amplifies the mode. All four fluid models damp it.",
        weight="bold",
        size=17,
    )
    fig.text(
        0.028,
        0.855,
        "Electron density amplitude after one native interval  /  amplitude at initialization",
        size=12,
    )
    for ax, sid, title, color in zip(
        axes,
        ("00194", "00222"),
        ("NT   ·   k = 11   ·   8–10 µs", "PT   ·   k = 7   ·   12–14 µs"),
        (NT, PT),
        strict=True,
    ):
        part = [r for r in rows if r["run"] == sid]
        gain = {(int(v["moments"]), int(v["steps"])): float(v["gain"]) for v in part}
        (truth,) = {float(v["ref_gain"]) for v in part}
        ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=12)
        ax.set_xscale("log")
        ax.set_xlim(0.015, 560)
        ax.set_xticks([0.03, 0.1, 1, 10, 100], [".03", ".1", "1", "10", "100"])
        ax.minorticks_off()
        ax.grid(axis="x", color="#e2e8ef")
        ax.axvline(1, lw=1.5, color="#75889b", ls="--")
        ax.set_ylim(-0.6, 4.6)
        ax.set_yticks(np.arange(5), ["12", "9", "6", "4", "Gkeyll"])
        ax.tick_params(length=0, pad=7)
        for i, k in enumerate((12, 9, 6, 4, 0)):
            g = gain[k, 500] if k else truth
            c = color if k else INK
            ax.plot([1, g], [i, i], color=c, lw=2.2, solid_capstyle="round")
            ax.scatter(g, i, s=68, marker="o" if k else "D", color=c, zorder=3)
            x = 1.7 if k else 0.6
            ax.text(
                x,
                i,
                f"{g:.4f}×" if k else f"{g:.1f}×",
                ha="left" if k else "right",
                va="center",
                color=c,
                weight="bold",
            )
    axes[0].set_ylabel("Moments per species", labelpad=9)
    fig.text(
        0.028,
        0.047,
        "1 = no change. Steps ≈ 4 ns. Doubling the step changes each gain by less than 0.64%.",
        size=10,
    )
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    draw(Path(__file__).parent, p.parse_args().out)
