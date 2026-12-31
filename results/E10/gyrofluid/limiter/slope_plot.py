"""Post hoc short prefixes, same times only. All full growth intervals failed."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def draw(here):
    with (here / "prefix_scores.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["steps"] == "2000" and r["step"] == "50"]
    assert len(rows) == 6 and all(int(r["no_flags_yet"]) for r in rows)
    ink = "#172738"
    fig, ax = plt.subplots(figsize=(10.2, 4.85))
    fig.subplots_adjust(left=0.18, right=0.95, bottom=0.22, top=0.75)
    fig.text(
        0.028,
        0.915,
        "A slope from three averages tracks the measured-slope start",
        weight="bold",
        fontsize=16,
        color=ink,
    )
    fig.text(
        0.03,
        0.845,
        "Six moments   ·   amplitude at 50 ns / initial amplitude   ·   not a 2 µs endpoint or a Gkeyll comparison",
        fontsize=11,
        color=ink,
    )
    for i, r in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(4.5 - i, 5.5 - i, color="#f3f5f8")
        ax.plot([float(r["flat"]), float(r["radial"])], [5 - i, 5 - i], color="#b4c3ce", lw=1.5)
    y = np.arange(6)[::-1]
    ax.axvline(1, lw=0.9, ls="--", color="#63768b")
    for k, color, marker, label in [
        ("flat", "#bd5128", "o", "No common slope"),
        ("radial", "#393d75", "|", "Measured slope"),
        ("rule", "#147d87", "D", "Two-cell rule"),
    ]:
        v = [float(r[k]) for r in rows]
        ax.scatter(
            v,
            y,
            marker=marker,
            s=180 if k == "radial" else 41,
            color=color,
            lw=2.2 if k == "radial" else 0.5,
            label=label,
            zorder=4 if k == "radial" else 3,
        )
    ax.set_yticks(
        y,
        [f"{'NT' if r['run'] == '00194' else 'PT'}   {r['ny']}   k{r['k']}" for r in rows],
        fontsize=10,
        color=ink,
    )
    ax.set_ylim(-0.5, 5.5)
    ax.set_xlim(0.675, 1.08)
    ax.grid(axis="x", color="#d9e0e9", alpha=0.9)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=10)
    fig.text(
        0.03,
        0.025,
        "Both shapes, 24 and 48 binormal cells. No recorded screen failure yet at this clock. All these trajectories subsequently stopped.",
        fontsize=9,
        color=ink,
    )
    fig.savefig(here / "slopes.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).parent)
