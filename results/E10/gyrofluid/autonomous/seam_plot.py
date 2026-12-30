"""Aggregate representation only. No raw fields or provider access."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def draw(path, dest):
    rows = list(csv.DictReader((path / "seam.csv").open()))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.35))
    fig.subplots_adjust(left=0.074, right=0.97, bottom=0.22, top=0.76, wspace=0.25)
    fig.text(
        0.028, 0.924, "The first density signal sits at the periodic seam", weight="bold", fontsize=16
    )
    fig.text(
        0.029,
        0.851,
        "Gkeyll   /   12 starts, 6 geometries   /   y cells 23 and 0 out of 24   /   median and range",
        fontsize=10,
        color="#455564",
    )
    x = np.arange(2, 11, 2)
    for name, color, label in (("ne", "#086577", "Electrons"), ("ni", "#be4d20", "Ions")):
        fields = [r for r in rows if r["region"] == "domain" and r["field"] == name]
        for ax, metric, scale in zip(axes, ("seam", "rms"), (100, 1), strict=True):
            scores = np.array(
                [
                    [float(r[metric]) * scale for r in fields if int(r["frame"]) == i]
                    for i in range(1, 6)
                ]
            )
            if scores.shape != (5, 12):
                raise ValueError("Incomplete panel")
            ax.fill_between(x, scores.min(1), scores.max(1), color=color, alpha=0.13, lw=0)
            ax.plot(x, np.median(scores, axis=1), "-o", label=label, c=color, lw=2, ms=5)
    axes[0].set(title="Power in the seam pair (%)", ylim=(0, 100))
    axes[0].axhline(100 / 12, color="#798791", ls="--", lw=1)
    axes[0].text(2, 11, "Uniform: 8.3%", color="#52636c", fontsize=8.5)
    axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    axes[1].set(yscale="log", title="Whole-domain density RMS / n₀", ylim=(1.0e-8, 0.1))
    axes[1].axhline(1.0e-4, c="#798791", lw=1, ls="--")
    axes[1].text(2, 1.6e-4, "Radial onset threshold", color="#52636c", fontsize=8.5)
    for ax in axes:
        ax.set(xticks=x, xlabel="Nominal time (µs)", xlim=(1.74, 10.26))
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.grid(axis="y", lw=0.5, alpha=0.25)
    fig.text(
        0.029,
        0.038,
        "At 2 µs the signal is near float32 rounding precision. The early location does not establish a cause.",
        color="#455564",
        fontsize=9.6,
    )
    fig.savefig(dest, dpi=160)


if __name__ == "__main__":
    draw(Path(sys.argv[1]), sys.argv[2])
