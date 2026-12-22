"""Draw both Gkeyll restart panels from the public aggregate CSV alone."""

import csv
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).parent
INK, TEAL, ORANGE, VIOLET, GRAY = "#172f47", "#007978", "#c04c0b", "#7153a5", "#526980"
T = np.arange(0, 33, 2)
FIELDS = {
    f"{sp}_{m}": f"{species} {name}"
    for m, name in [
        ("M0", "density"),
        ("M1", "parallel M1"),
        ("M2par", "parallel M2"),
        ("M2perp", "perpendicular M2"),
    ]
    for sp, species in [("elc", "Electron"), ("ion", "Ion")]
} | {"phi": "Potential"}


def load(state):
    with (HERE / "restart-correlations.csv").open() as f:
        data = [r for r in csv.DictReader(f) if r["state"] == state]

    def series(left, right, field):
        rows = [r for r in data if (r["left"], r["right"], r["field"]) == (left, right, field)]
        if [int(r["lead_us"]) for r in rows] != list(T):
            raise ValueError("Missing or duplicate lead")
        return np.array([float(r["one_minus_rho"]) for r in rows])

    return series


def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4ec", lw=0.8)
    ax.tick_params(length=0, pad=5, colors=GRAY, labelsize=10)
    ax.set_xticks(np.arange(0, 33, 4))


def gaps(ax, series, field):
    style(ax)
    ax.set_yscale("log")
    ax.set_xlim(1.6, 32.4)
    ax.set_ylim(7e-10, 7e-3)
    ax.set_yticks(10.0 ** np.arange(-9, -2))
    ax.minorticks_off()
    mixed = np.stack([series(a, b, field)[1:] for a, b in product(("d0", "d1"), ("plus", "minus"))])
    if not (mixed.min() >= ax.get_ylim()[0] and mixed.max() <= ax.get_ylim()[1]):
        raise ValueError("Check band bounds")
    ax.fill_between(T[1:], mixed.min(axis=0), mixed.max(axis=0), color=ORANGE, alpha=0.15, lw=0)
    for y, color, marker in [
        (series("plus", "minus", field)[1:], VIOLET, "^"),
        (series("d0", "d1", field)[1:], TEAL, "o"),
        (mixed.mean(axis=0), ORANGE, "s"),
    ]:
        if not (y.min() >= ax.get_ylim()[0] and y.max() <= ax.get_ylim()[1]):
            raise ValueError("Check plot bounds")
        ax.plot(T[1:], y, color=color, marker=marker, ms=3.4, lw=1.65, mec="white", mew=0.35)


def legend(ax, **kwargs):
    handles = [
        Line2D([], [], color=TEAL, marker="o", ms=5, label="Unchanged pair"),
        Line2D([], [], color=ORANGE, marker="s", ms=5, label="Unchanged vs perturbed"),
        Patch(facecolor=ORANGE, alpha=0.15, label="Range of four pairs"),
        Line2D([], [], color=VIOLET, marker="^", ms=5, label="Opposite perturbations"),
    ]
    ax.legend(handles=handles, frameon=False, labelcolor=INK, fontsize=10, **kwargs)


def overview(series, geometry, suffix):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.8))
    fig.subplots_adjust(left=0.075, right=0.978, bottom=0.196, top=0.726, wspace=0.26)
    fig.text(
        0.033,
        0.922,
        "Gkeyll restarts agree long after the pattern changes",
        size=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.033,
        0.858,
        f"One 0.5 MW state   ·   {geometry}   ·   Mean of nine field correlations after subtracting binormal means",
        size=11,
        color=GRAY,
    )
    style(left)
    left.set_title(
        "Correlation with another run or with the start",
        loc="left",
        size=12,
        weight="bold",
        color=INK,
        pad=12,
    )
    left.set_ylabel("Correlation  ρ", color=INK, labelpad=8)
    left.set_xlim(-0.2, 32.5)
    left.set_ylim(-0.26, 1.07)
    left.set_yticks([-0.2, 0, 0.25, 0.5, 0.75, 1], ["−0.2", "0", "0.25", "0.5", "0.75", "1"])
    left.axhline(0.5, ls="--", color="#8395a6", lw=1)
    for other, color in [("d0", GRAY), ("d1", TEAL)]:
        rho = 1 - series("d0", other, "mean9")
        left.plot(T, rho, color=color, marker="o", ms=3.7, lw=1.9)
    left.text(
        1.8, 0.885, "Two unchanged restarts at the same time", color=TEAL, weight="bold", fontsize=10
    )
    left.text(3, 0.37, "One restart vs its starting frame", color=GRAY, weight="bold", fontsize=10)
    right.set_title(
        "Small differences between restarts", loc="left", size=12, weight="bold", color=INK, pad=12
    )
    gaps(right, series, "mean9")
    right.set_xticks([2, 4, 8, 12, 16, 20, 24, 28, 32])
    right.set_ylabel("Decorrelation  1 − ρ   (log scale)", color=INK, labelpad=6)
    legend(right, loc="lower right", borderaxespad=0.4)
    for ax in (left, right):
        ax.set_xlabel("Time since restart (µs)", labelpad=8, color=INK)
    fig.text(
        0.033,
        0.032,
        "Right: the orange curve averages four comparisons, not independent samples. The log plot starts at the first saved lead (+2 µs).",
        size=10,
        color=GRAY,
    )
    fig.savefig(HERE / f"restart-correlations{suffix}.png", dpi=165)
    plt.close(fig)


def fields(series, geometry, suffix):
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.084, right=0.98, bottom=0.096, top=0.795, wspace=0.12, hspace=0.35)
    fig.text(0.037, 0.938, "Gkeyll restart decorrelation by field", size=19, weight="bold", color=INK)
    fig.text(
        0.037,
        0.893,
        f"Same-time comparisons   ·   0.5 MW, {geometry}   ·   Lower values mean closer agreement",
        size=11,
        color=GRAY,
    )
    legend(fig, ncols=4, loc="upper left", bbox_to_anchor=(0.027, 0.88))
    for ax, (field, title) in zip(axes.flat, FIELDS.items(), strict=True):
        gaps(ax, series, field)
        ax.set_xticks([2, 8, 16, 24, 32])
        ax.set_title(title, loc="left", size=11, weight="bold", pad=6, color=INK)
    fig.text(
        0.016, 0.44, "Decorrelation  1 − ρ   (log scale)", rotation=90, va="center", color=INK, size=11
    )
    fig.text(0.53, 0.028, "Time since restart (µs)", ha="center", color=INK, size=11)
    fig.savefig(HERE / f"restart-fields{suffix}.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    for state, label, suffix in [
        ("low", "κ = 1.2, δ = −0.15", ""),
        ("high", "κ = 1.8, δ = −0.60", "-high"),
    ]:
        data = load(state)
        overview(data, label, suffix)
        fields(data, label, suffix)
