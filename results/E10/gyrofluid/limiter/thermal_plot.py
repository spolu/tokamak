"""Render the signed electron T_parallel budget at the failing upper node."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def data(rows, **select):
    subset = {
        x["component"]: float(x["rate_per_us"]) * 0.1
        for x in rows
        if all(x[k] == v for k, v in select.items())
    }
    assert len(subset) == 10
    categories = ["z_penalty", "z_flux", "sheath", "forces"]
    other = sum(v for k, v in subset.items() if k not in (*categories, "total"))
    values = np.array([subset["total"], *[subset[k] for k in categories], other])
    np.testing.assert_allclose(values[1:].sum(), values[0])
    return values


def draw(here):
    with (here / "thermal.csv").open() as f:
        rows = list(csv.DictReader(f))
    rates = []
    for w in ("0", "1"):
        rates.append(data(rows, ny="24", frame="6", moments="6", side="1", weighted=w))
    fig, ax = plt.subplots(figsize=(10.2, 5.25))
    fig.subplots_adjust(left=0.22, right=0.955, bottom=0.15, top=0.76)
    ink = "#172738"
    fig.text(
        0.028,
        0.92,
        "The numerical electric work reverses local cooling",
        weight="bold",
        fontsize=17,
        color=ink,
    )
    fig.text(
        0.03,
        0.857,
        "Electron parallel temperature rate  ·  PT, 12 µs, 24 binormal cells  ·  first open cell, upper end",
        fontsize=11,
        color=ink,
    )
    labels = [
        "Total",
        "Parallel penalty",
        "Parallel transport¹",
        "Sheath loss",
        "Local forces",
        "Other terms²",
    ]
    y = np.arange(6)[::-1]
    ax.set_yticks(y, labels, fontsize=10, color=ink)
    ax.get_yticklabels()[0].set_weight("bold")
    ax.axhline(4.5, color="#a3afbf", lw=1)
    ax.axvline(0, color="#8792a2", lw=0.8)
    ax.set_axisbelow(True)
    for r, delta, color, name in zip(
        rates,
        [0.165, -0.165],
        ["#bd5128", "#147d87"],
        ["Equal split", "Pressure split"],
        strict=True,
    ):
        ax.barh(y + delta, r, height=0.285, color=color, label=name)
        for i, v in enumerate(r):
            ax.text(
                v + (0.054 if v > 0 else -0.054),
                y[i] + delta,
                f"{v:+.2f}",
                color=ink,
                va="center",
                ha="left" if v > 0 else "right",
                fontsize=9,
                weight="bold" if i == 0 else "normal",
            )
    ax.set_xlim(-1.78, 3.54)
    ax.set_ylim(-0.48, 5.5)
    ax.grid(axis="x", color="#d9e0e9", alpha=0.9)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel(
        "Initial rate (eV/ns)     ← cooling                         heating →",
        fontsize=10,
        color=ink,
    )
    ax.legend(loc="lower right", borderaxespad=0.4, frameon=False, fontsize=10)
    fig.text(
        0.03,
        0.017,
        "¹ Centered flux including paired work.    ² Radial and binormal fluxes, collisions, sources.    Same initial state and total energy rate.",
        fontsize=9,
        color=ink,
    )
    fig.savefig(here / "thermal.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).parent)
