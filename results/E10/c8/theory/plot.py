"""Public figures for E10-C8-T. Run in the E1 environment with matplotlib 3.11.2."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
INK, TEAL, ORANGE, BLUE, GREY = "#132E45", "#008474", "#BF5517", "#4060A1", "#677E8B"


def table(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#ccd6dc",
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    records = [r for r in table("scores") if r["region"] == "closed" and r["field"] == "density"]
    parts = [r for r in table("projections") if r["weight"] == "density" and r["mode"] == "0"]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5.25), gridspec_kw={"width_ratios": [1, 1.3]}
    )
    fig.subplots_adjust(left=0.133, right=0.965, top=0.75, bottom=0.2, wspace=0.31)
    fig.text(
        0.035,
        0.91,
        "Simple drift-wave limits predict more than half the pressure drift",
        size=18,
        weight="bold",
    )
    fig.text(
        0.035,
        0.835,
        "E10-C8-T    /    Closed surfaces    /    16 Gkeyll simulations    /    +2 µs",
        color=GREY,
        size=12,
    )
    labels = {
        "N": "Density term",
        "HM": "Local polarization",
        "fixed": "Fixed polarization",
        "FLR": "Warm ions",
        "FLR_Ti": "+ ion gradient",
    }
    left.axvline(0.5, ls="--", lw=1.5, color=TEAL)
    left.text(0.505, 4.52, "½ rule", color=TEAL, weight="bold")
    for j, key in enumerate(reversed(labels)):
        x = np.array([float(r[key]) for r in parts])
        left.scatter(x, np.full_like(x, j), color=BLUE, s=22, alpha=0.53, edgecolor="none")
        left.scatter(np.median(x), j, c=INK, s=68, marker="D", edgecolor="white", zorder=4)
    left.set(
        yticks=np.arange(5),
        yticklabels=list(reversed(labels.values())),
        xlim=(0.435, 1.01),
        ylim=(-0.6, 5.1),
        xlabel="Projection on full pressure drift",
    )
    left.set_title("A   Predicted correction", loc="left", weight="bold", pad=12)
    left.grid(axis="x", alpha=0.22)
    for name, color, marker, label in [
        ("half", TEAL, "o", "Half pressure"),
        ("FLR_Ti", ORANGE, "D", "Warm ions + gradient"),
        ("N", BLUE, "s", "Density term"),
    ]:
        values = [
            100 * float(r["median"])
            for r in records
            if r["rule"] == name and r["reference"] == "stationary" and int(r["mode"]) > 0
        ]
        right.plot(np.arange(1, 6), values, color=color, marker=marker, label=label, lw=2, ms=6)
    right.set(xticks=range(1, 6), ylim=(74, 96), xlabel="Binormal mode", ylabel="Phase skill (%)")
    right.set_title("B   Density phase by wavelength", loc="left", weight="bold", pad=12)
    right.grid(axis="y", alpha=0.23)
    right.legend(loc="lower center", ncol=2, fontsize=9.4, frameon=False)
    fig.text(
        0.035,
        0.041,
        "A: dots are simulations; diamonds are medians.    B: median reduction in modal phase loss vs no motion. All rules include E×B.",
        color=GREY,
        size=10,
    )
    fig.savefig(HERE / "theory.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
