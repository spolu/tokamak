"""E10-C8-I: public-only figure, Matplotlib 3.11.2."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
INK, TEAL, ORANGE, GRAY = "#152F45", "#008273", "#C05A20", "#5C7081"


def main():
    with (HERE / "paired.csv").open() as f:
        data = {
            (r["sample"], r["rule"], r["reference"]): r
            for r in csv.DictReader(f)
            if r["region"] == "closed" and r["field"] == "density"
        }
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.7, 5.3))
    fig.subplots_adjust(left=0.145, right=0.965, top=0.73, bottom=0.22, wspace=0.63)
    fig.text(
        0.028,
        0.91,
        "The electron rule wins on phase levels. The ion rule wins on changes.",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.028,
        0.83,
        "E10-C8-I    /    Closed surfaces    /    Gkeyll density    /    16 simulations    /    +2 µs phase",
        color=GRAY,
    )
    names = {
        "all": "All changes",
        "E_match": "Similar E×B",
        "pressure": "Pressure changes¹",
        "disagree": "Rules disagree¹",
        "top20": "Largest gap²",
    }
    y = np.arange(len(names))[::-1]
    a.axvline(0, color=GRAY, lw=1, zorder=-1)
    for key, title, offset, color in [
        ("half", "½ electron", 0.14, TEAL),
        ("ion", "−0.685 ion", -0.14, ORANGE),
    ]:
        x = [100 * float(data[k, key, "E"]["median"]) for k in names]
        a.barh(y + offset, x, height=0.245, color=color, label=title)
        for j, v in zip(y, x, strict=True):
            a.text(
                v + (0.22 if v > 0 else -0.22),
                j + offset,
                f"{v:.1f}",
                va="center",
                ha="left" if v > 0 else "right",
                color=color,
                size=9,
            )
    a.set(
        xlim=(-4.3, 14.8),
        yticks=y,
        yticklabels=list(names.values()),
        xticks=[0, 4, 8, 12],
        xlabel="Median loss reduction vs E×B alone (%)",
    )
    a.set_title("A   Predicting changes at fixed locations", loc="left", weight="bold", pad=15)
    a.legend(frameon=False, loc="upper right", fontsize=9, borderaxespad=0.12)
    names = {
        "levels": "Single origins",
        "all": "All changes",
        "pressure": "Pressure changes¹",
        "disagree": "Rules disagree¹",
        "top20": "Largest gap²",
    }
    ne = np.array([int(data[k, "half", "ion"]["wins"]) for k in names])
    ni = np.array([int(data[k, "ion", "half"]["wins"]) for k in names])
    np.testing.assert_array_equal(ne + ni, 16)
    b.barh(y, ne, height=0.54, color=TEAL)
    b.barh(y, ni, height=0.54, left=ne, color=ORANGE)
    b.set_axisbelow(True)
    b.grid(axis="x", alpha=0.16)
    for j, e, ion in zip(y, ne, ni, strict=True):
        for z, start in ((e, 0), (ion, e)):
            if z:
                b.text(
                    start + z / 2, j, str(z), weight="bold", color="white", ha="center", va="center"
                )
    b.set(
        xlim=(0, 16),
        xticks=[0, 4, 8, 12, 16],
        yticks=y,
        yticklabels=list(names.values()),
        xlabel="Simulations with lower loss for each rule",
    )
    b.set_title("B   Electron vs signed ion correction", loc="left", weight="bold", pad=15)
    fig.text(
        0.028,
        0.047,
        "¹ Similar E×B and either a large electron change or a large difference between corrections.    ² Top 20% by disagreement, no E×B cut.",
        color=GRAY,
        size=10,
    )
    fig.savefig(HERE / "identification.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
