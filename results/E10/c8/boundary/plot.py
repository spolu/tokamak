"""Public E10-C8-B figure: spatial phase and mode-resolved exception."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
INK, TEAL, ORANGE, GRAY = "#162F44", "#007D73", "#BE531B", "#536C80"


def read(key):
    with (HERE / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": "#ccd6dc",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, grid = plt.subplots(2, 2, figsize=(12.8, 7.7), gridspec_kw={"width_ratios": [1, 1.35]})
    fig.subplots_adjust(left=0.16, right=0.97, top=0.79, bottom=0.15, wspace=0.31, hspace=0.61)
    fig.text(
        0.028,
        0.925,
        "Changing the parallel connection weakens the pressure rule",
        weight="bold",
        size=19,
    )
    fig.text(
        0.028,
        0.863,
        "E10-C8-B   /   Gkeyll density   /   Closed surfaces   /   Last eight one-step predictions, +18 to +32 µs",
        color=GRAY,
    )
    rows = read("bands")
    terms = read("complex")
    for j, (side, title) in enumerate(
        (("nt", "Negative triangularity"), ("pt", "Positive triangularity"))
    ):
        a, b = grid[j]
        items = [("full", "All modes"), ("remove5", "Without mode 5"), ("through4", "Modes 1–4")]
        a.axvline(0, color=GRAY, lw=0.9)
        b.axhline(0, color=GRAY, lw=0.9)
        for names, color, x, label in [
            (("d0", "d1"), TEAL, 0.17, "Original (repeat mean)"),
            (("phase",), ORANGE, -0.17, "Half-period change"),
        ]:
            arms = [side + "-" + name for name in names]
            vals = [
                100
                * np.mean(
                    [float(r["half_vs_E"]) for r in rows if r["arm"] in arms and r["band"] == key]
                )
                for key, _ in items
            ]
            y = np.arange(3)[::-1] + x
            a.barh(y, vals, height=0.29, color=color, label=label)
            for pos, value in zip(y, vals, strict=True):
                a.text(
                    value + (-2 if value < 0 else 2),
                    pos,
                    f"{value:+.1f}",
                    va="center",
                    ha="right" if value < 0 else "left",
                    fontsize=9.6,
                    color=color,
                )
            coeff = [
                100
                * np.mean(
                    [float(r["saved"]) for r in terms if r["arm"] in arms and int(r["mode"]) == k]
                )
                for k in range(1, 13)
            ]
            b.bar(np.arange(1, 13) - x, coeff, width=0.32, color=color, label=label)
        a.set(
            yticks=np.arange(3)[::-1],
            yticklabels=[label for _, label in items],
            xlim=(-60, 115),
            xticks=(-40, 0, 40, 80),
        )
        a.set_title(title + " · phase", loc="left", weight="bold", pad=10)
        b.set_title(title + " · complex error by mode", loc="left", weight="bold", pad=10)
        b.set(xticks=range(1, 13), ylim=(-76, 36), xlim=(0.35, 12.65))
        b.axvspan(4.5, 5.5, color="#EAEBF4", zorder=-2)
        b.grid(axis="y", alpha=0.19)
        b.set_axisbelow(True)
        if j == 0:
            b.legend(loc="lower right", frameon=False, fontsize=10)
        else:
            a.set_xlabel("Spatial phase loss reduction vs E×B (%)")
            b.set_xlabel("Binormal mode · contribution to saved squared error (pp)")
    fig.text(
        0.028,
        0.035,
        "Positive favors ½ electron + E×B. Left: removing modes changes the target. Right: additive decomposition of a different loss, including amplitude.",
        size=10,
        color=GRAY,
    )
    fig.savefig(HERE / "boundary.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
