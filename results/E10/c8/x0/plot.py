"""E10-C8-X0 · aggregate inputs and conditional predictions only."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
INK, TEAL, ORANGE, GRAY = "#162F44", "#007D73", "#BE531B", "#536C80"
CASES = ("nt-E+", "nt-I+", "pt-E+", "pt-I+")
LABELS = ("NT · electron", "NT · ion", "PT · electron", "PT · ion")


def read(key):
    with (HERE / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    plt.rcParams.update(
        {
            "font.size": 10.7,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": "#ccd6dc",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.7, 5.75))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.75, bottom=0.22, wspace=0.31)
    fig.text(
        0.028,
        0.914,
        "Eight kinetic perturbations reach the ±5% gradient target",
        weight="bold",
        size=19,
    )
    fig.text(
        0.028,
        0.833,
        "E10-C8-X0    /    Two shapes at 0.5 MW    /    Native frame 505    /    No time evolution",
        color=GRAY,
        size=12,
    )
    radial = read("radial")
    a.axvspan(3.5, 7.5, color="#E5F3EF")
    a.axhline(0, color=GRAY, lw=0.8)
    for j, key in enumerate(CASES):
        vals = [r for r in radial if r["arm"] == key and int(r["x"]) < 12]
        a.plot(
            [int(r["x"]) for r in vals],
            [float(r["change_Pa_m"]) / 1000 for r in vals],
            color=TEAL if j % 2 == 0 else ORANGE,
            ls="-" if j < 2 else "--",
            lw=1.8,
            marker="o" if j < 2 else "s",
            ms=3.6,
            label=LABELS[j],
        )
    a.set_title("A   Input gradient change · + branches", loc="left", weight="bold", pad=12)
    a.set(
        xlim=(-0.2, 11.2),
        xticks=range(12),
        xlabel="Closed radial cell · target shaded",
        ylabel="Change in pressure gradient (kPa/m)",
    )
    a.legend(loc="lower center", fontsize=9, ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.4))
    a.grid(axis="y", alpha=0.2)
    rows = read("predictions")
    x = np.arange(4)
    for k, color in zip((3, 4, 5), ("#77BDAF", TEAL, INK), strict=True):
        vals = [float(r["weighted_rms_deg"]) for r in rows if int(r["mode"]) == k]
        bars = b.bar(x + (k - 4) * 0.24, vals, width=0.22, color=color, label=f"Mode {k}")
        b.bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
    b.set_title("B   Predicted + vs − phase separation", loc="left", weight="bold", pad=12)
    b.set(
        xticks=x,
        xticklabels=("NT · E", "NT · I", "PT · E", "PT · I"),
        ylim=(0, 8.1),
        xlabel="Shape and altered species",
        ylabel="Weighted RMS after one interval (degrees)",
    )
    b.set_axisbelow(True)
    b.grid(axis="y", alpha=0.2)
    b.legend(loc="upper left", ncol=3, fontsize=9, frameon=False)
    fig.text(
        0.52,
        0.037,
        "B assumes the corresponding species rule and unchanged electric drift.",
        color=GRAY,
        size=9.6,
    )
    fig.savefig(HERE / "x0.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
