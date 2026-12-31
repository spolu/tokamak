"""Paired accepted times and full-screen results within each moment order."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
INK = "#15293d"
MUTED = "#4d6478"
BEFORE = "#7b8fa0"
AFTER = "#087b83"
ORANGE = "#b94818"


def draw():
    with (HERE / "matched.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = [
        ("native", "Native PT"),
        ("wet", "Native PT · weighted"),
        ("ends", "End projection"),
        ("wend", "End projection · weighted"),
        ("flat", "Flat background"),
        ("radial", "Measured slopes"),
        ("rule", "Two-cell rule"),
        ("wrad", "Measured · weighted"),
        ("cold", "Cold controls"),
    ]
    trials = [r for r in rows if r["new_status"] != "rejected"]
    assert len(trials) == 112
    done = sum(r["new_status"] == "complete" and r["arm"] != "cold" for r in trials)
    passed = sum(r["new_screen_pass"] == "1" and r["arm"] == "cold" for r in trials)
    plt.rcParams.update(
        {
            "text.color": INK,
            "font.family": "DejaVu Sans",
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 7.8), sharey=True)
    fig.subplots_adjust(left=0.208, right=0.965, top=0.794, bottom=0.195, wspace=0.10)
    fig.text(
        0.028,
        0.924,
        "Which starts survive longer with the new geometry?",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.03,
        0.864,
        f"2 µs target   ·   {done}/104 seeded runs completed   ·   {passed}/8 cold controls passed   ·   eight native NT attempts rejected before evolution",
        fontsize=11.5,
        color=MUTED,
    )
    for a, width in zip(axes, ("4", "6"), strict=True):
        a.set_title(width + " moments per species", weight="bold", loc="left", pad=10, fontsize=12.4)
        for i, (arm, _) in enumerate(groups):
            group = [r for r in trials if r["arm"] == arm and r["moments"] == width]
            y = 8 - i
            if i % 2 == 0:
                a.axhspan(y - 0.5, y + 0.5, color="#f2f5f8")
            if not group:
                a.text(2, y, "Not run", color="#8595a3", fontsize=10, va="center")
                continue
            for index, (key, color) in enumerate((("old", BEFORE), ("new", AFTER))):
                offset = 0.16 - 0.32 * index
                t = np.array([float(r[key + "_us"]) * 1000 for r in group])
                x = (t.min(), t.max())
                a.hlines(y + offset, *x, color=color, lw=2.2, zorder=2)
                for r, p in zip(group, t, strict=True):
                    a.scatter(
                        p,
                        y + offset,
                        s=23,
                        marker="o" if index == 0 else "D",
                        color=color,
                        zorder=3,
                        linewidths=0.35,
                        edgecolor="white",
                    )
                if index:
                    txt = (
                        (f"{x[0]:.0f}–{x[1]:.0f}" if abs(x[1] - x[0]) >= 0.55 else f"{np.mean(x):.0f}")
                        if arm != "cold"
                        else f"{sum(r['new_screen_pass'] == '1' for r in group)}/{len(group)} pass"
                    )
                    left = x[1] > 530
                    a.text(
                        x[0] / 1.24 if left else x[1] * 1.23,
                        y + offset,
                        txt,
                        weight="bold",
                        ha="right" if left else "left",
                        va="center",
                        color=AFTER,
                        fontsize=9.4,
                    )
        a.set_xscale("log")
        a.set_xlim(1.3, 3200)
        a.set_xticks(
            [2, 5, 10, 20, 50, 100, 250, 650, 2000],
            ["2", "5", "10", "20", "50", "100", "250", "650", "2,000"],
        )
        a.set_ylim(-0.5, 8.5)
        a.set_yticks(range(9), [r[1] for r in groups[::-1]])
        a.axvline(2000, color="#899caf", ls="--", lw=1)
        a.set_axisbelow(True)
        a.tick_params(which="both", length=0, pad=7, labelsize=9.8)
        a.xaxis.grid(True, lw=0.8, color="#dce3e9")
        a.set_xlabel("Last accepted time (ns, log scale)")
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=m, label=lab)
            for m, c, lab in [
                ("o", BEFORE, "Previous geometry"),
                ("D", AFTER, "Coupled geometry · range in ns"),
            ]
        ],
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.021, 0.053),
        frameon=False,
    )
    fig.text(
        0.538,
        0.081,
        "Weighted: pressure share of numerical penalty work.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.03,
        0.032,
        "Points overlap. Accepted time does not certify trace or moment realizability at earlier steps. No stopped prefixes count as endpoint gains.",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(HERE / "survival.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
