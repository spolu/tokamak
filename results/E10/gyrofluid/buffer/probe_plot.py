"""Frozen wave test. Plot raw responses even when the inference gate fails."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK = "#172e39"
MUTED = "#455d64"
GREEN = "#006b61"
ORANGE = "#b04d08"
PALE = "#dfe6e2"
SETTINGS = [
    ("1", "1000", "o", "Full seed"),
    ("1", "2000", "x", "Half step"),
    ("2", "1000", "s", "Half seed"),
]


def load(folder, key):
    with (folder / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def theme():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
        }
    )


def get(r, k):
    return float(r[k]) if r[k] else np.nan


def draw(src, dest):
    theme()
    r = load(src, "responses")
    verdict = load(src, "decisions")
    ratios = load(src, "ratios")
    fig = plt.figure(figsize=(11.5, 8.0))
    fig.text(0.064, 0.93, "Which wave grows faster from an equal seed?", weight="bold", size=20)
    fig.text(
        0.064,
        0.881,
        "Four-moment fluid only · same density perturbation across the inner 11 cells · opposite signs paired",
        size=11,
    )
    legend = [
        Line2D([], [], lw=2.5, color=c, label=s)
        for c, s in [(GREEN, "k4"), (ORANGE, "Gkeyll peak mode")]
    ]
    legend.extend(
        Line2D([], [], color=INK, ls="", marker=m, mfc="white", label=s, ms=6)
        for _, _, m, s in SETTINGS
    )
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.057, 0.866),
        frameon=False,
        ncol=5,
        columnspacing=1.6,
    )
    low = min(get(x, "gain") for x in r if x["gain"] and get(x, "gain") > 0)
    high = max(get(x, "gain") for x in r if x["gain"])
    for i, (sid, label, k) in enumerate([("00194", "NT", "11"), ("00222", "PT", "7")]):
        x0 = 0.098 + i * 0.465
        ax = fig.add_axes((x0, 0.444, 0.37, 0.295))
        ax.set_title(f"{label}   /   k4 vs k{k}", loc="left", pad=10)
        for mode, color in [("4", GREEN), (k, ORANGE)]:
            for j, (scale, sub, marker, _) in enumerate(SETTINGS):
                rows = [
                    v
                    for v in r
                    if v["run"] == sid and v["k"] == mode and v["factor"] == scale and v["sub"] == sub
                ]
                assert [v["frame"] for v in rows] == ["0", "1", "2", "3"]
                times = [get(v, "time_us") for v in rows]
                gains = [get(v, "gain") for v in rows]
                ax.plot(
                    times,
                    gains,
                    marker=marker,
                    color=color,
                    lw=2 if not j else 0,
                    ms=(9, 7, 3.8)[j],
                    mew=1.4,
                    mfc="white" if not j else "none",
                )
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_ylim(low * 0.55, high * 2)
        ax.set_xlim(-0.3, 6.32)
        ax.set_xticks(range(0, 7, 2))
        ax.set_xlabel("Time (µs)")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=PALE)
        ax.tick_params(length=0, pad=6)
        if not i:
            ax.set_ylabel("Amplitude / initial amplitude")
        frame = [v for v in ratios if v["run"] == sid and v["frame"] == "3"]
        assert len(frame) == 3
        (decision,) = [v["verdict"] for v in verdict if v["run"] == sid and v["primary"] == "1"]
        text = {
            "target": f"k{k} wins",
            "k4": "k4 wins",
            "similar": "Within a factor of two",
            "unresolved": "Unresolved",
        }[decision]
        col = {"target": ORANGE, "k4": GREEN}.get(decision, INK)
        fig.text(x0, 0.339, "6 µs   /   " + text, weight="bold", size=12, color=col)
        for j, (scale, sub, _, name) in enumerate(SETTINGS):
            (row,) = [v for v in frame if v["factor"] == scale and v["sub"] == sub]
            y = 0.286 - 0.048 * j
            val = get(row, "ratio")
            fig.text(x0, y, name, color=MUTED, size=10)
            ratio = "—" if np.isnan(val) else f"{val:.4g}×"
            fig.text(x0 + 0.235, y, f"k4 / k{k}   {ratio}", ha="right", size=10, weight="bold")
            fig.text(
                x0 + 0.36,
                y,
                "Pass" if int(row["eligible"]) else "Not eligible",
                ha="right",
                color=GREEN if int(row["eligible"]) else ORANGE,
                size=10,
            )
    fig.text(
        0.064,
        0.105,
        "Pass requires clean inputs and steps, no filter action, linear response and agreement across controls.",
        color=MUTED,
        size=10.4,
    )
    fig.text(
        0.064,
        0.063,
        "A win needs ≥2× gain in every setting. This tests one imposed spatial pattern, not a kinetic growth rate.",
        color=MUTED,
        size=10.4,
    )
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    draw(*map(Path, sys.argv[1:]))
