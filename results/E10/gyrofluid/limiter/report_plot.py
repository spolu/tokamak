"""Compare all disposition clocks and physical outcomes; no gain from a stopped row."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def draw(here):
    with (here / "runs.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (here / "stops.csv").open() as f:
        stops = list(csv.DictReader(f))

    def key(r):
        return tuple(r[v] for v in ("run", "ny", "frame", "arm", "moments", "steps"))

    where = {key(s): int(s["z"]) for s in stops}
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
    ink = "#172738"
    fig, ax = plt.subplots(1, 2, figsize=(11.8, 5.65), sharey=True)
    fig.subplots_adjust(left=0.22, right=0.97, bottom=0.2, top=0.75, wspace=0.12)
    fig.text(
        0.028,
        0.923,
        "All eight cold starts reach 2 µs. Every seeded run stops early.",
        weight="bold",
        fontsize=17,
        color=ink,
    )
    fig.text(
        0.03,
        0.864,
        "112 integrations   ·   both shapes and grids   ·   electron parallel temperature stops at the lower or upper end",
        fontsize=11,
        color=ink,
    )
    for a, width in zip(ax, ["4", "6"], strict=True):
        a.set_title(
            width + " moments per species",
            loc="left",
            fontsize=12,
            weight="bold",
            color=ink,
            pad=10,
        )
        for i, (arm, _) in enumerate(groups):
            sub = [
                r
                for r in rows
                if r["arm"] == arm and r["moments"] == width and r["status"] != "rejected"
            ]
            if i % 2 == 0:
                a.axhspan(7.5 - i, 8.5 - i, color="#f3f5f8")
            if not sub:
                a.text(3, 8 - i, "Not run", ha="left", va="center", color="#8c98a9", fontsize=9)
                continue
            t = np.array([float(r["accepted_us"]) * 1e3 for r in sub])
            a.hlines(8 - i, t.min(), t.max(), color="#62778b")
            for offset, r, v in zip(np.linspace(-0.19, 0.19, len(t)), sub, t, strict=True):
                end = where.get(key(r))
                color = {0: "#bd5128", 15: "#534a9f", None: "#147d87"}[end]
                a.scatter(
                    v,
                    8 - i + offset,
                    c=color,
                    marker="o" if end is None else "x",
                    s=27,
                    lw=1.6,
                    zorder=3,
                )
            label = f"{t.min():.0f}–{t.max():.0f}" if arm != "cold" else f"{len(sub)}/{len(sub)} pass"
            a.text(
                1.33 * t.max() if arm != "cold" else t.min() * 0.76,
                8 - i,
                label,
                va="center",
                ha="left" if arm != "cold" else "right",
                color=ink,
                fontsize=9,
            )
        a.set_xscale("log")
        a.set_xlim(1.35, 3000)
        a.set_xticks([2, 10, 50, 200, 700, 2000], ["2", "10", "50", "200", "700", "2,000"])
        a.axvline(2000, color="#63817d", ls="--", lw=1)
        a.set_ylim(-0.5, 8.5)
        a.set_yticks(range(9), [k[1] for k in groups[::-1]], fontsize=10, color=ink)
        a.set_axisbelow(True)
        a.spines[:].set_visible(False)
        a.tick_params(which="both", length=0, pad=7, labelsize=9.5)
        a.set_xlabel("Last accepted time (ns, log scale)", color=ink)
    fig.text(0.03, 0.07, "×  lower end", color="#bd5128", fontsize=10, weight="bold")
    fig.text(0.145, 0.07, "×  upper end", color="#534a9f", fontsize=10, weight="bold")
    fig.text(0.26, 0.07, "●  cold endpoint", color="#147d87", fontsize=10, weight="bold")
    fig.text(
        0.406,
        0.07,
        "Weighted: pressure split of numerical penalty work only.",
        color=ink,
        fontsize=10,
    )
    fig.text(
        0.03,
        0.018,
        "Eight native NT starts rejected before integration. Positive final time does not certify trace or moment realizability at earlier steps.",
        color=ink,
        fontsize=9,
    )
    fig.savefig(here / "stops.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).parent)
