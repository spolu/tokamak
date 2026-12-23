"""Per-run startup diagnostics at the separatrix, from the public profile table only."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
INK = "#172f47"
SOFT = "#52677a"
STYLES = [
    ("B", "Gkeyll", INK, "o"),
    ("original", "Original XL", "#b54714", "x"),
    ("trained", "Startup-trained XL", "#007f83", "D"),
    ("warm", "Startup-trained XL, warm start (final window only)", "#8455ad", "^"),
]


def export(root):
    with (root / "profiles.csv").open() as stream:
        data = {
            (r["window"], r["metric"], float(r["kappa"]), float(r["delta"]), float(r["power_MW"])): r
            for r in csv.DictReader(stream)
            if r["site"] == "separatrix" and r["metric"] in ("ne_rel", "exb_turb")
        }
    cases = sorted({key[2:] for key in data})
    if len(cases) != 16 or len(data) != 96:
        raise ValueError("Expected all 16 cases, three windows and two metrics")
    fig, grid = plt.subplots(1, 4, figsize=(14, 8.6), sharey=True)
    fig.subplots_adjust(left=0.177, right=0.985, top=0.766, bottom=0.115, wspace=0.11)
    fig.text(
        0.026,
        0.946,
        "Can a single initial frame sustain separatrix transport?",
        size=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.026,
        0.906,
        "Each row is one validation simulation. Both cold forecasts start at frame zero and run without resets.",
        color=SOFT,
        size=11,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=m, markersize=7, ls="", label=label)
            for _, label, c, m in STYLES
        ],
        loc="center left",
        bbox_to_anchor=(0.018, 0.864),
        ncol=4,
        frameon=False,
        handletextpad=0.35,
    )
    fig.text(0.026, 0.78, "κ", weight="bold", color=INK)
    fig.text(0.071, 0.78, "δ", weight="bold", color=INK)
    fig.text(0.127, 0.78, "MW", weight="bold", color=INK)
    for i, (k, d, power) in enumerate(cases):
        for loc, txt in [(0.026, f"{k:.1f}"), (0.071, f"{d:+.2f}"), (0.13, f"{power:g}")]:
            fig.text(
                loc,
                0.766 - (i + 0.5) * (0.766 - 0.115) / 16,
                txt.replace("-", "−"),
                va="center",
                color=INK,
                size=10,
            )
    for j, ax in enumerate(grid):
        metric, scale = ("ne_rel", 100) if j % 2 == 0 else ("exb_turb", 1e-20)
        window = "age" if j < 2 else "tail"
        if j % 2 == 0:
            ax.text(
                1.05,
                1.078,
                "800–998 µs" if j == 0 else "Last 100 frames of each case",
                transform=ax.transAxes,
                ha="center",
                weight="bold",
                color=INK,
                size=12,
            )
        ax.set_title(
            "Relative density RMS (%)" if j % 2 == 0 else "Turbulent flux (10²⁰ m⁻² s⁻¹)",
            size=10,
            pad=9,
            color=SOFT,
        )
        ax.set_ylim(15.5, -0.5)
        ax.set_xlim((-1, 36) if j % 2 == 0 else (-2, 12.5))
        ax.set_xticks([0, 10, 20, 30] if j % 2 == 0 else [0, 4, 8, 12])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=SOFT)
        for y in [3.5, 11.5]:
            ax.axhspan(y, y + 4, color="#f1f5f8", lw=0, zorder=-2)
        ax.grid(axis="x", color="#dbe4eb", linewidth=0.8, zorder=-1)
        ax.axvline(0, color="#97a9b5", linewidth=0.9)
        for i, case in enumerate(cases):
            row = data[window, metric, *case]
            for name, _, color, marker in STYLES:
                if name == "warm":
                    if window == "age":
                        continue
                    raw = data["warm", metric, *case]["trained"]
                else:
                    raw = row[name]
                value = float(raw)
                if not np.isfinite(value) or not ax.get_xlim()[0] < value * scale < ax.get_xlim()[1]:
                    raise ValueError("Missing or out-of-range value")
                offset = {"B": -0.18, "original": 0, "trained": 0.17, "warm": 0}[name]
                ax.plot(
                    value * scale,
                    i + offset,
                    marker,
                    ms=6.0,
                    color=color,
                    markeredgewidth=1.35 if name == "original" else 0,
                    zorder=4,
                )
    fig.text(
        0.026,
        0.036,
        "Warm start: four observed frames immediately before the final window. Positive particle flux points outward. All panels use the same 16 cases.",
        color=SOFT,
        size=10,
    )
    fig.savefig(root / "cases.png", dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    export(parser.parse_args().root)
