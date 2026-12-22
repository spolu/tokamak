"""Matched E4b comparisons, from aggregate CSVs only."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..E3B.plots import FIG11, INK, PROFILES, SOFT, TRANSPORT

STYLES = {
    "B": ("Gkeyll", INK, "-"),
    "original": ("Original XL 400k", "#b54714", "--"),
    "trained": ("Startup-trained XL 400k", "#007f83", "-"),
}
LABELS = {
    "age": "Both start at frame zero   /   800–998 µs",
    "tail": "Both start at frame zero   /   last 100 frames of each case",
    "warm": "Both start from four turbulent frames   /   last 100 frames of each case",
}
HERE = Path(__file__).parent


def load(root, key):
    with (root / f"{key}.csv").open() as stream:
        return list(csv.DictReader(stream))


def canvas(title, note, headers, fields):
    width = 13.5 if len(headers) > 2 else 11
    fig, grid = plt.subplots(len(fields), len(headers), figsize=(width, 9.3), sharex=True, sharey="row")
    fig.subplots_adjust(left=1.98 / width, right=0.98, top=0.81, bottom=0.115, wspace=0.07, hspace=0.22)
    fig.text(0.028, 0.945, title, fontsize=18, weight="bold", color=INK)
    fig.text(0.028, 0.902, note, fontsize=10.5, color=SOFT)
    labels = [Line2D([], [], label=txt, color=c, ls=ls, lw=2.2) for txt, c, ls in STYLES.values()]
    fig.legend(
        handles=labels,
        loc="center left",
        bbox_to_anchor=(0.018, 0.865),
        frameon=False,
        ncols=3,
        fontsize=10,
    )
    for i, (_, label, _) in enumerate(fields):
        for j, h in enumerate(headers):
            ax = grid[i, j]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dfe7ed", lw=0.7)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=4, labelsize=9.5, colors=SOFT)
            if not i:
                ax.set_title(h, color=INK, fontsize=11, weight="bold", pad=10)
            if not j:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=16, color=INK)
    return fig, grid


def save(fig, path, xlabel, foot):
    fig.text(0.55, 0.056, xlabel, color=INK, ha="center", size=10.5)
    fig.text(0.028, 0.014, foot, color=SOFT, size=9.5)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def profiles(rows, fields, label, window, dest, *, contrast=False):
    key = "abs_delta" if contrast else "delta"
    data = [r for r in rows if r["window"] == window and float(r["power_MW"]) == 1]
    groups = sorted({(float(r["kappa"]), float(r[key])) for r in data})
    if len(groups) != (2 if contrast else 4):
        raise ValueError("Missing shape")
    headers = [
        f"κ = {k:.1f}    δ = " + (f"±{d:.2f}" if contrast else f"{d:+.2f}".replace("-", "−"))
        for k, d in groups
    ]
    note = (
        LABELS[window]
        + "   /   1 MW   /   "
        + ("Positive minus negative triangularity" if contrast else "Outboard midplane")
    )
    fig, grid = canvas(label, note, headers, fields)
    for j, (k, d) in enumerate(groups):
        for i, (metric, _, scale) in enumerate(fields):
            ax = grid[i, j]
            p = sorted(
                [
                    r
                    for r in data
                    if r["metric"] == metric and float(r["kappa"]) == k and float(r[key]) == d
                ],
                key=lambda r: int(r["cell"]),
            )
            if [int(r["cell"]) for r in p] != list(range(1, 35)):
                raise ValueError("Missing radial samples")
            x = [float(r["x_cm"]) for r in p]
            ax.axvline(0, color=SOFT, lw=0.8, ls=":")
            if contrast or metric in ("exb_turb", "exb_skew", "ne_skew", "Gammae", "Qi", "Qe"):
                ax.axhline(0, color="#9eb4c2", lw=0.7)
            for name, (_, color, ls) in STYLES.items():
                y = np.array([float(r[name] or "nan") for r in p]) * scale
                se = np.array([float(r[name + "_se"] or "nan") for r in p]) * scale
                ax.fill_between(x, y - se, y + se, color=color, lw=0, alpha=0.09)
                ax.plot(x, y, color=color, ls=ls, lw=1.9)
            ax.set_xticks([-3, 0, 3, 6])
    save(
        fig,
        dest,
        "Radial distance from the separatrix (cm)   ·   SOL to the right",
        "Bands: ±1 block jackknife SE where resolved. Gaps: undefined statistics or incomplete trajectories. No clipping.",
    )


def startup(rows, dest):
    fields = [PROFILES[0], PROFILES[1], FIG11[0], PROFILES[3]]
    sites = ["edge", "separatrix", "SOL"]
    fig, grid = canvas(
        "Does turbulence survive a start from a single frame?",
        "Matched simulation age   /   medians over all 16 validation simulations   /   20 µs bins",
        ["Edge", "Separatrix", "SOL"],
        fields,
    )
    for j, site in enumerate(sites):
        for name, (_, color, ls) in STYLES.items():
            model = "truth" if name == "B" else name
            obs = [r for r in rows if r["site"] == site and r["model"] == model]
            obs.sort(key=lambda r: (int(r["end_us"]), r["run"]))
            if len(obs) != 800 or len({(r["run"], r["end_us"]) for r in obs}) != 800:
                raise ValueError("Missing startup samples")
            for i, (k, _, scale) in enumerate(fields):
                values = np.array([float(r[k] or "nan") for r in obs]).reshape(50, 16)
                grid[i, j].plot(
                    np.arange(20, 1001, 20), np.median(values, axis=1) * scale, lw=2, color=color, ls=ls
                )
    save(
        fig,
        dest,
        "Simulation age (µs)",
        "RMS and turbulent flux center each snapshot over y, unlike full-window estimates. No median over an incomplete bin.",
    )


def export(root):
    raw = load(root, "profiles")
    pairs = load(root, "contrasts")
    for window in LABELS:
        for key, label, fields in [
            ("profiles", "Radial profiles and turbulent particle transport", PROFILES),
            ("turbulence", "Fluctuations, skewness and particle transport", FIG11),
            ("transport", "Flux intermittency and signed transport", TRANSPORT),
        ]:
            profiles(raw, fields, label, window, root / f"{window}-{key}.png")
        profiles(
            pairs,
            PROFILES,
            "How does changing triangularity affect the profiles?",
            window,
            root / f"{window}-shaping.png",
            contrast=True,
        )
    startup(load(root, "traces"), root / "startup.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=HERE)
    export(**vars(cli.parse_args()))
