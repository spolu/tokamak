"""Show the unresolved onset before the first primary failure and the same-state replay."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def draw(path):
    data = read(path / "primary/onset.csv")
    stops = sorted(read(path / "primary/cells.csv"), key=lambda r: float(r["start_us"]))
    colors = {"Gkeyll": "#087669", "fluid": "#64439a"}
    fg = "#142a40"
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 5.25), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(left=0.085, right=0.97, wspace=0.31, bottom=0.235, top=0.75)
    fig.text(
        0.028,
        0.924,
        "Four moments  /  Missing turbulence precedes the numerical stop",
        size=15.8,
        weight="bold",
        color=fg,
    )
    fig.text(
        0.028,
        0.856,
        "Six 1 MW Miller cases   ·   identical archived start per pair   ·   no artificial seed or resets",
        size=11,
        color="#425872",
    )
    for ax in (a, b):
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#425872")
        ax.set_axisbelow(True)
    a.set_title(
        "Electron density fluctuations  /  reference density", loc="left", pad=12, fontsize=11.6
    )
    a.set_xlim(0, 210)
    a.set_xlabel("Nominal age (µs)", labelpad=7)
    a.set_yscale("log")
    a.set_ylim(1e-17, 1)
    a.set_yticks([1, 1e-4, 1e-8, 1e-12, 1e-16])
    a.set_xticks(np.arange(5) * 50)
    a.grid(axis="y", color="#dce6ee")
    for mode, c in colors.items():
        for i, r in enumerate(stops):
            rows = [
                p
                for p in data
                if p["run"] == r["run"] and p["model"] == mode and 0 < int(p["frame"]) <= 105
            ]
            x = np.array([int(p["frame"]) * 2 for p in rows])
            y = np.array([float(p["ny_over_n0"]) for p in rows])
            if not (y > 0).all():
                raise ValueError("Log plot requires strictly positive samples")
            a.plot(
                x,
                y,
                color=c,
                lw=1.35,
                alpha=0.84,
                label=("Gkeyll" if mode == "Gkeyll" else "Four moments") if i == 0 else None,
            )
            if mode == "fluid":
                a.scatter(
                    x[-1],
                    y[-1],
                    color="#c8402f",
                    zorder=3,
                    s=34,
                    marker="x",
                    label="Last good output" if i == 0 else None,
                )
    a.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.232),
        fontsize=9.6,
        handlelength=1.3,
        columnspacing=1.1,
    )
    b.set_title(
        "Parallel ion thermal energy rate at the failing cell", loc="left", pad=12, fontsize=11.6
    )
    y = np.arange(6)
    b.set_yticks(y, [f"{r['run']}  /  {float(r['start_us']):.0f} µs" for r in stops])
    b.tick_params(axis="y", labelsize=9.4)
    b.set_ylim(5.55, -0.55)
    b.set_xlim(-0.207, 0.307)
    b.axvline(0, color="#41536a", lw=0.9)
    b.grid(axis="x", color="#dce6ee")
    b.set_xlabel("2 / n  ×  dI∥ / d(cₛt)   [solver units]", labelpad=7)
    old, new = [np.array([float(r[k]) for r in stops]) for k in ("face_rate", "shared_rate")]
    b.hlines(y, old, new, color="#b7c8d6", lw=2)
    b.scatter(old, y, s=51, color="#c8402f", label="Original")
    b.scatter(new, y, s=48, marker="D", color="#126a9e", label="Shared work, same state")
    b.legend(
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.5, -0.232),
        fontsize=9.6,
        ncol=2,
        handlelength=1.35,
        columnspacing=1.2,
    )
    fig.savefig(path / "diagnosis.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).parent)
