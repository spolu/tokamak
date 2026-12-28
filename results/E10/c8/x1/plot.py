"""Render X1 solely from the public signed-response table."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE = Path(__file__).resolve().parent
INK = "#152d43"
SUB = "#4a6374"
TEAL = "#007465"
ORANGE = "#b43d25"


def render():
    with (HERE / "response.csv").open() as f:
        rows = {(r["side"], r["species"], r["mode"]): r for r in csv.DictReader(f)}
    pairs = [("nt", "elc"), ("pt", "elc"), ("nt", "ion"), ("pt", "ion")]
    names = [
        "Electron  ·  δ = −0.60",
        "Electron  ·  δ = +0.60",
        "Ion  ·  δ = −0.60",
        "Ion  ·  δ = +0.60",
    ]
    modes = ("3", "4", "5", "pooled")
    values = np.array([[float(rows[a, b, k]["projection"]) * 100 for k in modes] for a, b in pairs])
    fig = plt.figure(figsize=(12.8, 5.25), facecolor="white")
    fig.text(
        0.028,
        0.90,
        "Density phases separated much less than the pressure rules predicted",
        color=INK,
        fontsize=17.4,
        weight="bold",
    )
    fig.text(
        0.028,
        0.83,
        "Gkeyll   /   +5% versus −5% pressure gradient   /   One turbulent start per shape   /   2 µs later",
        color=SUB,
        fontsize=11.6,
    )
    ax = fig.add_axes([0.171, 0.212, 0.358, 0.458])
    bx = fig.add_axes([0.608, 0.212, 0.362, 0.458])
    for panel, title in [
        (ax, "Phase separation  ·  weighted RMS"),
        (bx, "Signed projection onto prediction"),
    ]:
        panel.set_title(title, loc="left", pad=27, color=INK, fontsize=13.0, weight="bold")
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, labelsize=10.6, labelcolor=INK)
        panel.set_ylim(3.5, -0.5)
    ax.set_yticks(range(4), names)
    ax.tick_params(axis="y", pad=10)
    ax.set_xlim(0, 6.12)
    ax.set_xticks(range(7), [f"{k}°" for k in range(7)])
    ax.tick_params(axis="x", pad=6)
    ax.grid(axis="x", color="#dfe6ea", linewidth=0.75)
    ax.axhline(1.5, color="#bccbd3", lw=1)
    for i, (side, sp) in enumerate(pairs):
        row = rows[side, sp, "pooled"]
        actual = float(row["observed_deg"])
        pred = float(row["predicted_deg"])
        ax.plot([actual, pred], [i, i], color="#b4c5cc", lw=2, zorder=3)
        ax.plot(actual, i, "o", color=TEAL, ms=9, clip_on=False, zorder=4)
        ax.plot(pred, i, "o", mfc="white", mec=INK, mew=1.8, ms=9, zorder=4)
        for v, label, c in [(actual, f"{actual:.3f}°", TEAL), (pred, f"{pred:.2f}°", INK)]:
            ax.text(
                v + 0.15,
                i - 0.21,
                label,
                color=c,
                weight="bold",
                fontsize=10.9,
                ha="left",
                va="center",
                bbox={"facecolor": "white", "alpha": 0.88, "pad": 0.25, "edgecolor": "none"},
            )
    ax.text(
        0, 1.044, "●  Measured", color=TEAL, transform=ax.transAxes, fontsize=10.6, weight="bold"
    )
    ax.text(
        0.39, 1.044, "○  Predicted", color=INK, transform=ax.transAxes, fontsize=10.6, weight="bold"
    )
    palette = LinearSegmentedColormap.from_list("response", [ORANGE, "#fcfbf7", TEAL])
    bx.imshow(values, aspect="auto", norm=TwoSlopeNorm(vmin=-8, vcenter=0, vmax=18), cmap=palette)
    bx.tick_params(top=True, labeltop=True, labelbottom=False, pad=6)
    bx.set_xticks(range(4), ["Mode 3", "Mode 4", "Mode 5", "Pooled"])
    bx.set_yticks([])
    for i in (0.5, 1.5, 2.5):
        bx.axhline(i, color="white", lw=3)
        bx.axvline(i, color="white", lw=3 if i != 2.5 else 7)
    for (i, j), val in np.ndenumerate(values):
        bx.text(
            j,
            i,
            f"{val:+.1f}%".replace("-", "−"),
            ha="center",
            va="center",
            fontsize=11.8,
            color="white" if val > 10 or val < -4 else INK,
            weight="bold" if j == 3 else "normal",
        )
    bx.text(
        0,
        -0.116,
        "0% = no aligned component   ·   100% = full predicted size",
        transform=bx.transAxes,
        color=SUB,
        fontsize=10.2,
    )
    fig.text(
        0.028,
        0.043,
        "E10-C8-X1    /    The electron rule passed the pooled direction test in both shapes. Neither rule beat zero response.",
        color=INK,
        fontsize=11,
    )
    fig.savefig(HERE / "response.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    render()
