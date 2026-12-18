"""Render the four E0 electron M1 panels from the aggregate, without private inputs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).parent
TEAL, BLUE, RUST, INK = "#00786e", "#315a99", "#c65024", "#142739"


def draw(data):
    panel = data["all"]
    fields = panel["fields"]
    fig, grid = plt.subplots(2, 2, figsize=(11.4, 7.3))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.1, top=0.90, wspace=0.24, hspace=0.62)
    for ax in grid.flat:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce4e8", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5, colors=INK, labelsize=10)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax, title in zip(
        grid.flat,
        [
            "A   Share of total persistence loss",
            "B   Electron M1 error by binormal mode",
            "C   Electron M1 error by radial cell",
            "D   Electron M1 by temporal frequency",
        ],
        strict=True,
    ):
        ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=15, color=INK)
    ax = grid[0, 0]
    names = ["elc_M1", "ion_M1", "phi"]
    total = sum(v["mse"] for v in fields.values())
    bars = [fields[k]["mse"] / total for k in names]
    bars.append(1 - sum(bars))
    art = ax.bar(range(4), bars, color=[TEAL, BLUE, BLUE, BLUE], width=0.66)
    ax.bar_label(art, labels=[f"{v:.1%}" for v in bars], padding=4, color=INK)
    ax.set_xticks(range(4), ["Electron M1", "Ion M1", "Potential", "Other six"])
    ax.set_ylim(0, 0.94)
    ax.set_xlabel("Nine fields, equal run weights", color=INK, labelpad=8)

    for k, color, label, off in [
        ("k1.2_absdelta0.15", BLUE, "κ = 1.2, |δ| = 0.15", -0.2),
        ("k1.8_absdelta0.60", RUST, "κ = 1.8, |δ| = 0.60", 0.2),
    ]:
        parts = data[k]["electron_error_share"]
        grid[0, 1].bar(np.arange(13) + off, parts["mode"], width=0.4, color=color, label=label)
        r = 100 * np.cumsum(parts["radial"])
        grid[1, 0].plot(np.arange(37) / 3, np.r_[0, r] / 100, color=color, linewidth=2.5, label=label)
    ax = grid[0, 1]
    ax.set_xticks(range(13))
    ax.set_xlabel("Harmonic number in y  ·  0 is the mean", color=INK, labelpad=8)
    ax.legend(loc="upper right", frameon=False, labelcolor=INK, fontsize=9)
    ax = grid[1, 0]
    ax.axvline(4, linestyle="--", linewidth=1.1, color=INK)
    ax.text(4.3, 0.46, "Separatrix", color=INK, fontsize=10)
    ax.set(ylim=(0, 1.05), xlim=(0, 12))
    ax.set_xlabel("Cumulative share from inner boundary  ·  x (cm)", color=INK, labelpad=8)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK, fontsize=9)
    ax = grid[1, 1]
    freq = panel["time_band_shares"]["elc_M1"]
    ax.bar(np.arange(4) - 0.19, freq["variance"], width=0.38, color="#8397b3", label="Variance")
    ax.bar(np.arange(4) + 0.19, freq["mse"], width=0.38, color=TEAL, label="Copy error")
    ax.set_xticks(range(4), ["0–¼", "¼–½", "½–¾", "¾–1"])
    ax.set_xlabel("Fraction of nominal Nyquist frequency (250 kHz)", color=INK, labelpad=8)
    ax.legend(frameon=False, labelcolor=INK, fontsize=10)
    return fig


if __name__ == "__main__":
    figure = draw(json.loads((ROOT / "m1.json").read_bytes()))
    figure.savefig(ROOT / "m1.png", dpi=160, bbox_inches="tight", pad_inches=0.2)
