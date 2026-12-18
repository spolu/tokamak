"""Draw aggregate restart diagnostics from the private output of python -m e0.noise_clock."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

INK, TEAL, ORANGE, BLUE = "#162f43", "#00786e", "#c65024", "#315a99"


def draw(data):
    fig, grid = plt.subplots(2, 2, figsize=(11.5, 7.4))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.11, wspace=0.23, hspace=0.58)
    for ax, title in zip(
        grid.flat,
        [
            "A   Frame 550: clock offset from A (ns)",
            "B   One RK3 step on a pure oscillation",
            "C   Restart gap: two-mode overlap",
            "D   Ordinary increments: same two modes",
        ],
        strict=True,
    ):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce4e8", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5, colors=INK, labelsize=10)
        ax.set_title(title, fontsize=12.5, fontweight="bold", loc="left", pad=15, color=INK)
    late = data["550"]
    a = np.array(late["clocks"]["A"]["samples"])
    ax = grid[0, 0]
    ax.axhline(0, color=INK, lw=0.8)
    for k, color in [("B", ORANGE), ("C", BLUE)]:
        b = np.array(late["clocks"][k]["samples"])
        ax.plot(a[:, 0], (b[:, 1] - a[:, 1]) * 1e9, "o-", ms=3, color=color, label=f"{k} − A")
    ax.legend(loc="lower left", ncols=2, frameon=False)
    ax.set_xlabel("Accepted step index  ·  sampled through step 700", labelpad=8)
    ax = grid[0, 1]
    x = np.linspace(0, 2, 400)
    amp = np.abs(1 + 1j * x - x**2 / 2 - 1j * x**3 / 6)
    ax.axhline(1, color=INK, lw=0.8)
    ax.axvspan(np.sqrt(3), 2, color="#fbe9df")
    ax.axvline(np.sqrt(3), color=ORANGE, ls="--", linewidth=1)
    ax.plot(x, amp, color=TEAL, lw=2.3)
    sampled = a[:, 2] * late["proxy_rad_s"][0]
    ax.plot(sampled, np.full(len(a), 0.924), "|", ms=9, color=BLUE)
    ax.text(0.06, 1.12, "Amplitude factor |R(iω Δt)|", color=TEAL, fontsize=10)
    ax.text(0.06, 1.065, "Ticks: 550-A at proxy ω", color=BLUE, fontsize=10)
    ax.text(1.69, 1.15, "√3", ha="right", color=ORANGE, fontsize=10)
    ax.set(xlim=(0, 2), ylim=(0.91, 1.2))
    ax.set_xlabel("ω Δt  ·  proxy, not the solver's measured eigenvalue", labelpad=8)
    ax = grid[1, 0]
    for j, (pair, color) in enumerate([("A/B", ORANGE), ("A/C", BLUE), ("A/archive", TEAL)]):
        values = [data[i]["pairs"][pair]["overlap"] for i in ("25", "125", "550")]
        ax.bar(np.arange(3) + (j - 1) * 0.24, values, width=0.22, color=color, label=pair)
    ax.set_xticks(np.arange(3), ["Frame 25", "Frame 125", "Frame 550"])
    ax.set_xlabel("Share of mean-y potential gap in radial gradient energy", labelpad=8)
    ax.legend(frameon=False, loc="upper center", ncols=3, fontsize=9, borderaxespad=0.25)
    ax = grid[1, 1]
    obs = late["other_increments"]
    x = np.arange(2)
    for j, (field, color, label) in enumerate(
        [("phi", TEAL, "Potential"), ("elc_M1", BLUE, "Electron M1")]
    ):
        vals = [obs[field]["projection_of_mean"], obs[field]["projection_of_total"]]
        bars = ax.bar(x + (j - 0.5) * 0.35, vals, width=0.33, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in vals], padding=3, fontsize=10, color=INK)
    ax.set_xticks(x, ["Within mean-y error", "Within full-field error"])
    ax.set_xlabel("Cell-mean MSE  ·  634 other steps, training run 00193", labelpad=8)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    for ax in grid[1]:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, 1.1)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.audit.read_bytes())).savefig(
        Path(__file__).with_name("clock.png"), dpi=156, bbox_inches="tight", pad_inches=0.18
    )
