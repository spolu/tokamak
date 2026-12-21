"""Draw the TCV radial comparisons from aggregate CSVs only."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).parent
BLUE, ORANGE, INK, SOFT = "#0969b1", "#db5b18", "#162f46", "#47617b"
NAMES = {"B": "Gkeyll", "C": "FAFT zero-shift XL 1M", "input4": "Four input frames"}
COLORS = {"B": BLUE, "C": ORANGE, "input4": "#8995a2"}
STYLE = {"B": "-", "C": (0, (5, 1.7)), "input4": (0, (1.3, 1.7))}
F4 = [
    ("ne_rel", "Density RMS\n% of mean", 100),
    ("phi_rel", "Potential RMS\n% of mean $T_e/e$", 100),
    ("ne_skew", "Density\nskewness", 1),
    ("exb_turb", "Turbulent $E×B$ flux\n$10^{21}$ m$^{-2}$ s$^{-1}$", 1e-21),
]
TRANSPORT = [
    ("exb_skew", "Turbulent flux\nskewness", 1),
    ("exb_corr", "Density–velocity\ncorrelation", 1),
    ("Qe", "Electron heat flux\nkW m$^{-2}$", 1e-3),
    ("Qi", "Ion heat flux\nkW m$^{-2}$", 1e-3),
]
SHAPE = [
    ("ne", "Δ Electron density\n$10^{18}$ m$^{-3}$", 1e-18),
    ("Te", "Δ Electron temp.\neV", 1),
    ("Ti", "Δ Ion temp.\neV", 1),
    ("exb_turb", "Δ Turbulent $E×B$ flux\n$10^{21}$ m$^{-2}$ s$^{-1}$", 1e-21),
]


def draw(filename, title, labels, contrast=False, *, power=1):
    dest = HERE if power == 1 else HERE / "profiles" / f"{power:g}MW"
    with (dest / ("shaping.csv" if contrast else "fig11.csv")).open() as f:
        rows = [r for r in csv.DictReader(f) if float(r["power_MW"]) == power]
    delta = "abs_delta" if contrast else "delta"
    groups = sorted({(float(r["kappa"]), float(r[delta])) for r in rows})
    series = ["B", "C", "input4"] if contrast else ["B", "C"]
    cols = len(groups)
    if cols != (2 if contrast else 4):
        raise ValueError("Incomplete shape panel")
    width = 10.8 if contrast else 14.8
    fig, grid = plt.subplots(4, cols, figsize=(width, 10.8), sharex=True, sharey="row")
    left = 1.98 / width
    fig.subplots_adjust(left=left, right=0.981, top=0.832, bottom=0.112, wspace=0.085, hspace=0.16)
    fig.text(0.03, 0.946, title, fontsize=18, fontweight="bold", color=INK)
    subtitle = (
        "Positive minus negative triangularity  ·  same elongation and heating power"
        if contrast
        else f"TCV outboard midplane  ·  {power:g} MW  ·  matched 200 µs windows  ·  one free rollout per shape"
    )
    fig.text(0.03, 0.911, subtitle, fontsize=11, color=SOFT)
    handles = [Line2D([], [], lw=2.2, ls=STYLE[k], color=COLORS[k], label=NAMES[k]) for k in series]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.021, 0.876),
        ncol=len(series),
        frameon=False,
        handlelength=3.0,
        labelcolor=INK,
        fontsize=10.5,
    )
    for col, (kappa, tri) in enumerate(groups):
        data = [r for r in rows if (float(r["kappa"]), float(r[delta])) == (kappa, tri)]
        shape = f"κ = {kappa:.1f}   ·   " + (
            f"δ = ±{tri:.2f}   ·   1 MW" if contrast else f"δ = {tri:+.2f}".replace("-", "−")
        )
        grid[0, col].set_title(shape, color=INK, fontsize=11.5, fontweight="bold", pad=9)
        for row, (k, label, factor) in enumerate(labels):
            ax = grid[row, col]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e4e9ef", lw=0.7)
            ax.axvline(0, color="#7c8893", lw=0.9, ls=":", zorder=1)
            ax.axhline(0, color="#b4bfca", lw=0.85, zorder=1)
            for side in series:
                group = sorted(
                    [r for r in data if r["metric"] == k and (contrast or r["window"] == side)],
                    key=lambda r: int(r["cell"]),
                )
                if [int(r["cell"]) for r in group] != list(range(1, 35)):
                    raise ValueError("Missing interior cell")
                x = [float(r["x_cm"]) for r in group]
                y = np.array([float(r[side if contrast else "value"]) for r in group]) * factor
                if not contrast:
                    err = np.array([float(r["block_se"] or "nan") for r in group]) * factor
                    ax.fill_between(x, y - err, y + err, color=COLORS[side], alpha=0.14, lw=0)
                ax.plot(
                    x,
                    y,
                    color=COLORS[side],
                    lw=1.6 if side == "input4" else 2,
                    ls=STYLE[side],
                    zorder=2 if side == "input4" else 3,
                )
            ax.spines[["right", "top"]].set_visible(False)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color("#bdcad5")
            ax.tick_params(labelsize=9.5, colors=SOFT, length=2)
            ax.set_xticks(np.arange(-3, 8, 2) if not contrast else np.arange(-3, 8))
            ax.set_xlim(-3.65, 7.65)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            if not col:
                ax.set_ylabel(
                    label, fontsize=10.5, rotation=0, ha="right", va="center", color=INK, labelpad=19
                )
    for row in grid:
        lo, hi = row[0].get_ylim()
        if lo < 0 and lo > -0.07 * hi:
            row[0].set_ylim(bottom=min(0, min(ax.dataLim.y0 for ax in row) * 1.12))
    fig.text(
        (1 + left) / 2,
        0.059,
        "Radial coordinate relative to the separatrix (cm)    ·    SOL to the right of zero",
        color=INK,
        ha="center",
        fontsize=11,
    )
    note = (
        "Dotted curves: contrast already visible at initialization. Near-zero differences can reverse sign between windows."
        if contrast
        else "Bands: ±1 block jackknife SE (five 40 µs blocks), omitted for flagged long memory. Estimates include drifting windows. No clipping."
    )
    fig.text(0.03, 0.018, note, fontsize=9.3, color=SOFT)
    fig.savefig(dest / filename, dpi=165, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


if __name__ == "__main__":
    draw("fig11.png", "Turbulence across four unseen plasma shapes", F4)
    draw("fig11-transport.png", "Transport bursts and conductive heat flux", TRANSPORT)
    draw("shaping.png", "What changes when triangularity flips?", SHAPE, contrast=True)
