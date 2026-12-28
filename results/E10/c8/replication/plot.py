"""E10-C8-R · public aggregate plot. Matplotlib 3.11.2."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).parent
TEAL, ORANGE, INK, GRAY, BLUE = "#007E76", "#C0581A", "#122F45", "#536B80", "#495BA7"


def read(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def heatmap(ax):
    rows = [
        r
        for r in read("cases")
        if r["region"] == "all" and r["window"] == "terminal" and r["pilot"] == "0"
    ]
    kappa = sorted({float(r["kappa"]) for r in rows})
    delta = sorted({float(r["delta"]) for r in rows}, reverse=True)
    cells = np.full((len(delta), len(kappa)), np.nan)
    for i, d in enumerate(delta):
        for j, k in enumerate(kappa):
            v = [
                1 - float(r["half"]) / float(r["E"])
                for r in rows
                if float(r["kappa"]) == k and float(r["delta"]) == d
            ]
            if v:
                cells[i, j] = 100 * np.median(v)
    cmap = LinearSegmentedColormap.from_list("pressure", ["#E7F5F0", TEAL, INK])
    cmap.set_bad("#f3f4f6")
    im = ax.imshow(cells, aspect="auto", cmap=cmap)
    for (i, j), val in np.ndenumerate(cells):
        ax.text(
            j,
            i,
            f"{val:.0f}" if np.isfinite(val) else "–",
            ha="center",
            va="center",
            color="white" if np.isfinite(val) and im.norm(val) > 0.42 else INK,
            fontsize=9.5,
        )
    ax.set(
        yticks=range(len(delta)),
        yticklabels=[f"{v:+.2f}" for v in delta],
        xticks=range(len(kappa)),
        xticklabels=[f"{v:g}" for v in kappa],
        xlabel="Elongation κ",
        ylabel="Triangularity δ",
    )
    ax.set_title("A   Loss reduction vs measured E×B (%)", loc="left", weight="bold", pad=12)


def response(ax):
    rows = [
        r
        for r in read("sweep")
        if r["window"] == "terminal" and r["signal"] == "spatial" and r["panel"] == "new212"
    ]
    ax.axvline(0.5, linestyle="--", lw=1, color=GRAY)
    for region, name, color in [
        ("closed", "Closed", TEAL),
        ("all", "Whole grid", INK),
        ("sol", "Open", ORANGE),
    ]:
        use = [r for r in rows if r["region"] == region and 0 <= float(r["alpha"]) <= 1]
        x = [float(r["alpha"]) for r in use]
        y = [float(r["mean_skill"]) * 100 for r in use]
        ax.plot(x, y, marker="o", markersize=4, color=color, label=name, linewidth=2)
    ax.set(
        xlabel="Electron drift coefficient α",
        ylabel="Mean phase skill (%)",
        xticks=np.arange(0, 1.01, 0.1),
    )
    ax.grid(axis="y", alpha=0.22)
    ax.set_title("B   Same rule, different regions", loc="left", weight="bold", pad=12)
    ax.legend(loc="lower left", frameon=False, fontsize=9.5)


def radial(ax):
    rows = [
        r
        for r in read("phase")
        if r["window"] == "terminal" and r["panel"] == "new212" and r["region"].startswith("x")
    ]
    x = (2 * np.arange(18) + 1 - 12) * 10 / 3
    ax.axvline(0, color=GRAY, ls="--", lw=1.1)
    ax.axhline(0, color=GRAY, lw=0.6)
    for tag, name, color in [
        ("E", "E×B", GRAY),
        ("half", "½ electron", TEAL),
        ("spatial", "Spatial map", BLUE),
    ]:
        ref = "E" if tag == "half" else tag
        col = "skill_half" if tag == "half" else "skill_reference"
        vals = [100 * float(r[col]) for r in rows if r["reference"] == ref]
        ax.plot(x, vals, marker="o", ms=3, color=color, label=name, lw=2)
    ax.set(xlabel="Radial coordinate relative to LCFS (mm)", ylabel="Median phase skill (%)")
    ax.grid(axis="y", alpha=0.2)
    ax.set_title(
        "C   Performance across the last closed surface", loc="left", weight="bold", pad=12
    )
    ax.legend(loc="best", frameon=False, fontsize=9)


def species(ax):
    rows = {
        (r["region"], r["sample"]): r
        for r in read("changes")
        if r["panel"] == "new212" and r["rule"] == "half" and r["reference"] == "ion"
    }
    labels = [
        ("closed", "levels", "Closed · levels"),
        ("closed", "all", "Closed · changes"),
        ("closed", "top20", "Closed · largest gap"),
        ("sol", "levels", "Open · levels"),
        ("sol", "all", "Open · changes"),
    ]
    for j, (region, sample, label) in enumerate(labels):
        rec = rows[region, sample]
        assert int(rec["observed"]) == 212
        n = int(rec["wins"])
        for start, count, color in [(0, n, TEAL), (n, 212 - n, ORANGE)]:
            ax.barh(4 - j, count, left=start, color=color, height=0.57)
            if count >= 13:
                ax.text(
                    start + count / 2,
                    4 - j,
                    str(count),
                    color="white",
                    ha="center",
                    va="center",
                    weight="bold",
                    size=9.5,
                )
    ax.set(
        yticks=np.arange(5)[::-1],
        yticklabels=[label for _, _, label in labels],
        xlim=(0, 212),
        xticks=(0, 53, 106, 159, 212),
        xlabel="Simulations with lower modal loss",
    )
    ax.set_title("D   Electron vs signed ion correction", loc="left", weight="bold", pad=12)
    ax.text(0, -0.268, "½ electron", color=TEAL, transform=ax.transAxes, weight="bold", size=10)
    ax.text(
        1,
        -0.268,
        "−0.685 ion",
        color=ORANGE,
        transform=ax.transAxes,
        ha="right",
        weight="bold",
        size=10,
    )


def main():
    plt.rcParams.update(
        {
            "font.size": 10.6,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#ccd6dc",
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, grid = plt.subplots(2, 2, figsize=(12.7, 8.7))
    fig.subplots_adjust(left=0.097, right=0.965, top=0.82, bottom=0.155, wspace=0.52, hspace=0.55)
    fig.text(
        0.035,
        0.937,
        "Can pressure predict the motion of the density pattern?",
        size=19,
        weight="bold",
    )
    fig.text(
        0.035,
        0.885,
        "E10-C8-R    /    212 simulations outside calibration    /    Gkeyll density    /    +2 µs",
        color=GRAY,
        size=12,
    )
    for ax, fn in zip(grid.flat, (heatmap, response, radial, species), strict=True):
        fn(ax)
    fig.text(
        0.035,
        0.026,
        "A: median across available powers; dashes outside replication.    B–C: skill vs no motion.    D: largest 20% disagreement within each run.",
        size=10,
        color=GRAY,
    )
    fig.savefig(HERE / "replication.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
