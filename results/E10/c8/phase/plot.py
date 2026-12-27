"""E10-C8-P figures, generated only from public aggregate measurements."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).parent
TEAL, RUST, PURPLE = "#007b7f", "#bc4e18", "#7050a0"
INK, GRAY, LINE = "#142e46", "#50677a", "#dae6eb"


def rows(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def axis(fig, rect):
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5, labelsize=10, colors=GRAY)
    return ax


def title(fig, name, note):
    fig.text(0.028, 0.944, name, size=19, weight="bold", color=INK)
    fig.text(0.028, 0.901, note, size=11, color=GRAY)


def label(fig, x, y, name, note):
    fig.text(x, y, name, size=12.4, weight="bold", color=INK)
    fig.text(x, y - 0.037, note, size=10, color=GRAY)


def save(fig, name, note):
    fig.text(0.028, 0.023, note, color=GRAY, size=9.8)
    fig.savefig(HERE / (name + ".png"), dpi=165, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def bars(ax, table, keys, metric, step):
    a = np.array([100 * float(table[k][metric]) for k, _, _ in keys])
    y = np.arange(len(a))
    ax.barh(y, a, color=[c for _, _, c in keys], height=0.62)
    ax.set_ylim(len(y) - 0.45, -0.55)
    ax.set_yticks(y, [l for _, l, _ in keys])
    ax.set_xlim(min(0, min(a) * 2), max(a) * 1.23)
    ax.set_xticks(np.arange(0, max(a) * 1.1, step))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x", color=LINE)
    ax.axvline(0, color=GRAY, lw=0.8)
    for i, x in enumerate(a):
        ax.text(max(x, 0) + 0.025 * max(a), i, f"{x:.1f}%", va="center", color=INK, size=9.6)


def phase():
    fig = plt.figure(figsize=(14, 9.3))
    title(
        fig,
        "The learned phase follows the mean electric drift",
        "E10-C8-P   /   B2.H11   /   A 2 µs forecast of the leading pair   /   Medians over 16 validation simulations",
    )
    label(
        fig,
        0.028,
        0.826,
        "A    Can we predict the rotation?",
        "Reduction in weighted phase loss versus no motion · 304 transitions",
    )
    p = {r["rule"]: r for r in rows("prediction") if r["signal"] == "pair" and r["region"] == "all"}
    bars(
        axis(fig, [0.177, 0.517, 0.29, 0.238]),
        p,
        [
            ("reverse", "Reverse drift", GRAY),
            ("radial", "Radial only", GRAY),
            ("fluctuation", "Fluctuation only", GRAY),
            ("previous", "Repeat last rotation", PURPLE),
            ("physical", "Measured E×B", TEAL),
            ("binormal", "Binormal only", TEAL),
            ("mean", "Mean flow only", TEAL),
        ],
        "phase",
        20,
    )
    label(
        fig,
        0.529,
        0.826,
        "B    A single speed does not fit both regions",
        "Same loss reduction · 1× is the displacement computed from Gkeyll",
    )
    ax = axis(fig, [0.58, 0.517, 0.382, 0.238])
    ax.grid(color=LINE)
    for name, color, legend in [
        ("closed", TEAL, "Closed region"),
        ("sol", RUST, "Scrape-off layer"),
    ]:
        data = [
            r
            for r in rows("speed")
            if r["signal"] == "pair" and r["region"] == name and float(r["multiplier"]) >= 0
        ]
        x = [float(r["multiplier"]) for r in data]
        y = [100 * float(r["phase"]) for r in data]
        ax.plot(x, y, "o-", label=legend, color=color, ms=5, lw=2.1)
    ax.axhline(0, color=GRAY, lw=0.9)
    ax.axvline(1.25, color=PURPLE, lw=1, ls="--")
    ax.text(1.28, -30, "Pilot choice", color=PURPLE, size=9.4)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xticks([0, 0.5, 1, 1.25, 1.5, 2], ["0", "0.5×", "1×", "1.25×", "1.5×", "2×"])
    ax.set_ylim(-45, 77)
    ax.legend(loc="lower left", frameon=False, fontsize=9.6)
    label(
        fig,
        0.028,
        0.416,
        "C    Does FAFT use this rotation?",
        "Electron density MSE increase vs intact FAFT · 64 separate histories",
    )
    table = {r["rule"]: r for r in rows("edits") if r["field"] == "elc_M0"}
    bars(
        axis(fig, [0.177, 0.112, 0.29, 0.228]),
        table,
        [
            ("no_rotation", "Remove rotation", RUST),
            ("no_amplitude", "Remove amplitude change", GRAY),
            ("physical", "Restore with E×B", TEAL),
            ("previous", "Repeat last rotation", PURPLE),
            ("pilot_speed", "Restore with 1.25× E×B", TEAL),
        ],
        "mse_change",
        10,
    )
    label(
        fig,
        0.529,
        0.416,
        "D    How much of the lost effect returns?",
        "Recovery of the density forecast relative to removing rotation",
    )
    ax = axis(fig, [0.68, 0.112, 0.282, 0.228])
    items = [
        ("reverse", "Reverse drift", GRAY),
        ("physical", "Measured E×B", TEAL),
        ("previous", "Repeat last rotation", PURPLE),
        ("pilot_speed", "1.25× E×B", TEAL),
    ]
    for i, (k, _, color) in enumerate(items):
        lo, v, hi = [100 * float(table[k][m]) for m in ("recovery_lo", "recovery", "recovery_hi")]
        ax.plot([lo, hi], [i, i], color=color, lw=1.5, marker="|", ms=10)
        ax.scatter(v, i, c=color, s=52, zorder=3)
        ax.text(
            v,
            i - 0.22,
            f"{v:.1f}%",
            ha="center",
            color=color,
            size=10,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.5},
        )
    ax.set_xlim(-26, 88)
    ax.set_ylim(3.43, -0.63)
    ax.set_yticks(range(4), [label for _, label, _ in items])
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.grid(axis="x", color=LINE)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    save(
        fig,
        "phase",
        "A–B predict a phase measured on the next solver state. C–D change only the preceding token’s pair in FAFT. Lines in D span runs, not confidence intervals.",
    )


def mean_flow():
    fig = plt.figure(figsize=(14, 7.9))
    title(
        fig,
        "A frozen flow profile predicts phase almost as well as an updated one",
        "Binormal velocity averaged around each periodic ring   /   Same 18 later histories per case   /   Phase loss reduction against no motion",
    )
    label(
        fig,
        0.028,
        0.807,
        "A    Which velocity measurements matter?",
        "Current, held at the first observation, or averaged over training pilots",
    )
    series = {
        r["rule"]: r for r in rows("profiles") if r["region"] == "all" and r["signal"] == "pair"
    }
    ax = axis(fig, [0.19, 0.407, 0.28, 0.317])
    keys = ["full_xy", "current", "frozen", "training"]
    y = np.arange(4)
    for offset, speed, col, name in [
        (-0.17, "1", TEAL, "Measured units"),
        (0.17, "1.25", PURPLE, "1.25×"),
    ]:
        x = np.array([float(series[k + "_" + speed]["phase"]) for k in keys]) * 100
        ax.barh(y + offset, x, height=0.3, color=col, label=name)
        for i, v in enumerate(x):
            ax.text(v + 1, i + offset, f"{v:.1f}%", va="center", size=9.6, color=INK)
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(0, 83)
    ax.set_yticks(y, ["Full local drift", "Current mean", "Frozen per simulation", "Training mean"])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x", color=LINE)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncols=2, frameon=False, fontsize=9.7)
    label(
        fig,
        0.526,
        0.807,
        "B    Check individual spatial modes",
        "Direct phase shift by the current mean · no radial interpolation",
    )
    ax = axis(fig, [0.58, 0.407, 0.38, 0.317])
    ax.grid(color=LINE)
    for area, col, name in [("closed", TEAL, "Closed region"), ("sol", RUST, "Scrape-off layer")]:
        for multiplier, ls in [("1", "-"), ("1.25", "--")]:
            lines = [
                r
                for r in rows("modes")
                if r["signal"] == "pair" and r["region"] == area and r["multiplier"] == multiplier
            ]
            ax.plot(
                range(1, 6),
                [100 * float(r["phase"]) for r in lines],
                ls=ls,
                marker="o",
                ms=4,
                color=col,
                lw=2,
                label=name if multiplier == "1" else None,
            )
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Binormal mode on the 12-patch grid", color=GRAY)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, frameon=False, fontsize=9.7)
    label(
        fig,
        0.028,
        0.236,
        "C    Do overlapping histories create the result?",
        "No. The drift still predicts the phase when we encode each frame independently.",
    )
    for i, (k, desc) in enumerate(
        [
            ("pair", "Eight observations"),
            ("single", "One observation"),
            ("density", "Density control"),
            ("potential", "Potential control"),
        ]
    ):
        src = rows("disjoint") if k == "single" else rows("prediction")
        item = next(
            r
            for r in src
            if r["rule"] == "physical" and r["region"] == "all" and r.get("signal", "single") == k
        )
        x = 0.028 + 0.247 * i
        fig.text(
            x,
            0.113,
            f"{100 * float(item['phase']):.1f}%",
            size=18,
            color=TEAL if i < 2 else GRAY,
            weight="bold",
        )
        fig.text(x, 0.075, desc, size=10.4, color=INK)
    save(
        fig,
        "mean",
        "B: solid lines use the measured speed; dashed lines use 1.25×. C: full 19-transition panel. Density and potential use a spatial Hilbert transform instead of FAFT.",
    )


if __name__ == "__main__":
    phase()
    mean_flow()
