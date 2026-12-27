"""Draw two figures from the public run-level aggregates alone."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).parent
INK, SOFT, LINE = "#162e46", "#52667b", "#d7e3ea"
TEAL, RUST, PURPLE = "#007b7f", "#bd4e19", "#7153a5"
FIELDS = (
    "elc_M0",
    "ion_M0",
    "elc_M1",
    "ion_M1",
    "elc_M2par",
    "ion_M2par",
    "elc_M2perp",
    "ion_M2perp",
    "phi",
)
TICKS = ("e n", "i n", "e M1", "i M1", "e M2∥", "i M2∥", "e M2⊥", "i M2⊥", "φ")


def load(name):
    with (HERE / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def axis(fig, rect):
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, labelsize=10, colors=SOFT)
    ax.set_axisbelow(True)
    return ax


def title(fig, text, note):
    fig.text(0.028, 0.943, text, weight="bold", size=19, color=INK)
    fig.text(0.028, 0.9, note, color=SOFT, size=11)


def save(fig, name, foot):
    fig.text(0.028, 0.018, foot, color=SOFT, size=10)
    fig.savefig(HERE / (name + ".png"), dpi=165, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def heads():
    rows = load("heads")
    fig = plt.figure(figsize=(14, 10.6))
    title(
        fig,
        "Which heads does FAFT rely on for its next step?",
        "Increase in forecast MSE (%) when one temporal head uses its newest value only    /    Median of 16 validation simulations    /    +2 µs",
    )
    palette = LinearSegmentedColormap.from_list(
        "memory", ["#f0f7f8", "#86ccc5", "#087987", "#123960"]
    )
    norm = PowerNorm(gamma=0.42, vmin=0, vmax=58, clip=True)
    for i, left in enumerate([0.067, 0.555]):
        fig.text(left - 0.038, 0.843, f"Block {2 + i}", weight="bold", size=13, color=INK)
        ax = axis(fig, [left, 0.333, 0.418, 0.46])
        a = (
            np.array(
                [[float(r[k]) for k in ("median", *FIELDS)] for r in rows[i * 17 : (i + 1) * 17]]
            )
            * 100
        )
        ax.imshow(a, aspect="auto", norm=norm, cmap=palette)
        ax.axvline(0.5, lw=2.3, color="white")
        ax.set_xticks(range(10), ["All", *TICKS], fontsize=9.6)
        ax.xaxis.tick_top()
        ax.set_yticks(range(17), [f"H{j:02}" for j in range(1, 18)])
        for (u, v), x in np.ndenumerate(a):
            ax.text(
                v,
                u,
                f"{x:.1f}" if abs(x) >= 0.05 else "0.0",
                va="center",
                ha="center",
                color="white" if norm(x) > 0.55 else INK,
                fontsize=9.4,
                weight="bold" if v == 0 else "normal",
            )
    fig.text(
        0.028,
        0.275,
        "Which frames do three of these heads attend to?",
        size=13,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.028,
        0.242,
        "Mean attention at the newest query. A large weight need not imply a large effect; earlier layers can already transmit history.",
        size=10.4,
        color=SOFT,
    )
    for i, (key, col) in enumerate([("B2.H11", TEAL), ("B3.H03", PURPLE), ("B3.H09", RUST)]):
        row = next(r for r in rows if r["head"] == key)
        ax = axis(fig, [0.071 + 0.324 * i, 0.085, 0.252, 0.112])
        w = np.array([float(row[f"lag_{2 * j}us"]) for j in range(8)]) * 100
        ax.bar(range(8), w, color=col, width=0.7)
        ax.set_xticks(range(8), ["Now", "−2", "−4", "−6", "−8", "−10", "−12", "−14"])
        ax.grid(axis="y", color=LINE)
        ax.set_title(key, loc="left", fontsize=11, color=col, weight="bold")
        ax.set_ylim(0, 62)
        ax.set_yticks([0, 25, 50], ["0%", "25%", "50%"])
    save(
        fig,
        "heads",
        "Time in µs. e: electrons; i: ions. All: joint standardized MSE, not the average of field percentages. Color uses a power scale. Effects need not add.",
    )


def percent(ax, ticks):
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x", color=LINE)
    ax.axvline(0, color=SOFT, lw=0.9)


def contrast():
    probes = [r for r in load("decoding") if r["base"] == "HS"]
    transfer = [r for r in load("transfer") if r["panel"] == "other"]
    fig = plt.figure(figsize=(14, 8.8))
    title(
        fig,
        "What can we read from the 34 history signals?",
        "Reduction in readout MSE after adding the heads to eight local frames and a spatial encoding of the latest frame. Positive means better.",
    )
    fig.text(0.028, 0.823, "A    Unseen third moments at 1 MW", size=13, weight="bold", color=INK)
    fig.text(
        0.028,
        0.782,
        "Flow subtracted and weighted by density squared  /  4 cases",
        size=10.4,
        color=SOFT,
    )
    ax = axis(fig, [0.144, 0.418, 0.303, 0.299])
    ax.set_yticks(range(4), ["Electron ∥", "Electron ⊥", "Ion ∥", "Ion ⊥"])
    ax.set_ylim(3.55, -0.55)
    ax.set_xlim(-11, 11)
    percent(ax, [-10, -5, 0, 5, 10])
    for i, row in enumerate(probes[:4]):
        x, y = [100 * float(row[k]) for k in ("lower_kappa", "higher_kappa")]
        ax.plot([x, y], [i, i], color=LINE, lw=3)
        for z, c in ((x, RUST), (y, TEAL)):
            ax.plot(z, i, "o", color=c, ms=8)
            ax.text(z, i - 0.2, f"{z:+.1f}", color=c, ha="center", fontsize=10)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=c, label=l)
            for c, l in [(RUST, "κ 1.2 · |δ| 0.15"), (TEAL, "κ 1.8 · |δ| 0.60")]
        ],
        bbox_to_anchor=(0.5, -0.13),
        loc="upper center",
        ncols=2,
        frameon=False,
        fontsize=10,
        handletextpad=0.3,
        columnspacing=1.5,
    )
    fig.text(
        0.52, 0.823, "B    Next 2 µs change at the other powers", size=13, weight="bold", color=INK
    )
    fig.text(0.52, 0.782, "Median over 12 cases at 0.1, 0.5 and 5 MW", size=10.4, color=SOFT)
    ax = axis(fig, [0.65, 0.418, 0.316, 0.299])
    ax.set_yticks(
        range(9),
        [
            "Electron density",
            "Ion density",
            "Electron M1",
            "Ion M1",
            "Electron M2∥",
            "Ion M2∥",
            "Electron M2⊥",
            "Ion M2⊥",
            "Potential",
        ],
    )
    ax.set_ylim(8.6, -0.6)
    x = np.array([float(r["median"]) for r in transfer]) * 100
    control = np.array([float(r["shift_gain"]) for r in transfer]) * 100
    ax.barh(range(9), x, color=PURPLE, height=0.61, label="Aligned")
    ax.scatter(
        control,
        range(9),
        marker="D",
        c=INK,
        s=35,
        edgecolors="white",
        lw=0.8,
        zorder=3,
        label="Half-period offset",
    )
    ax.set_xlim(min(control.min() - 2, -2), max(x.max(), control.max()) + 6)
    percent(ax, np.arange(0, max(x.max(), control.max()) + 4, 10))
    for i, v in enumerate(x):
        ax.text(v + 0.7, i, f"{v:.1f}", va="center", color=INK, fontsize=9.8)
    ax.legend(
        bbox_to_anchor=(0.5, -0.13),
        loc="upper center",
        ncols=2,
        frameon=False,
        fontsize=10,
        handletextpad=0.6,
        columnspacing=1.5,
    )
    fig.text(
        0.028,
        0.244,
        "C    A different question: does FAFT use the density signal?",
        weight="bold",
        size=13,
        color=INK,
    )
    fig.text(
        0.028,
        0.201,
        "Increase in FAFT’s own electron density MSE, not the readout error. Block 2, head 11  /  12 cases at the other powers.",
        size=10.4,
        color=SOFT,
    )
    d = next(
        r
        for r in load("directions")
        if r["label"] == "next_2us_elc_M0" and r["field"] == "elc_M0" and r["panel"] == "other"
    )
    for i, (k, l, c) in enumerate(
        [
            ("rotated", "Equal-size control", SOFT),
            ("median", "Remove density readout", TEAL),
            ("whole_head", "Remove whole history signal", PURPLE),
        ]
    ):
        x = 0.028 + 0.326 * i
        fig.text(x, 0.113, f"{100 * float(d[k]):+.1f}%", weight="bold", size=21, color=c)
        fig.text(x, 0.073, l, size=11, color=INK)
    save(
        fig,
        "signals",
        "A: mean gain over the two signs per geometry. B: control shifts the signals by 12 binormal cells. C: medians; the readout can also carry other information.",
    )


if __name__ == "__main__":
    heads()
    contrast()
