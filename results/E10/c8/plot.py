"""Draw the frozen C8 results from public aggregates. No model or field access."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
INK, SOFT, LINE = "#172f47", "#52677a", "#dbe6ea"
TEAL, RUST, PURPLE = "#007e82", "#bc4e18", "#7755a3"


def canvas(title, note, *, height=8.2):
    fig = plt.figure(figsize=(13.5, height))
    fig.text(0.026, 0.935, title, size=19, weight="bold", color=INK)
    fig.text(0.026, 0.887, note, size=11, color=SOFT)
    return fig


def save(fig, name, foot):
    fig.text(0.026, 0.022, foot, color=SOFT, size=10)
    fig.savefig(HERE / f"{name}.png", dpi=165, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def axes(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, colors=SOFT, labelsize=10)
    return ax


def label(fig, x, y, title, caption):
    fig.text(x, y, title, color=INK, fontsize=12, weight="bold")
    fig.text(x, y - 0.037, caption, color=SOFT, fontsize=10)


def weights(data):
    w = data["weights"]
    fig = canvas(
        "What the first and last weight matrices amplify",
        "FAFT zero-shift XL   /   8 observations   /   28.05M parameters   /   startup-reweighted, relative L2",
        height=7.4,
    )
    label(
        fig,
        0.026,
        0.80,
        "A    Reading a 2 × 2 × 2 patch",
        "Encoder gain for each unit pattern in standardized inputs",
    )
    ax = axes(fig, [0.113, 0.17, 0.405, 0.54])
    values = np.asarray(w["gains"])
    ax.imshow(
        values,
        cmap=LinearSegmentedColormap.from_list("gain", ["#f0f7f7", "#97d2c9", "#005867"]),
        vmin=0,
        vmax=4,
        aspect="auto",
    )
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
            "Potential φ",
        ],
    )
    ax.set_xticks(range(8), ["Mean", "z", "y", "yz", "x", "xz", "xy", "xyz"])
    for (i, j), v in np.ndenumerate(values):
        ax.text(
            j, i, f"{v:.2f}", color="white" if v > 2.9 else INK, fontsize=9.8, ha="center", va="center"
        )
    fig.text(
        0.026,
        0.078,
        "x: radial     y: binormal     z: parallel     xy: alternating in both x and y",
        size=9.6,
        color=SOFT,
    )
    label(
        fig,
        0.57,
        0.80,
        "B    Four strongest input directions",
        "Mean squared projection onto three disjoint subspaces",
    )
    label(
        fig,
        0.57,
        0.435,
        "C    Four strongest output directions",
        "Same calculation on the decoded fields",
    )
    for bottom, rows in [
        (
            0.50,
            [
                ("Density difference", w["overlap"]["difference"], TEAL),
                ("Potential", w["overlap"]["potential"], PURPLE),
                ("All other inputs", 1 - w["overlap"]["difference"] - w["overlap"]["potential"], SOFT),
            ],
        ),
        (
            0.135,
            [
                ("Electron M1", w["decoder_fraction"][2], RUST),
                ("Other eight fields", 1 - w["decoder_fraction"][2], SOFT),
            ],
        ),
    ]:
        right = axes(fig, [0.705, bottom, 0.27, 0.20])
        right.set_xlim(0, 1.18)
        right.set_ylim(len(rows) - 0.5, -0.5)
        right.set_xticks([])
        right.set_yticks(range(len(rows)), [name for name, _, _ in rows])
        for i, (_, v, col) in enumerate(rows):
            right.barh(i, v, color=col, height=0.52)
            right.text(v + 0.025, i, f"{100 * v:.1f}%", va="center", size=10.4, color=INK)
    fig.text(
        0.57, 0.076, "Input groups: mean, x, y and xy patterns, constant along z.", size=9.6, color=SOFT
    )
    save(
        fig,
        "weights",
        "The first four input directions carry 26.7% of the encoder’s squared weight norm. Projection shares are not fractions of forecast skill.",
    )


def mechanism(data):
    diag = data["validation"]
    err = diag["error"]
    fig = canvas(
        "What changes when we intervene on the frozen network?",
        "FAFT XL C8   /   +2 µs forecast   /   medians over 16 validation simulations   /   negative or positive triangularity at four powers",
    )
    label(
        fig,
        0.026,
        0.81,
        "A    Removing two potential differences",
        "Median error ratio vs intact, at the warm origin (log scale)",
    )
    ax = axes(fig, [0.166, 0.558, 0.293, 0.165])
    ax.set_xscale("log")
    ax.set_xlim(0.83, 72)
    ax.set_ylim(1.7, -0.7)
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1×", "2×", "5×", "10×", "20×", "50×"])
    ax.minorticks_off()
    ax.grid(axis="x", color=LINE)
    ax.set_yticks([0, 1], ["Equal-size controls", "Delete φₓ and φᵧ"])
    for i, (k, col) in enumerate([("rotated", SOFT), ("cut", RUST)]):
        ratio = data["orientation"][k]["median"]
        ax.barh(i, ratio - 1, left=1, height=0.49, color=col)
        ax.text(ratio * 1.1, i, f"{ratio:.2f}×", va="center", color=INK, fontsize=11)
    label(
        fig,
        0.527,
        0.81,
        "B    Density moves across the potential gradient",
        "Cosine with the E×B displacement template · closed region",
    )
    ax = axes(fig, [0.661, 0.55, 0.31, 0.169])
    ax.set_xlim(0, 1.05)
    ax.set_ylim(1.6, -0.6)
    ax.set_yticks([0, 1], ["Radial gradient", "Binormal gradient"])
    ax.grid(axis="x", color=LINE)
    styles = [
        ("", TEAL, "Intact"),
        ("_cut", RUST, "Delete φₓ and φᵧ"),
        ("_parallel", SOFT, "Same-axis control"),
    ]
    for i, k in enumerate(("x", "y")):
        for suffix, col, _ in styles:
            v = diag["drift"][k + suffix]["interior"]["cosine"]["median"]
            ax.plot(v, i, "o", color=col, ms=8)
            ax.text(v, i - 0.22, f"{v:.2f}", ha="center", color=col, size=10)
    fig.legend(
        handles=[Line2D([], [], marker="o", ls="", color=c, label=s) for _, c, s in styles],
        loc="center left",
        bbox_to_anchor=(0.552, 0.46),
        ncol=3,
        fontsize=9.3,
        frameon=False,
        handletextpad=0.25,
        columnspacing=1.1,
    )
    label(
        fig,
        0.026,
        0.398,
        "C    Keep fewer real observations",
        "Median error ratio vs eight frames · same weights, no padding",
    )
    label(
        fig,
        0.527,
        0.398,
        "D    Block access to the past at one layer",
        "Median error increase · other layers retain the full history",
    )
    for left, width, keys, ticks, change in [
        (
            0.067,
            0.397,
            ["suffix_1", "suffix_2", "suffix_4", "full"],
            ["1 frame", "2 frames", "4 frames", "8 frames"],
            False,
        ),
        (0.584, 0.387, [f"block_{j}" for j in range(1, 7)], [f"B{j}" for j in range(1, 7)], True),
    ]:
        ax = axes(fig, [left, 0.105, width, 0.209])
        ax.set_xticks(range(len(keys)), ticks)
        ax.grid(axis="y", color=LINE)
        y = np.array([err[k]["ratio"]["median"] for k in keys])
        y = (y - 1) * 100 if change else y
        ax.bar(
            range(len(y)),
            y,
            color=[PURPLE if change and i in (1, 2) else TEAL for i in range(len(y))],
            width=0.57,
        )
        ax.set_ylim(0, max(y) * 1.25)
        for i, v in enumerate(y):
            ax.text(
                i,
                v + 0.04 * max(y),
                f"+{v:.0f}%" if change else f"{v:.2f}×",
                ha="center",
                color=INK,
                fontsize=10,
            )
        if change:
            ax.set_yticks([0, 20, 40, 60, 80], ["0%", "20%", "40%", "60%", "80%"])
        else:
            ax.axhline(1, color=SOFT, ls="--", lw=1)
    save(
        fig,
        "mechanism",
        "Errors are standardized nine-field MSE. B–D use three histories per case. Interventions test the model, not perturbed Gkeyll trajectories.",
    )


if __name__ == "__main__":
    summary = json.loads((HERE / "summary.json").read_bytes())
    weights(summary)
    mechanism(summary)
