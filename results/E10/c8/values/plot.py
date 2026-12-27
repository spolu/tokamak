"""E10-C8-V aggregate figures. Read only the published tables."""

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
    fig.text(0.028, 0.943, name, size=19, weight="bold", color=INK)
    fig.text(0.028, 0.898, note, size=11, color=GRAY)


def label(fig, x, y, name, note):
    fig.text(x, y, name, size=12.4, weight="bold", color=INK)
    fig.text(x, y - 0.039, note, size=10, color=GRAY)


def save(fig, name, note):
    fig.text(0.028, 0.021, note, size=9.8, color=GRAY)
    fig.savefig(HERE / (name + ".png"), dpi=165, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def bars(ax, names, x, colors, step, places=1):
    y = np.arange(len(x))
    ax.barh(y, x, color=colors, height=0.58)
    ax.set_ylim(len(y) - 0.45, -0.55)
    ax.set_yticks(y, names)
    ax.set_xlim(min(0, min(x) * 1.3), max(x) * 1.25)
    ax.set_xticks(np.arange(0, max(x) * 1.15, step))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x", color=LINE)
    for i, val in enumerate(x):
        ax.text(
            max(val, 0) + max(x) * 0.025, i, f"{val:.{places}f}%", va="center", color=INK, size=9.7
        )


def values():
    fig = plt.figure(figsize=(14, 9.3))
    title(
        fig,
        "What does the density-sensitive head remember?",
        "E10-C8-V   /   Block 2, head 11   /   Pilot fits evaluated on 16 validation simulations   /   Medians over runs",
    )
    label(
        fig,
        0.028,
        0.825,
        "A    Two directions dominate the 32 values",
        "Cumulative fraction of projected signal power · pilot basis",
    )
    ax = axis(fig, [0.078, 0.54, 0.371, 0.211])
    for signal, key, col in [
        ("fluctuation", "Binormal fluctuation", TEAL),
        ("change", "Change over 2 µs", PURPLE),
    ]:
        a = [r for r in rows("principal") if r["signal"] == signal]
        x = np.arange(1, 33)
        y = np.array([100 * float(r["cumulative"]) for r in a])
        ax.plot(x, y, color=col, label=key, lw=2.5)
        ax.scatter(2, y[1], s=42, zorder=3, color=col)
        ax.text(
            2.4, y[1] + (2.0 if col == PURPLE else -4.5), f"{y[1]:.1f}%", color=col, fontsize=10
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    ax.set_xlim(0.97, 34)
    ax.set_ylim(45, 103)
    ax.set_yticks([50, 65, 80, 95])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(color=LINE)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    label(
        fig,
        0.523,
        0.825,
        "B    What can we read out from V?",
        "Fluctuation power explained by one linear map per physical target",
    )
    decode = {
        r["field"]: 100 * float(r["explained"])
        for r in rows("decoding")
        if r["signal"] == "fluctuation"
    }
    fields = [
        ("vx", "Radial E×B velocity"),
        ("Ey", "Binormal electric field"),
        ("phi", "Potential"),
        ("common", "Common density"),
        ("dn_dy", "Density gradient in y"),
        ("imbalance", "Density imbalance"),
        ("anisotropy_i", "Ion anisotropy proxy"),
    ]
    bars(
        axis(fig, [0.70, 0.54, 0.271, 0.213]),
        [name for _, name in fields],
        [decode[k] for k, _ in fields],
        TEAL,
        20,
    )
    label(
        fig,
        0.028,
        0.413,
        "C    Which inputs affect density through V?",
        "Electron density MSE increase · shift only the value-producing inputs",
    )
    edited = {
        r["edit"]: 100 * float(r["mse_change"])
        for r in rows("interventions")
        if r["field"] == "elc_M0"
    }
    changed = [
        ("common", "Common density"),
        ("phi", "Potential"),
        ("M2par", "Both M2∥"),
        ("M2perp", "Both M2⊥"),
        ("M1e", "Electron M1"),
        ("charge", "Density imbalance"),
        ("M1i", "Ion M1"),
    ]
    bars(
        axis(fig, [0.165, 0.105, 0.288, 0.225]),
        [name for _, name in changed],
        [edited[k] for k, _ in changed],
        RUST,
        5,
    )
    label(
        fig,
        0.523,
        0.413,
        "D    Can we replace the history contribution?",
        "Recovery of the head’s effect on the joint forecast at +2 µs",
    )
    byname = {
        r["candidate"]: 100 * float(r["joint"])
        for r in rows("substitutions")
        if r["signal"] == "change"
    }
    names = [
        ("raw", "Native fields"),
        ("raw_grad", "+ gradients and proxies"),
        ("all", "+ E×B advection"),
        ("rank1", "1 learned direction"),
        ("rank4", "4 learned directions"),
        ("rank8", "8 learned directions"),
        ("rank16", "16 learned directions"),
    ]
    bars(
        axis(fig, [0.70, 0.105, 0.271, 0.225]),
        [name for _, name in names],
        [byname[k] for k, _ in names],
        [GRAY] * 3 + [PURPLE] * 4,
        25,
    )
    save(
        fig,
        "values",
        "B measures readability; C intervenes in FAFT and uses unequal input perturbations; D compares with retrieving only the newest value. These percentages answer different questions.",
    )


def spatial():
    fig = plt.figure(figsize=(14, 8.5))
    title(
        fig,
        "Where is the history signal built?",
        "E10-C8-V   /   A separate 64 validation histories   /   Only the history contribution reaching B2.H11 is edited",
    )
    data = rows("paths")
    names = {
        "input": "Encoder + static",
        "B1_time": "1 · Time",
        "B1_mlp": "1 · MLP",
        "scale": "Norm scale",
    }
    for block in (1, 2):
        for branch in ("shortcut", "radial", "binormal", "parallel"):
            names[f"B{block}_{branch}"] = f"{block} · {branch.title()}"
    signed = np.array([100 * float(r["signed"]) for r in data])
    impact = {
        r["candidate"]: 100 * float(r["joint_mse"])
        for r in rows("substitutions")
        if r["signal"] == "spatial"
    }
    values = np.array([impact["remove_" + r["path"]] for r in data])
    label(
        fig,
        0.028,
        0.813,
        "A    Contribution along the history signal",
        "Signed projection onto the final message · positive reinforces it",
    )
    label(
        fig,
        0.53,
        0.813,
        "B    Forecast error after removing that contribution",
        "Change in nine-field MSE against the solver · lower is better",
    )
    colors = [PURPLE if "B2_" in r["path"] else TEAL if "B1_" in r["path"] else GRAY for r in data]
    for left, a in [(0.15, signed), (0.655, values)]:
        ax = axis(fig, [left, 0.319, 0.308, 0.408])
        y = np.arange(len(a))
        ax.barh(y, a, color=colors, height=0.59)
        ax.set_yticks(y, [names[r["path"]] for r in data])
        ax.set_ylim(len(y) - 0.45, -0.55)
        ax.set_xlim(min(0, min(a)) * 1.1, max(a) * 1.29)
        ax.grid(axis="x", color=LINE)
        ax.axvline(0, color=GRAY, lw=1)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        for i, x in enumerate(a):
            ax.text(max(0, x) + max(a) * 0.024, i, f"{x:+.2f}%", va="center", size=9.2, color=INK)
    label(
        fig,
        0.028,
        0.207,
        "C    Binormal modes in the history signal",
        "Share of squared projected message on the 12-patch periodic grid · median per band",
    )
    for i, (r, text) in enumerate(
        zip(rows("bands"), ["Mean", "Mode 1", "Mode 2", "Modes 3–6"], strict=True)
    ):
        x = 0.028 + 0.245 * i
        fig.text(x, 0.086, f"{100 * float(r['power']):.1f}%", size=18, weight="bold", color=INK)
        fig.text(x, 0.05, text, color=GRAY, fontsize=10)
    save(fig, "paths", "")


def spectral():
    fig = plt.figure(figsize=(14, 9.3))
    title(
        fig,
        "The leading two directions are nearly a quarter-cycle apart",
        "E10-C8-V   /   Binormal Fourier analysis of the first two principal directions   /   64 additional histories from 16 validation simulations",
    )
    label(
        fig,
        0.028,
        0.82,
        "A    Spatial phase separation",
        "Magnitude of the angle of mean complex coherence · 90° is quadrature",
    )
    label(
        fig,
        0.526,
        0.82,
        "B    How consistent is that relationship?",
        "Median coherence magnitude · bars span the 16 run estimates",
    )
    phase = rows("phase")
    a = axis(fig, [0.078, 0.53, 0.369, 0.202])
    b = axis(fig, [0.579, 0.53, 0.37, 0.202])
    for ax in (a, b):
        ax.grid(axis="y", color=LINE)
        ax.set_xticks(range(1, 6))
        ax.set_xlim(0.7, 5.3)
        ax.set_xlabel("Binormal mode on the 12-patch grid", color=GRAY)
    a.set_ylim(59, 103)
    a.set_yticks([60, 70, 80, 90, 100], ["60°", "70°", "80°", "90°", "100°"])
    a.axhline(90, color=GRAY, ls="--", lw=1)
    b.set_ylim(0.2, 1.02)
    for j, (key, name, col) in enumerate(
        [("fluctuation", "V fluctuation", TEAL), ("change", "2 µs change", PURPLE)]
    ):
        group = [r for r in phase if r["signal"] == key and int(r["mode"]) < 6]
        x = np.arange(1, 6)
        angle = np.abs([float(r["mean_phase_deg"]) for r in group])
        a.plot(x, angle, marker="o", label=name, color=col, lw=2, ms=6)
        y = np.array([float(r["coherence"]) for r in group])
        low = np.array([float(r["coherence_lo"]) for r in group])
        high = np.array([float(r["coherence_hi"]) for r in group])
        b.errorbar(
            x + (j - 0.5) * 0.16, y, yerr=[y - low, high - y], fmt="o", capsize=4, lw=2, color=col
        )
    a.legend(loc="lower right", frameon=False, ncols=2, fontsize=9.6)
    label(
        fig,
        0.028,
        0.396,
        "C    Can physical fields reconstruct the 32 values?",
        "Median power explained in V fluctuations · same physical inputs, one local patch versus a circular filter along the entire y ring",
    )
    m = {r["candidate"]: r for r in rows("ring")}
    ax = axis(fig, [0.202, 0.108, 0.70, 0.211])
    ax.set_yticks(
        range(5),
        [
            "Density",
            "Potential",
            "Density + potential",
            "Nine native fields",
            "Fields + physics proxies",
        ],
    )
    ax.set_ylim(4.5, -0.5)
    ax.set_xlim(0, 89)
    ax.grid(axis="x", color=LINE)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    for j, k in enumerate(["density", "potential", "pair", "raw", "all"]):
        lo, hi = [100 * float(m[t + "_" + k]["fluctuation"]) for t in ("local", "ring")]
        ax.plot([lo, hi], [j, j], lw=3, color=LINE, zorder=1)
        for val, c, dx, ha in [(lo, GRAY, -1.3, "right"), (hi, TEAL, 1.3, "left")]:
            ax.plot(val, j, "o", color=c, ms=8)
            ax.text(val + dx, j, f"{val:.1f}%", ha=ha, va="center", color=c, fontsize=10)
    fig.text(0.028, 0.057, "Gray: local patch     Green: entire ring", color=GRAY, fontsize=10)
    save(
        fig,
        "spectral",
        "The two bases were fit separately. Phase signs depend on axis orientation. Mode 6 is real. Spatial phase alone does not measure propagation in time.",
    )


if __name__ == "__main__":
    values()
    spatial()
    spectral()
