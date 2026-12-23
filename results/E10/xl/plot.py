"""Regenerate the two XL figures from aggregate JSON only."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

HERE = Path(__file__).parent
INK, SOFT, TEAL, ORANGE, GRAY = "#162f46", "#52677a", "#007d7b", "#c05422", "#a4b7c5"


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def style(ax, grid="y"):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=10, colors=SOFT)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color="#dde6eb", linewidth=0.8)


def frame(title, subtitle):
    fig = plt.figure(figsize=(13.4, 8.3))
    fig.text(0.033, 0.946, title, size=20, color=INK, weight="bold")
    fig.text(0.033, 0.902, subtitle, size=11, color=SOFT)
    return fig


def panel(ax, title, note):
    ax.text(0, 1.17, title, size=13, color=INK, weight="bold", transform=ax.transAxes)
    ax.text(0, 1.065, note, size=10, color=SOFT, transform=ax.transAxes)


def save(fig, path, caption):
    fig.text(0.033, 0.029, caption, size=10, color=SOFT)
    fig.savefig(HERE / (path + ".png"), dpi=156, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def mechanism():
    a = load("atlas")
    r = a["validation"]
    edits = a["interventions"]["ablation"]
    fig = frame(
        "The largest weight changes are not the most influential",
        "FAFT zero-shift XL 400k   /   one-step response of opposing ion heat contributions P   /   16 validation simulations",
    )
    left, right = 0.071, 0.563
    axes = [fig.add_axes([x, 0.535, 0.39, 0.25]) for x in (left, right)]
    w = np.array(a["weights"]["relative"])
    d = np.array(r["spectral_rms"])[0] ** 2
    for ax, matrix, title, label in [
        (axes[0], w, "A    Learned change per Fourier map", "Weight change / initialization norm"),
        (
            axes[1],
            100 * d / d.sum(),
            "B    Share of squared P sensitivity",
            "Percent of 42 gate derivatives²   ·   log color scale",
        ),
    ]:
        style(ax, None)
        panel(ax, title, label)
        color = matrix is w
        norm = None if color else LogNorm(vmin=matrix.min(), vmax=matrix.max())
        im = ax.imshow(matrix, cmap="Blues" if color else "YlGnBu", aspect="auto", norm=norm)
        for (i, j), value in np.ndenumerate(matrix):
            shade = "white" if im.norm(value) > 0.61 else INK
            text = f"{value:.2f}" if color else f"{value:.2f}" if value < 1 else f"{value:.1f}"
            ax.text(j, i, text, fontsize=9, ha="center", va="center", color=shade)
        ax.set_xticks(range(7), ["DC", "1", "2", "3", "4", "5", "6"])
        ax.set_yticks(range(6), range(1, 7))
        ax.set_ylabel("Block", color=SOFT)
        ax.set_xlabel("Binormal Fourier bin on the patch grid", color=SOFT)
    ax = fig.add_axes([left, 0.14, 0.39, 0.225])
    style(ax, "x")
    panel(
        ax,
        "C    Do P and the particle-flux proxy move together?",
        "Nonzero bins   ·   median cosine of responses across runs",
    )
    for i, key in enumerate(["P", "fixed_v", "velocity_only"]):
        y = 2 - i
        controls = r["rotations"][key]["cosine"]
        ax.plot(controls, y + np.linspace(-0.15, 0.15, len(controls)), "o", ms=5, color=GRAY)
        x = r["wave"][key]["cosine"]
        ax.plot(x, y, "D", color=TEAL, ms=7)
        ax.text(x + 0.017, y, f"{x:.2f}", va="center", fontsize=10, color=TEAL, weight="bold")
    ax.set_yticks([0, 1, 2], ["Drift only", "Fixed drift", "Full"])
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set(xlim=(0.31, 1.09), ylim=(-0.5, 2.5))
    ax.set_xlabel("Gray: 16 matched rotations     ◆  Learned direction", color=SOFT, fontsize=10)
    ax = fig.add_axes([right, 0.14, 0.39, 0.225])
    style(ax)
    panel(
        ax,
        "D    Remove access to older values in one head",
        "RMS change in P (kW/m²)   ·   block 2, one history per run",
    )
    shift = [v["rms"][0] for v in edits["changes"]]
    ax.bar(np.arange(1, 18), shift, color=[ORANGE if i == 9 else GRAY for i in range(1, 18)])
    ax.set_xticks(range(1, 18))
    ax.set_xlabel("Temporal head", color=SOFT)
    ax.text(10, shift[8] * 0.92, f"Head 9: {shift[8]:.3f}", color=ORANGE, weight="bold")
    save(
        fig,
        "mechanism",
        "A gate scales the learned change from initialization. Sensitivity is local to the network, not the share of physical heat carried by a plasma wave.",
    )


def law():
    r = load("law")["validation"]["sites"]["12"]
    b = r["calibration"]
    d = load("diagnosis")["validation_B"]
    fig = frame(
        "Ion heat: a local relation for the opposing contributions",
        "Separatrix   /   archived Gkeyll data   /   16 validation runs × 20 non-overlapping 20 µs blocks   /   no refit",
    )
    ax = fig.add_axes([0.068, 0.431, 0.37, 0.36])
    style(ax, "both")
    ax.text(
        0,
        1.12,
        "A    From weight derivatives to Gkeyll",
        transform=ax.transAxes,
        fontsize=13,
        color=INK,
        weight="bold",
    )
    ax.text(
        0,
        1.044,
        "32 blocks per point   ·   whiskers: 10th to 90th percentiles",
        transform=ax.transAxes,
        fontsize=10,
        color=SOFT,
    )
    x, y = map(np.array, (b["prediction"], b["target"]))
    ax.plot([0, 10.5], [0, 10.5], "--", color=GRAY, lw=1.5)
    ax.errorbar(
        x, y, yerr=abs(np.array(b["target_p10_p90"]) - y), fmt="o", color=TEAL, capsize=3, ms=6
    )
    ax.set(xlim=(0, 10.5), ylim=(0, 10.5))
    ax.set_ylabel("Measured P (kW/m²)", color=SOFT)
    ax.set_xlabel(
        "0.5691 × e × temperature gap × turbulent particle flux (kW/m²)", color=SOFT, fontsize=9.5
    )
    ax = fig.add_axes([0.581, 0.431, 0.372, 0.36])
    style(ax, "x")
    ax.text(
        0,
        1.12,
        "B    Describing now vs forecasting ahead",
        transform=ax.transAxes,
        fontsize=13,
        color=INK,
        weight="bold",
    )
    ax.text(
        0,
        1.044,
        "Normalized absolute error (%)   ·   lower is better",
        transform=ax.transAxes,
        fontsize=10,
        color=SOFT,
    )
    keys = ["wave", "gradient", "scalar", "signed", "persistence"]
    for dt, offset, color in [("now", 0.18, TEAL), ("ahead", -0.18, ORANGE)]:
        for i, k in enumerate(keys):
            if k not in r[dt]["P"]:
                continue
            val = 100 * r[dt]["P"][k]["normalized_mae"]
            ax.barh(4 - i + offset, val, height=0.3, color=color)
            ax.text(val + 0.65, 4 - i + offset, f"{val:.1f}", va="center", fontsize=9, color=color)
    ax.set_yticks(
        range(4, -1, -1),
        ["XL rule", "Local gradients", "Scalar Tᵢ", "Full signed Γᵢ", "Persistence"],
    )
    ax.set_xlim(0, 59)
    ax.text(0.04, -0.152, "Same block", color=TEAL, weight="bold", transform=ax.transAxes)
    ax.text(0.48, -0.152, "Next 20 µs block", color=ORANGE, weight="bold", transform=ax.transAxes)
    ax = fig.add_axes([0.14, 0.103, 0.792, 0.138])
    style(ax, "x")
    ax.text(
        -0.09,
        1.38,
        "C    Which quantity goes stale?",
        transform=ax.transAxes,
        color=INK,
        weight="bold",
        fontsize=13,
    )
    ax.text(
        0.29,
        1.38,
        "Local-gradient estimate   /   final 10 blocks per run   /   error (%)",
        color=SOFT,
        transform=ax.transAxes,
    )
    labels = ["Both current", "Old gradients", "Old flux", "Both old"]
    for i, k in enumerate(["current", "old_profile", "old_flux", "both_old"]):
        val = 100 * d["gradient_" + k]["normalized_mae"]
        color = TEAL if i < 2 else ORANGE
        ax.barh(3 - i, val, height=0.55, color=color)
        ax.text(val + 0.3, 3 - i, f"{val:.1f}", va="center", color=color, size=10)
    ax.set_yticks([3, 2, 1, 0], labels)
    ax.set_xlim(0, 33)
    save(
        fig,
        "law",
        "Old = preceding 200 µs window. Current flux uses Gkeyll in the target block, not a forecast. P measures opposition, not net conductive heat.",
    )


if __name__ == "__main__":
    mechanism()
    law()
