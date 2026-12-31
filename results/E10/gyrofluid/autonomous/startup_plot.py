"""Native cold controls. Use only aggregate results, not raw fields or nominal frame clocks."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ARMS = {
    "base": ("Original", "#172e44", "o"),
    "seam": ("Centred seam", "#007b74", "D"),
    "wall": ("Inner boundary: ∂φ/∂x = 0", "#bb4b14", "s"),
    "y48": ("48 binormal cells", "#8951a4", "^"),
}
SHAPES = {
    "00194": "Negative triangularity  ·  δ = −0.60",
    "00222": "Positive triangularity  ·  δ = +0.60",
}


def draw(root, dest):
    def records(key):
        with (root / (key + ".csv")).open() as f:
            return list(csv.DictReader(f))

    o = records("onset")
    onset = {(r["run"], r["arm"]): r for r in o}
    if set(onset) != {(s, a) for s in SHAPES for a in ARMS} or len(o) != 8:
        raise ValueError("Missing or repeated arm")
    trace = records("trace")
    bins = records("spectrum")
    screen = records("validity")
    bad = {(r["run"], r["arm"], r["tag"]): int(r["bad_cells"]) for r in screen}
    keys = [(r["run"], r["arm"], r["tag"]) for r in trace if r["field"] == "ne"]
    if len(screen) != len(bad) or len(keys) != len(bad) or set(keys) != set(bad):
        raise ValueError("Missing or repeated validity check")
    joint = {int(r["joint_gate"]) for r in o}
    if len(joint) != 1:
        raise ValueError("Contradictory joint gate")
    passed = bool(joint.pop())
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.8), gridspec_kw={"height_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.086, right=0.974, bottom=0.139, top=0.81, hspace=0.47, wspace=0.19)
    fig.text(
        0.035,
        0.943,
        "Gkeyll cold starts: how quickly do density fluctuations grow?",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.036,
        0.902,
        "Whole-domain electron density after removing each binormal mean.  κ = 1.7   /   1 MW target per species   /   no imposed seed",
        fontsize=10,
        color="#475965",
    )
    legend = [
        Line2D([], [], label=label, color=c, marker=m, lw=1.5, ms=5) for label, c, m in ARMS.values()
    ]
    fig.legend(
        handles=legend,
        loc="center",
        bbox_to_anchor=(0.5, 0.861),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    positiv = [
        float(r["rms"])
        for r in trace
        if r["field"] == "ne" and 1 <= int(r["tag"]) <= 8 and float(r["rms"]) > 0
    ]
    ymin = 10.0 ** np.floor(np.log10(min([1e-6] + positiv)))
    ymax = 10.0 ** np.ceil(np.log10(max([0.05] + positiv)))
    for i, (sid, title) in enumerate(SHAPES.items()):
        top, bot = axes[:, i]
        top.set_title(title, fontsize=11, weight="bold", loc="left", pad=8)
        top.set(
            xlim=(1.5, 16.5),
            xticks=range(2, 17, 2),
            xlabel="Native time (µs)",
            yscale="log",
            ylim=(ymin, ymax),
        )
        for t in (1e-4, 0.01):
            top.axhline(t, color="#667890", lw=1, ls=(0, (4, 3)), zorder=1)
        if not i:
            top.set_ylabel("Fluctuation RMS / n₀")
            bot.set_ylabel("Fluctuation power (%)")
        bot.set(
            xlim=(0.5, 24.5),
            xticks=[1, 4, 7, 11, 14, 18, 22, 24],
            xlabel="Binormal mode k",
            ylim=(-2, 102),
            yticks=[0, 25, 50, 75, 100],
        )
        bot.set_title("First native RMS > 10⁻⁴  ·  complete runs only", fontsize=10, loc="left", pad=9)
        notes = []
        for arm, (label, c, m) in ARMS.items():
            r = onset[sid, arm]
            rows = [
                p
                for p in trace
                if (p["run"], p["arm"], p["field"]) == (sid, arm, "ne") and 1 <= int(p["tag"]) <= 8
            ]
            if any(float(t["rms"]) <= 0 for t in rows):
                raise ValueError("Cannot show zero on log scale")
            if rows:
                top.plot(
                    [float(t["us"]) for t in rows],
                    [float(t["rms"]) for t in rows],
                    marker=m,
                    color=c,
                    ms=5.5,
                    lw=1.6,
                    markerfacecolor="white" if arm in ("base", "wall") else c,
                    ls="-" if int(r["complete"]) else ":",
                )
                invalid = [t for t in rows if bad[sid, arm, t["tag"]]]
                if invalid:
                    top.scatter(
                        [float(t["us"]) for t in invalid],
                        [float(t["rms"]) for t in invalid],
                        marker="x",
                        s=75,
                        linewidths=1.8,
                        color="#b11339",
                        zorder=5,
                    )
            if not int(r["complete"]) or not r["tag"]:
                notes.append(label + (": incomplete" if not int(r["complete"]) else ": no crossing"))
                continue
            data = [
                p
                for p in bins
                if (p["run"], p["arm"], p["field"], p["tag"]) == (sid, arm, "ne", r["tag"])
            ]
            k = np.array([int(p["k"]) for p in data])
            power = np.array([float(p["power"]) for p in data])
            np.testing.assert_array_equal(k, np.arange(1, int(r["ny"]) // 2 + 1))
            share = 100 * power / power.sum()
            if abs(share.max() - 100 * float(r["mode_share"])) > 1e-9:
                raise ValueError("Peak mismatch")
            bot.plot(
                k,
                share,
                marker=m,
                color=c,
                ms=4.5,
                lw=1.45,
                markerfacecolor="white" if arm in ("base", "wall") else c,
            )
        if notes:
            bot.text(
                0.985,
                0.965,
                "\n".join(notes),
                ha="right",
                va="top",
                transform=bot.transAxes,
                fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            )
        for ax in (top, bot):
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=9)
            ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.035,
        0.067,
        "Dashed: 10⁻⁴ and 1% of reference density. Dotted: aborted runs. Red ×: nonpositive density or temperature in at least one cell.",
        fontsize=9,
        color="#485968",
    )
    fig.text(
        0.035,
        0.034,
        "Both originals passed the archived onset check. Spectra use each run’s first crossing, not one common time."
        if passed
        else "Archived onset check failed or incomplete: descriptive comparison only.",
        fontsize=9,
        weight="bold",
    )
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(__file__).parent
    draw(folder / "startup", folder / "startup.png")
