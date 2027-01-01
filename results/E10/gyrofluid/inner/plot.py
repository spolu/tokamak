"""Timeline and unforced density growth, from the published summaries only."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

INK = "#132e35"
MUTED = "#465c62"
GREEN = "#006d62"
BLUE = "#405ab0"
GOLD = "#b04d08"
PALETTE = {("G", 1000): GOLD, ("V", 1000): GREEN, ("V", 2000): BLUE}
NAMES = ("G · nodes", "V · vertices", "V · half step")
STARTS = (
    ("00194", "cold", "NT cold"),
    ("00222", "cold", "PT cold"),
    ("00194", "radial", "NT perturbed"),
    ("00222", "radial", "PT perturbed"),
)


def load(folder, name):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def draw(folder, dest):
    runs = load(folder, "runs")
    spectrum = load(folder, "density")
    onset = load(folder, "onset")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
        }
    )
    fig = plt.figure(figsize=(11.4, 8.7))
    fig.text(
        0.055,
        0.939,
        "Can the boundary correction keep the growing wave?",
        fontsize=19,
        weight="bold",
    )
    completed = sum(v["status"] == "complete" for v in runs)
    fig.text(
        0.055,
        0.893,
        f"{completed} of 12 reached the 32 µs target. Dashes start at the first invalid trace; crosses mark refused updates.",
        fontsize=11,
    )
    ax = fig.add_axes((0.20, 0.558, 0.755, 0.255))
    handles = [
        Line2D([], [], color=color, lw=3, label=name)
        for name, color in zip(NAMES, PALETTE.values(), strict=True)
    ]
    handles.append(
        Line2D([], [], color=INK, marker="o", ms=6, mfc="white", ls="", label="First x0 correction")
    )
    ax.legend(
        handles=handles,
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.016),
        borderaxespad=0,
        frameon=False,
        columnspacing=1.6,
    )
    max_time = max(float(v["last_us"]) for v in runs)
    right = np.ceil(max_time / 2) * 2 + 1
    ax.set_xlim(-0.15, right)
    ax.set_xticks(np.arange(0, right, 2 if right < 25 else 4))
    ax.set_ylim(3.55, -0.55)
    ax.set_yticks(range(4), [label for _, _, label in STARTS])
    ax.tick_params(length=0, pad=9)
    ax.grid(axis="x", color="#dbe3e1")
    ax.set_axisbelow(True)
    ax.set_xlabel("Simulation time (µs)", labelpad=4)
    for r in runs:
        key = r["scheme"], int(r["sub"])
        c = PALETTE[key]
        i = [a[:2] for a in STARTS].index((r["run"], r["arm"]))
        y = i + (list(PALETTE).index(key) - 1) * 0.222
        a, b = float(r["start_us"]), float(r["last_us"])
        p = float(r["first_trace_us"] or b)
        ax.plot([a, p], [y, y], color=c, lw=2.8, solid_capstyle="butt")
        if p < b:
            ax.plot([p, b], [y, y], color=c, lw=2.1, ls="--")
        if r["first_inner_us"]:
            ax.plot(float(r["first_inner_us"]), y, "o", color=c, mew=1.3, ms=5.5, mfc="white")
        if r["status"] == "stopped":
            ax.plot(b, y, "x", ms=7, color=c, mew=1.9)
    fig.text(
        0.055, 0.433, "Cold starts · electron density fluctuation RMS / n₀", size=14, weight="bold"
    )
    fig.text(
        0.055,
        0.396,
        "Compare identical clocks, not the last available sample on each curve. Only saved frames are shown.",
        color=MUTED,
        size=10.4,
    )
    for i, (sid, _, label) in enumerate(STARTS[:2]):
        p = fig.add_axes((0.114 + i * 0.464, 0.124, 0.373, 0.199))
        p.set_title(label, loc="left", pad=9)
        data = [r for r in spectrum if r["run"] == sid and r["arm"] == "cold"]
        ref = {float(r["time_us"]): float(r["ref_rms"]) for r in data}
        p.plot(sorted(ref), [ref[t] for t in sorted(ref)], "o-", color=INK, ms=3.5, lw=1.7)
        for (scheme, sub), c in PALETTE.items():
            v = [r for r in data if r["scheme"] == scheme and int(r["sub"]) == sub]
            p.plot(
                [float(r["time_us"]) for r in v],
                [float(r["rms"]) for r in v],
                marker="o" if scheme == "G" else ("+" if sub == 1000 else "x"),
                ms=7 if scheme == "G" else 6.5,
                color=c,
                lw=1.4,
                mfc="none",
                mew=1.4,
                ls="--" if scheme == "G" else "-",
            )
        p.set_yscale("log")
        p.set_ylim(1e-16, 1.0)
        p.set_xlim(-0.3, right)
        p.set_xticks(np.arange(0, right, 4))
        p.set_xlabel("Time (µs)")
        p.yaxis.set_major_locator(FixedLocator([1e-15, 1e-11, 1e-7, 1e-4, 1e-2]))
        p.yaxis.set_major_formatter(
            FuncFormatter(
                lambda value, _: "1%" if value == 0.01 else f"$10^{{{round(np.log10(value))}}}$"
            )
        )
        p.tick_params(length=0, pad=6)
        p.set_axisbelow(True)
        p.grid(axis="y", color="#dbe3e1")
        p.axhline(0.01, color=INK, lw=0.7, ls=":")
        native = {q["ref_strong"] for q in onset if q["run"] == sid}
        assert len(native) == 1
        p.text(
            1,
            1.105,
            "Gkeyll >1%: frame " + next(iter(native)),
            ha="right",
            transform=p.transAxes,
            color=INK,
            size=9.6,
        )
    fig.text(
        0.055,
        0.031,
        "Dark circles: Gkeyll. Coloured curves: fluid model. Near-roundoff amplitudes are diagnostic, not measured seeds.",
        size=10,
        color=MUTED,
    )
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    draw(*map(Path, sys.argv[1:]))
