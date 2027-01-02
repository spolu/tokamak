"""Paired errors only. No raw fields or per-radius values in this plot."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
KEYS = ("ne", "Te", "Ti", "exb_turb", "Qe", "Qi")
LABELS = ["Density", "Electron T", "Ion T", "Particle flux", "Electron heat", "Ion heat"]


def results(sid):
    with (HERE / "pilots.csv").open() as f:
        keep = [
            r
            for r in csv.DictReader(f)
            if r["run"] == sid and r["mode"] == "node" and round(float(r["last_us"])) == 32
        ]
    (ref,) = [r for r in keep if r["model"] == "Initial Gkeyll profile"]
    values = [[float(ref[key]) for key in KEYS]]
    with (HERE.parent / "node/errors.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["arm"] == "cold" and r["scheme"] == "N" and r["frame"] == "16" and r["run"] == sid
        ]
    for sub in ("1000", "2000"):
        group = [
            r
            for r in rows
            if r["sub"] == sub
            and r["active"] == r["physical"] == "1"
            and r["support"] == "34"
            and r["time_us"] == ref["last_us"]
        ]
        if len(group) != 6 or tuple(r["metric"] for r in group) != KEYS:
            raise ValueError("incomplete clock")
        values.append([float(r["relative_l1"]) for r in group])
    return np.array(values) * 100


def plot(path):
    dark = "#1a3645"
    plt.rcParams.update(
        {
            "text.color": dark,
            "axes.labelcolor": dark,
            "xtick.color": "#3e5a69",
            "ytick.color": dark,
            "font.size": 11,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.965, top=0.72, bottom=0.22, wspace=0.12)
    fig.text(
        0.035, 0.905, "Only two of twelve profiles improve at both timesteps", weight="bold", size=19
    )
    fig.text(
        0.035,
        0.843,
        "Cold start at 32 µs   /   shared-node gyrofluid vs Gkeyll   /   lower error is better   /   log scale",
        size=12,
    )
    for ax, sid, title in zip(
        axes,
        ("00194", "00222"),
        ("Negative triangularity   ·   δ = −0.60", "Positive triangularity   ·   δ = +0.60"),
        strict=True,
    ):
        vals = results(sid)
        ax.set_title(title, loc="left", size=12, weight="bold", color=dark, pad=12)
        ax.set(xscale="log", xlim=(1.15, 500), ylim=(5.6, -0.6))
        ax.set_xticks([2, 5, 10, 20, 50, 100, 300], ["2%", "5%", "10%", "20%", "50%", "100%", "300%"])
        ax.set_yticks(range(6), LABELS)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#d9e3e7")
        ax.axhspan(2.5, 5.6, color="#eaf2f8", alpha=0.6, zorder=-2)
        ax.tick_params(which="both", length=0, pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for y in range(6):
            ax.plot([vals[:, y].min(), vals[:, y].max()], [y, y], color="#9aadb8", lw=1.5)
        for a, label, color, symbol, y in zip(
            vals,
            ["Hold initial profile", "1,000 steps / interval", "2,000 steps / interval"],
            ["#596775", "#ae5218", "#08638c"],
            ["|", "^", "o"],
            [0, -0.12, 0.12],
            strict=True,
        ):
            ax.plot(
                a,
                np.arange(6) + y,
                ls="",
                marker=symbol,
                markersize=13 if not y else 8,
                markeredgewidth=2.2 if not y else 0.6,
                markeredgecolor=color if not y else "white",
                color=color,
                label=label,
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.063),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.035,
        0.036,
        "Relative absolute error over 34 radii. Fluxes are instantaneous. Holding the quiet initial flux gives ≈100% error.",
        size=10,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    plot(Path(sys.argv[1]))
