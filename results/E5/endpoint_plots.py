"""Three-model physics figures. Input: public E5 diagnostic tables only."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.ticker import PercentFormatter

from results.E5 import physics_plots as plots
from results.E5.endpoints import DEST, MODELS, WINDOWS, joined, load


def alignment(root):
    """Show every long-XL case, not just its reversals."""
    rows = load(root, "separatrix")
    data = {(r["window"], r["run"]): r for r in rows if r["model"] == MODELS["long"]}
    ids = sorted(sid for w, sid in data if w == "tail")
    if len(ids) != 16 or len(data) != 48:
        raise ValueError("Incomplete XL 3.2M panel")
    fig, grid = plots.canvas(
        "Why does XL 3.2M lose outward transport?",
        "Separatrix, final 200 µs. Each line connects the cold and warm starts for one archived simulation. Shading marks inward cold flux.",
        1,
        4,
        (14, 7.3),
        keys=(),
        sharey=True,
    )
    fig.subplots_adjust(left=0.085, right=0.97, wspace=0.20)
    colors = ("#c25112", "#1466a1")
    for x, color, label in zip(
        (0.025, 0.24),
        colors,
        ("●  Cold from frame zero", "●  Warm from four observed frames"),
        strict=True,
    ):
        fig.text(x, 0.858, label, size=11, weight="bold", color=color)
    for ax, (key, title) in zip(
        grid[0],
        (
            ("rms_ratio", "Density RMS / Gkeyll"),
            ("vr_ratio", "Velocity RMS / Gkeyll"),
            ("exb_corr", "Density–velocity correlation"),
            ("ratio", "Turbulent flux / Gkeyll"),
        ),
        strict=True,
    ):
        plots.label(ax, title)
        if key == "exb_corr":
            ax.set_xlim(-0.74, 0.65)
            ax.axvline(0, color=plots.INK, lw=1)
        else:
            ax.set_xlim(-0.12, 1.35)
            ax.axvline(1, color=plots.GRAY, lw=1, ls=":")
            ax.set_xticks(np.arange(0, 1.26, 0.25))
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            if key == "ratio":
                ax.axvline(0, color=plots.INK, lw=1)
        for i, sid in enumerate(ids):
            if float(data["tail", sid]["ratio"]) < 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#fff0e6", zorder=-1)
            pair = [float(data[w, sid][key]) for w in ("tail", "warm")]
            ax.plot(pair, [i, i], color="#9faebd", lw=1.5)
            ax.scatter(pair, [i, i], s=42, color=colors, edgecolor="white", lw=0.6, zorder=3)
        ax.set_yticks(range(16), ids, fontfamily="monospace")
        ax.set_ylim(15.6, -0.6)
    plots.save(
        fig,
        root / "alignment.png",
        "Flux = density RMS × radial velocity RMS × correlation. RMS refers to fluctuations about the joint time–binormal mean. This decomposition is not causal.",
    )


def plot(root):
    profiles = joined(root, "profiles")
    contrasts = joined(root, "contrasts")
    keys = tuple(MODELS)
    with_truth = ("B", *keys)
    plots.cases(root, profiles, keys)
    plots.ion(root, profiles, with_truth)
    plots.startup(root, profiles, keys, joined(root, "traces"))
    for w in WINDOWS:
        plots.profiles(root, profiles, w, keys=with_truth)
        plots.profiles(root, contrasts, w, contrast=True, keys=with_truth)
    alignment(root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=DEST)
    plot(cli.parse_args().root)
