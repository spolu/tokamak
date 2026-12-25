"""Render the loss diagnostics using only the two aggregate CSV tables."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

from results.E5 import endpoints
from results.E5.norms.diagnosis.analyze import OBJECTIVES

INK, GRAY = "#162e46", "#536b81"


def timing(dest):
    rows = [r for r in endpoints.load(dest, "windows") if r["model"] == "relative"]
    fields = [
        ("exb_turb", "Turbulent particle flux"),
        ("ne", "Mean electron density"),
        ("phi_rms", "Potential fluctuation RMS"),
        ("ne_rms", "Electron density fluctuation RMS"),
    ]
    fig, panels = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    fig.subplots_adjust(left=0.07, bottom=0.14, top=0.78, right=0.97, wspace=0.17, hspace=0.35)
    fig.text(
        0.035,
        0.94,
        "Relative L2 · Cold transport at the separatrix",
        fontsize=18,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.035,
        0.893,
        "Median model / Gkeyll ratio over trailing 200 µs. Shading starts where the shorter group loses full coverage.",
        color=GRAY,
        fontsize=11,
    )
    handles = []
    for kappa, shape, last, color in (
        ("1.2", "κ 1.2, |δ| 0.15", 972, "#7850ae"),
        ("1.8", "κ 1.8, |δ| 0.60", 558, "#008478"),
    ):
        ends = sorted({int(r["end"]) for r in rows if r["kappa"] == kappa and int(r["end"]) <= last})
        for high, label, style in ((False, "0.1–1 MW · n=6", "-"), (True, "5 MW · n=2", "--")):
            group = [r for r in rows if r["kappa"] == kappa and (float(r["power_MW"]) == 5) == high]
            data = []
            for t in ends:
                sample = [r for r in group if int(r["end"]) == t]
                if len({r["run"] for r in sample}) != len(sample) or len(sample) != (2 if high else 6):
                    raise ValueError("Missing or repeated point")
                data.append(np.median([[float(r[key]) for key, _ in fields] for r in sample], axis=0))
            handles.append(Line2D([], [], lw=2.5, color=color, ls=style, label=shape + " · " + label))
            for ax, values in zip(panels.flat, np.array(data).T, strict=True):
                ax.plot(
                    np.array(ends) * 0.002, values, color=color, ls=style, lw=2.4 if not high else 1.5
                )
                ax.scatter(last * 0.002, values[-1], color=color, s=22, zorder=5)
    for ax, (field, title) in zip(panels.flat, fields, strict=True):
        ax.axvspan(1.116, 1.98, color="#f4f2f9", zorder=-5)
        ax.axhline(1, ls=":", lw=1.5, color=INK)
        ax.set_title(title, fontsize=12, weight="bold", color=INK, loc="left")
        ax.set_xlim(0.19, 1.98)
        ax.set_ylim(bottom=-0.08 if field == "exb_turb" else 0)
        ax.set_xticks(np.arange(0.2, 2.0, 0.2))
        ax.tick_params(length=0, labelcolor=GRAY, pad=5, labelsize=10)
        ax.grid(axis="y", color="#deE5eb", lw=0.7)
        ax.spines[:].set_visible(False)
    fig.legend(
        handles=handles,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.88),
        frameon=False,
        labelcolor=INK,
        fontsize=10,
    )
    fig.text(0.5, 0.075, "Window end · simulation age (ms)", ha="center", color=INK, fontsize=11)
    fig.text(
        0.035,
        0.024,
        "Dotted: Gkeyll. Flux here averages instantaneous binormal covariance, not the official joint time–space covariance.",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(dest / "timing.png", dpi=165)
    plt.close(fig)


def weights(dest):
    rows = [r for r in endpoints.load(dest, "weights") if r["model"] == "xxl-1.6m"]
    labels = ["MSE", "A · RMSE", "B · MAE", "C · Relative L2", "D · Weighted"]
    keys = ["elc_M1", "ion_M1", "phi", "elc_M2par", "x30_35", "x35", "low_ne", "high_abs_dn"]
    titles = [
        "Electron M1",
        "Ion M1",
        "Potential",
        "Electron M2∥",
        "Outer six cells",
        "Outermost cell",
        "Lowest density decile",
        "Largest |δn| decile",
    ]
    matrix = []
    for name in OBJECTIVES:
        group = [r for r in rows if r["objective"] == name]
        if len(group) != 16 or len({r["run"] for r in group}) != 16:
            raise ValueError("Wrong gradient support")
        matrix.append(100 * np.mean([[float(r[k]) for k in keys] for r in group], axis=0))
    values = np.array(matrix).T
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    fig.subplots_adjust(left=0.213, right=0.97, top=0.75, bottom=0.13)
    fig.text(
        0.036,
        0.93,
        "How much does each loss weight the same errors?",
        weight="bold",
        color=INK,
        fontsize=18,
    )
    fig.text(
        0.036,
        0.86,
        "Share of squared output gradient · fixed MSE-model predictions at +2 µs · mean over 16 validation cases",
        fontsize=11,
        color=GRAY,
    )
    ax.imshow(
        values, norm=LogNorm(vmin=0.02, vmax=75), cmap="Blues", aspect="auto", interpolation="nearest"
    )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(titles)), titles)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8, colors=INK, labelsize=11)
    ax.set_frame_on(False)
    ax.axhline(3.5, color="white", lw=5)
    for (i, j), v in np.ndenumerate(values):
        ax.text(
            j, i, f"{v:.2f}%", ha="center", va="center", fontsize=11, color="white" if v > 3.5 else INK
        )
    fig.text(
        0.036,
        0.054,
        "Top: selected fields. Bottom: overlapping spatial subsets, across all fields. Log color scale. D is a formula, not a trained result.",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(dest / "weights.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", type=Path, default=Path(__file__).parent)
    args = cli.parse_args()
    timing(args.dest)
    weights(args.dest)
