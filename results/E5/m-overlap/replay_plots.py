"""Plot the aggregate CSVs from replays.py. Never fill gaps in physical measurements."""

import argparse
import csv
from importlib import import_module
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

compare = import_module("results.E5.m-overlap.compare")
INK, GRID = compare.INK, compare.GRID


def read(root, name):
    with (root / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def axis(ax, title, unit):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK, labelsize=9, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title(title, family="serif", loc="left", color=INK, fontsize=14, pad=12)
    ax.set_ylabel(unit, color=INK)


def overview(root, *, labels=compare.LABELS, title_prefix="M overlap", penalty="R"):
    rows = read(root, "rollouts")
    warm = read(root, "amplitude")
    validity = read(root, "validity")
    names = [r["model"] for r in read(root, "screens")]
    ids = list(dict.fromkeys(r["run"] for r in rows))
    if len(ids) != 16 or len(names) != len(set(names)):
        raise ValueError("Wrong panel")

    def series(data, model, key, value, metric):
        part = [r for r in data if r["model"] == model and r[key] == str(value)]
        if [r["run"] for r in part] != ids:
            raise ValueError("Missing or misordered case")
        return np.array([float(r[metric]) if r[metric] else np.nan for r in part])

    fig, grid = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.80, bottom=0.18, hspace=0.55, wspace=0.33)
    fig.text(
        0.046,
        0.939,
        f"{title_prefix}   /   Terminal autonomous forecasts",
        family="serif",
        color=INK,
        fontsize=20,
    )
    handles = []
    for i, model in enumerate(names):
        label, color = labels[model]
        handles.append(Line2D([], [], lw=2, marker="o", ms=5, label=label, color=color))
        offset = (i - (len(names) - 1) / 2) * 0.8 / len(names)
        rates = [
            series(validity, model, "first_step", step, "Tpar_e_bad_per_frame").mean()
            for step in (1, 51)
        ]
        grid[0, 0].bar(np.arange(2) + offset, rates, width=0.72 / len(names), color=color)
        leads = [2, 8, 64, 100, 200]
        for j, field in enumerate(("phi", "ne"), 1):
            v = [np.median(series(warm, model, "lead_us", t, field + "_retained_rms")) for t in leads]
            grid[0, j].plot(leads, v, color=color, marker="o", markersize=4, lw=1.6)
        support = []
        for j, window in enumerate(("tail", "warm"), 1):
            blocked = series(rows, model, "window", window, "blocked")
            support.append(float(np.nansum(34 - blocked)))
            ratios = series(rows, model, "window", window, "flux_ratio")
            x = np.arange(16) + offset
            ax = grid[1, j]
            ax.scatter(x, ratios, color=color, edgecolor="white", lw=0.3, s=22, zorder=3)
            gaps = ~np.isfinite(ratios)
            ax.scatter(
                x[gaps],
                np.full(gaps.sum(), -0.035),
                transform=ax.get_xaxis_transform(),
                marker="x",
                color=color,
                s=18,
                lw=1.2,
                clip_on=False,
            )
        grid[1, 0].bar(np.arange(2) + offset, support, width=0.72 / len(names), color=color)
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.039, 0.91),
        ncol=len(names),
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    axis(grid[0, 0], "a    Warm · nonpositive T∥e", "Mean cells per frame")
    grid[0, 0].set_xticks([0, 1], ["First prediction", "Steps 51–100"])
    axis(grid[1, 0], "d    Profile coverage", "Supported radius-windows")
    grid[1, 0].set_xticks([0, 1], ["Cold final 100", "Warm final 100"])
    grid[1, 0].set_ylim(0, 555)
    grid[1, 0].set_yticks([0, 100, 200, 300, 400, 500, 544])
    for j, title in enumerate(("b    Warm · potential", "c    Warm · electron density"), 1):
        ax = grid[0, j]
        axis(ax, title, "Median fluctuation RMS / Gkeyll")
        ax.axhline(1, color=INK, lw=0.9, ls="--", zorder=0)
        ax.set_xticks([0, 50, 100, 150, 200])
        ax.set_xlabel("Forecast lead (µs)", color=INK)
    for j, title in enumerate(("e    Cold · final 100", "f    Warm · final 100"), 1):
        ax = grid[1, j]
        axis(ax, title, "Separatrix Γ / Gkeyll")
        ax.axhspan(0.8, 1.2, color="#e4f2ec", zorder=0)
        ax.axhline(1, color=INK, lw=0.9, ls="--", zorder=1)
        ax.axhline(0, color=INK, lw=0.7)
        for x in (3.5, 7.5, 11.5):
            ax.axvline(x, color=GRID, lw=0.8)
        ax.set_xticks(range(len(ids)), [str(int(sid)) for sid in ids], rotation=60, family="monospace")
        ax.tick_params(axis="x", pad=10, labelsize=8)
        ax.set_xlim(-0.65, 15.65)
    limits = np.array([ax.get_ylim() for ax in grid[1, 1:]])
    for ax in grid[1, 1:]:
        ax.set_ylim(limits[:, 0].min(), limits[:, 1].max())
    fig.text(
        0.046,
        0.065,
        "a–c   All 16 runs required.   d   34 interior radii × 16 runs; stopped windows unsupported.   e–f   Validation run ID; green = within 20%, × below axis = missing.",
        fontsize=10,
        color=INK,
    )
    detail = f"{penalty} denotes the training penalty.   " if penalty else ""
    fig.text(
        0.046,
        0.031,
        f"Γ is signed turbulent particle flux at the first open cell.   {detail}Warm starts use four observed frames, then 100 predictions without reset.",
        fontsize=10,
        color=INK,
    )
    fig.savefig(root / "physics.png", dpi=160)
    plt.close(fig)


def overlap(root):
    rows = read(root, "overlap")
    fields = list(dict.fromkeys(r["field"] for r in rows))
    if len(fields) != 9:
        raise ValueError("Wrong field count")
    cells = [*range(1, 11), *range(13, 35)]
    windows = [("cold", "first"), ("cold", "tail"), ("warm", "warm")]
    arrays = []
    for name in (compare.C, compare.E):
        for mode, window in windows:
            image = np.full((len(fields), 36), np.nan)
            for i, field in enumerate(fields):
                group = [
                    r
                    for r in rows
                    if (r["model"], r["start"], r["window"], r["field"]) == (name, mode, window, field)
                ]
                if len(group) != 16 or len({r["run"] for r in group}) != 16:
                    raise ValueError("Incomplete disagreement panel")
                if all(r["complete"] == "1" for r in group):
                    values = np.array([[float(r[f"x{x}"]) for x in cells] for r in group])
                    image[i, cells] = np.sqrt(np.mean(values**2, axis=0))
            arrays.append(image)
    stack = np.stack(arrays)
    if not np.any(np.isfinite(stack)) or np.nanmin(stack) <= 0:
        raise ValueError("Log scale cannot display measured zeros or absent data")
    norm = LogNorm(vmin=np.nanmin(stack), vmax=np.nanmax(stack))
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.4))
    fig.subplots_adjust(left=0.091, right=0.891, top=0.79, bottom=0.17, hspace=0.38, wspace=0.10)
    fig.text(
        0.045,
        0.92,
        "O222   /   Disagreement before the two predictions are averaged",
        family="serif",
        fontsize=20,
        color=INK,
    )
    fig.text(
        0.045,
        0.866,
        "RMS difference in standardized units, by field and native radial cell. Shared logarithmic scale. A difference is not an error against Gkeyll.",
        color=INK,
        fontsize=11,
    )
    titles = ("Cold · first step", "Cold · final 100", "Warm · final 100")
    palette = plt.get_cmap("magma").with_extremes(bad="#e4eaee")
    for idx, (ax, array) in enumerate(zip(axes.flat, arrays, strict=True)):
        i, j = divmod(idx, 3)
        m = ax.imshow(array, cmap=palette, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_title(
            f"{chr(97 + idx)}   {('C', 'E + R')[i]}   /   {titles[j]}",
            loc="left",
            family="serif",
            fontsize=14,
            color=INK,
            pad=10,
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=INK, pad=5, labelsize=9)
        ax.set_xticks([0, 5, 10, 12, 16, 20, 24, 28, 32, 35])
        ax.set_yticks(range(9), fields if not j else [], family="monospace")
        ax.axvline(11.5, color=INK, lw=0.8, ls="--")
    cb = fig.colorbar(m, cax=fig.add_axes((0.916, 0.17, 0.012, 0.62)))
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK, length=0, labelsize=9)
    fig.text(
        0.045,
        0.078,
        "Radial cell  ·  dashed line: separatrix. Gray cells 0, 11, 12 and 35 have only one estimate. A missing window leaves the panel gray.",
        fontsize=10,
        color=INK,
    )
    fig.text(
        0.045,
        0.039,
        "Equal weighting over 16 simulations, frames and all binormal and parallel cells. R denotes the realizability penalty during training.",
        fontsize=10,
        color=INK,
    )
    fig.savefig(root / "disagreement.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    overview(args.root)
    overlap(args.root)
