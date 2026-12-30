"""Plot the paired one-step monitors from compare.py, separately from full scans."""

import argparse
import csv
from pathlib import Path

import numpy as np

LABELS = {
    "m222": "2×2×2   ·   Patched",
    "m122": "1×2×2   ·   Native x",
    "m112": "1×1×2   ·   Native x, y",
    "m111": "1×1×1   ·   Fully native",
}
INK, MUTED, GRID = "#172f46", "#496277", "#dce5eb"
TRAIN, VALID, GAP = "#235d91", "#c65314", "#00786e"


def series(rows):
    """Use only fixed-origin pairs for the gap, never a partial train vs full validation."""
    points = {}
    for r in rows:
        run, step, scope = r["run"], int(r["step"]), r["scope"]
        if run not in LABELS or scope not in ("full", "monitor"):
            raise ValueError("Unknown fit or score scope")
        period = 50_000 if scope == "full" else 10_000
        key = (step, scope)
        panel = points.setdefault(run, {})
        if (
            key in panel
            or step % period
            or not 0 <= step <= 400_000
            or int(r["targets"]) != step * 8
            or (not step and scope == "full")
            or (not r["train"] and scope == "monitor")
        ):
            raise ValueError("Invalid monitor or validation clock")
        v = float(r["reset"])
        t = float(r["train"]) if r["train"] else None
        if not np.isfinite(v) or v <= 0 or (t is not None and not (0 < t < np.inf)):
            raise ValueError("Invalid one-step score")
        panel[key] = (t, v)
    result = {}
    for run in LABELS:
        if run not in points:
            continue
        panel = points[run]
        steps = sorted(n for n, scope in panel if scope == "monitor")
        if not steps or steps != list(range(0, steps[-1] + 1, 10_000)):
            raise ValueError("Incomplete monitor series")
        full = sorted(n for n, scope in panel if scope == "full")
        if full not in (
            list(range(50_000, steps[-1], 50_000)),
            list(range(50_000, steps[-1] + 1, 50_000)),
        ):
            raise ValueError("Unmatched full scan")
        if steps[-1]:
            x = np.array(steps[1:]) * 8 / 1e6
            train, valid = np.array([panel[n, "monitor"] for n in steps[1:]]).T
            scans = [(n * 8 / 1e6, *panel[n, "full"]) for n in full]
            result[run] = x, train, valid, 100 * (valid / train - 1), scans
    if not result:
        raise ValueError("No trained monitors")
    return result


def plot(data, dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

    count = len(data)
    fig, grid = plt.subplots(
        2,
        count,
        figsize=(4.3 * count + 0.8, 6.55),
        squeeze=False,
        sharex=True,
        sharey="row",
        height_ratios=(1.68, 1),
    )
    fig.subplots_adjust(left=0.085, right=0.978, top=0.765, bottom=0.185, wspace=0.105, hspace=0.17)
    xmax = max(x[-1] for x, *_ in data.values())
    ticks = np.array([2, 2.5, 3, 4, 5, 6, 8, 10, 14, 20, 26, 35, 50]) * 0.001
    for col, (run, (x, train, valid, gap, scans)) in enumerate(data.items()):
        top, bottom = grid[:, col]
        top.set_title(
            f"{chr(97 + col)}    {LABELS[run]}",
            loc="left",
            color=INK,
            family="serif",
            fontsize=14,
            pad=10,
        )
        top.set_yscale("log")
        top.plot(x, valid, color=VALID, lw=2.1, marker="o", ms=3.1)
        top.plot(x, train, color=TRAIN, lw=1.8, ls=(0, (4, 2.2)))
        for at, t, v in scans:
            for y, color in [(t, TRAIN), (v, VALID)]:
                if y is not None:
                    top.scatter(at, y, marker="D", s=45, color=color, edgecolor="white", lw=1, zorder=5)
        bottom.axhline(0, color="#879aa9", lw=1.1)
        bottom.plot(x, gap, color=GAP, lw=1.7, marker="o", ms=4)
        bottom.fill_between(x, 0, gap, color=GAP, alpha=0.075)
        for ax in (top, bottom):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.tick_params(colors=MUTED, length=0, pad=6, labelsize=10)
            ax.spines[:].set_visible(False)
    a, b = grid[:, 0]
    a.set_xlim(0, xmax * 1.035)
    a.yaxis.set_major_locator(FixedLocator(ticks))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}"))
    a.yaxis.set_minor_locator(NullLocator())
    a.set_ylabel("Reset MSE  ·  log scale", color=INK, labelpad=9)
    b.set_ylabel("Validation gap", color=INK, labelpad=10)
    b.yaxis.set_major_locator(MaxNLocator(5))
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    b.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 4, 5, 10]))
    fig.text(
        0.046,
        0.932,
        "M patch ladder   /   Training and validation",
        family="serif",
        fontsize=21,
        color=INK,
    )
    fig.text(0.97, 0.935, "One-step forecast   ·   +2 µs", ha="right", color=MUTED, fontsize=12)
    handles = [
        Line2D([], [], color=TRAIN, ls="--", lw=2, label="Training monitor"),
        Line2D([], [], color=VALID, lw=2, label="Validation monitor"),
        Line2D([], [], color=VALID, ls="", marker="D", label="Full validation"),
        Line2D([], [], color=GAP, lw=2, label="Gap: 100 × (validation / training − 1)"),
    ]
    if any(t is not None for *_, scans in data.values() for _, t, _ in scans):
        handles.append(Line2D([], [], color=TRAIN, ls="", marker="D", label="Full training"))
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.87),
        ncol=len(handles),
        fontsize=10.5,
        labelcolor=INK,
        frameon=False,
        columnspacing=2,
    )
    fig.text(0.53, 0.087, "Training targets (millions)", color=INK, ha="center", fontsize=11)
    fig.text(
        0.046,
        0.025,
        "Fixed monitors: 16 origins per simulation, 220 train and 16 validation simulations.   Gap uses monitors only.   Initialization omitted.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory with progress.csv")
    args = parser.parse_args()
    with (args.folder / "progress.csv").open() as f:
        plot(series(csv.DictReader(f)), args.folder / "train-valid.png")
