"""Plot scan observations by H100 minutes, estimated matmul FLOPs, examples and input uses.

uv run --no-project --with matplotlib==3.11.2 results/E1/scans_partial.py
"""

import csv
import itertools
import math
from pathlib import Path

from scan_loss import COLORS, INK, METRICS, MUTED, Line2D, plt, style

HERE = Path(__file__).resolve().parent
# The dotted line and numeric readout compare the last recorded point at or below
# a common budget. The two data budgets fall exactly on measured checkpoints.
VIEWS = {
    "minutes": (
        "Training compute",
        "H100 training minutes",
        30,
        "30 GPU-min",
        [1, 2, 4, 8, 15, 30, 60, 120, 240],
        "scans-compute.png",
    ),
    "pflop": (
        "Estimated training work",
        "Model matrix multiplies (PFLOP)",
        30,
        "30 PFLOP",
        [1, 2, 4, 8, 15, 30, 60, 120, 240, 360],
        "scans-flops.png",
    ),
    "examples": (
        "Data consumed",
        "Training examples",
        100,
        "100k examples",
        [4, 8, 16, 32, 60, 100, 200],
        "scans-partial.png",
    ),
    "inputs": (
        "Input data processed",
        "Input frame uses",
        640,
        "640k input frames",
        [16, 32, 64, 128, 256, 640, 1600, 3200, 6400],
        "scans-input.png",
    ),
}


def matmul_flops(history):
    """Useful Axial-T forward/backward matrix FLOPs per H=1 example, not device counters."""
    patches, width, depth = 18 * 12 * 8, 192, 6
    # 2 FLOPs per MAC. Raw inputs have no gradient: only forward and weight gradient.
    inputs = 4 * width * (history * 72 + 91)
    # Four attention projections (QKV + output per axis) and a 4x MLP per block.
    dense = 24 * width**2
    # QK and AV: three spatial axes, plus causal temporal attention.
    attention = 2 * width * (18 + 12 + 8 + (history + 1) / 2)
    blocks = 6 * depth * history * (dense + attention)
    decoder = 6 * width * 72  # Only the newest frame is decoded.
    return patches * (inputs + blocks + decoder)


def load(path):
    with path.open() as f:
        data = list(csv.DictReader(f))
    (stamp,) = {r["as_of"] for r in data}
    groups = {
        axis: {v: {"monitor": {}, "full": {}} for v in COLORS} for axis in ("context", "batch")
    }
    for r in data:
        axis = r["axis"]
        v = int(r["value"])
        x = int(r["frames"])
        scope = r["scope"]
        expected = (v, 4, 32) if axis == "context" else (8, v, 8)
        if (
            tuple(int(r[q]) for q in ("history", "batch", "support_history")) != expected
            or x != int(r["step"]) * expected[1]
        ):
            raise ValueError("Mismatched setting")
        bucket = groups[axis][v][scope]
        if not 0 < x <= 200000 or x % 4000 or x // 1000 in bucket:
            raise ValueError("Unexpected compute or duplicate measurement")
        # H=1: one sampled origin predicts one target, even with a longer context.
        values = {
            "minutes": float(r["training_s"]) / 60,
            "pflop": x * matmul_flops(expected[0]) / 1e15,
            "examples": x / 1000,
            "inputs": x * expected[0] / 1000,
        }
        for split in ("valid", "train"):
            values[split + "_loss"] = float(r[split + "_loss"])
            if split == "train" and scope == "full":
                continue
            leads = [float(r[f"{split}_lead_{i}"]) for i in range(1, 5)]
            values[split + "_h4_loss"] = float(r[split + "_h4_loss"])
            values[split + "_lead_4"] = leads[3]
            if not math.isclose(sum(leads) / 4, values[split + "_h4_loss"], rel_tol=1e-10):
                raise ValueError("Wrong lead reduction")
        if not all(math.isfinite(y) and y > 0 for y in values.values()):
            raise ValueError("Invalid MSE")
        bucket[x // 1000] = values
    for sweep in groups.values():
        for g in sweep.values():
            end = max(g["monitor"])
            if list(g["monitor"]) != list(range(4, end + 1, 4)) or not set(g["full"]) <= (
                {40, 100, 200} & g["monitor"].keys()
            ):
                raise ValueError("Incomplete series")
            monitors = g["monitor"]
            for key in VIEWS:
                coords = [r[key] for r in monitors.values()]
                if any(a >= b for a, b in itertools.pairwise(coords)):
                    raise ValueError("Nonmonotonic budget")
                if any(r[key] != monitors[x][key] for x, r in g["full"].items()):
                    raise ValueError("Full evaluation must not count as training work")
    return stamp, groups


def budget_point(monitor, key, cap):
    if max(r[key] for r in monitor.values()) < cap:
        raise ValueError("Budget not reached")
    return max((r for r in monitor.values() if r[key] <= cap), key=lambda r: r[key])


def draw(stamp, groups, key, out):
    title, unit, cap, reference, ticks, _ = VIEWS[key]
    endpoints = [
        r[key] for sweep in groups.values() for g in sweep.values() for r in g["monitor"].values()
    ]
    left, right = min(endpoints) * 0.91, max(endpoints) * 1.09
    xticks = [t for t in ticks if left <= t <= right]

    def label(t):
        if key in ("minutes", "pflop"):
            return str(t)
        return f"{t}k" if t < 1000 else f"{t / 1000:g}M"

    fig = plt.figure(figsize=(16, 12), facecolor="white")
    fig.text(
        0.04,
        0.944,
        f"{title}  /  H=1 training",
        weight="bold",
        color=INK,
        fontsize=23,
    )
    fig.text(
        0.961,
        0.946,
        "IN PROGRESS     " + stamp,
        ha="right",
        color=MUTED,
        fontsize=12,
        weight="bold",
    )
    fig.text(
        0.04,
        0.906,
        f"Horizontal axis: {unit}   ·   Standardized MSE   ·   Both axes logarithmic   ·   Lower is better",
        fontsize=12.5,
        color=MUTED,
    )
    marks = [Line2D([], [], color=c, lw=3, label=str(v)) for v, c in COLORS.items()]
    marks.extend(
        [
            Line2D([], [], lw=2.3, color=INK, label="Validation"),
            Line2D([], [], lw=1.6, color=INK, ls=(0, (4, 2)), label="Train"),
            Line2D(
                [],
                [],
                ls="none",
                mfc="white",
                marker="o",
                ms=7,
                mec=INK,
                mew=1.6,
                label="Full validation",
            ),
        ]
    )
    fig.legend(
        handles=marks,
        loc="center left",
        bbox_to_anchor=(0.03, 0.867),
        ncol=7,
        frameon=False,
        fontsize=12,
        columnspacing=2.4,
        labelcolor=INK,
    )
    for i, (axis, subtitle) in enumerate(
        [("context", "Context frames  /  batch 4"), ("batch", "Batch size  /  8-frame context")]
    ):
        sweep = groups[axis]
        chosen = {v: budget_point(g["monitor"], key, cap) for v, g in sweep.items()}
        comparison = "last checkpoint within" if key in ("minutes", "pflop") else "at"
        y = 0.815 - i * 0.387
        fig.text(0.04, y, subtitle, fontsize=15.5, weight="bold", color=INK)
        fig.text(
            0.96,
            y,
            f"Fixed-window validation: {comparison} {reference}",
            ha="right",
            fontsize=11.5,
            color=MUTED,
        )
        for j, (metric, heading, detail) in enumerate(METRICS):
            ax = fig.add_axes((0.065 + 0.315 * j, y - 0.272, 0.273, 0.213))
            ax.set_title(heading + "   ·   " + detail, loc="left", size=11.6, pad=11, color=INK)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(left, right)
            ax.set_xticks(xticks, labels=[label(t) for t in xticks])
            ax.axvline(cap, color="#8f9daa", lw=1, ls=":", zorder=0.2)
            values = []
            for k, (v, g) in enumerate(sweep.items()):
                color = COLORS[v]
                m = g["monitor"]
                for name, ls, lw, alpha in [
                    ("train", (0, (4, 2.4)), 1.3, 0.83),
                    ("valid", "-", 2.1, 1),
                ]:
                    loss = [r[name + "_" + metric] for r in m.values()]
                    values.extend(loss)
                    ax.plot(
                        [r[key] for r in m.values()], loss, color=color, lw=lw, ls=ls, alpha=alpha
                    )
                for r in g["full"].values():
                    value = r["valid_" + metric]
                    values.append(value)
                    ax.plot(r[key], value, "o", mfc="white", ms=5.8, mec=color, mew=1.5, zorder=6)
                ax.text(
                    0.125 + k * 0.25,
                    -0.194,
                    str(v),
                    color=color,
                    transform=ax.transAxes,
                    weight="bold",
                    ha="center",
                    fontsize=11.5,
                )
                ax.text(
                    0.125 + k * 0.25,
                    -0.287,
                    f"{chosen[v]['valid_' + metric]:.5f}",
                    color=INK,
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=11,
                )
            lo, hi = min(values) * 0.898, max(values) * 1.1
            ax.set_ylim(lo, hi)
            ticks = [
                t / 100
                for t in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 25, 30, 40)
                if lo <= t / 100 <= hi
            ]
            ticks = ticks[:: max(1, math.ceil(len(ticks) / 8))]
            ax.set_yticks(ticks, labels=[f"{v:.3f}".rstrip("0") for v in ticks])
            style(ax)
    fig.text(
        0.04,
        0.043,
        {
            "minutes": "Measured on one H100 PCIe per run. Training time includes sampling and optimizer updates, not evaluation, checkpoint transfers or setup.",
            "pflop": "Estimate: forward and backward matrix multiplies, counting the causal triangle. Excludes elementwise ops, AdamW, kernel overhead and evaluation.",
            "examples": "Each sampled history predicts one target. Repeated samples count again. Context length changes the work per example, not the example count.",
            "inputs": "Input frame uses = sampled examples × context length. Repeated and overlapping histories count again. Target frames and static inputs are excluded.",
        }[key],
        fontsize=11,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.017,
        "Lines: 512 fixed train and 256 fixed validation windows. Circles: all eligible validation windows. Compare within rows: the two scans use different histories.",
        fontsize=11,
        color=MUTED,
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    stamp, groups = load(HERE / "scans-partial.csv")
    for key, view in VIEWS.items():
        draw(stamp, groups, key, HERE / view[-1])
