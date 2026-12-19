"""Replot the in-progress 200k context and batch scans without filling missing points.

uv run --no-project --with matplotlib==3.11.2 results/E1/scans_partial.py
"""

import csv
import math
from pathlib import Path

from scan_loss import COLORS, INK, METRICS, MUTED, Line2D, plt, style

HERE = Path(__file__).resolve().parent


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
        values = {}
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
    return stamp, groups


def draw(stamp, groups, out):
    fig = plt.figure(figsize=(16, 12), facecolor="white")
    fig.text(
        0.04,
        0.944,
        "H=1 training  /  Context and batch scans",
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
        "Standardized MSE   ·   Both axes logarithmic   ·   Lower is better   ·   200k predicted training frames per fit",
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
        common = min(max(g["monitor"]) for g in sweep.values())
        y = 0.815 - i * 0.387
        fig.text(0.04, y, subtitle, fontsize=15.5, weight="bold", color=INK)
        fig.text(
            0.96,
            y,
            f"Fixed-window validation at {common}k frames shown below each plot",
            ha="right",
            fontsize=11.5,
            color=MUTED,
        )
        for j, (metric, heading, detail) in enumerate(METRICS):
            ax = fig.add_axes((0.065 + 0.315 * j, y - 0.272, 0.273, 0.213))
            ax.set_title(heading + "   ·   " + detail, loc="left", size=11.6, pad=11, color=INK)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(3.65, 218)
            ticks = [4, 8, 16, 32, 60, 100, 200]
            ax.set_xticks(ticks, labels=[f"{t}k" for t in ticks])
            ax.axvline(common, color="#8f9daa", lw=1, ls=":", zorder=0.2)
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
                    ax.plot(list(m), loss, color=color, lw=lw, ls=ls, alpha=alpha)
                for x, r in g["full"].items():
                    value = r["valid_" + metric]
                    values.append(value)
                    ax.plot(x, value, "o", mfc="white", ms=5.8, mec=color, mew=1.5, zorder=6)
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
                    f"{m[common]['valid_' + metric]:.5f}",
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
        "Horizontal axis: predicted training frames. Dotted line: latest checkpoint shared by all four settings in that row. Curves stop at the last measurement.",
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
    draw(*load(HERE / "scans-partial.csv"), HERE / "scans-partial.png")
