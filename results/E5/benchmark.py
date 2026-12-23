"""Plot measured train32 scaling and the corresponding full-budget train220 projection."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from results.E5 import estimate

ROOT = Path(__file__).parent
INK, MUTED, GRID = "#162f46", "#466075", "#d9e3eb"
XL, XXL, OTHER = "#1864ae", "#098170", "#95b5ce"


def plot():
    with (ROOT / "benchmark.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "isolated"]
    node = estimate.project(estimate.TRAIN_FRAMES, estimate.measured())
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.8, 4.65), gridspec_kw={"width_ratios": [1, 1.48]}
    )
    fig.subplots_adjust(left=0.07, bottom=0.25, top=0.78, right=0.975, wspace=0.52)
    for ax, title, subtitle in (
        (left, "Measured · train32", "Targets/s per group, global batch four"),
        (right, "Projected · train220", "Elapsed hours on one 8× H100 SXM node"),
    ):
        ax.set_title(title, fontsize=15, loc="left", color=INK, fontweight="bold", pad=36)
        ax.text(0, 1.08, subtitle, transform=ax.transAxes, color=MUTED)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)

    left.grid(axis="y", color=GRID)
    gpu = [1, 2, 4]
    for size, color, offset in (("xl", XL, 6), ("xxl", XXL, -10)):
        rate = {int(r["gpus"]): float(r["targets_s"]) for r in rows if r["run"] == size + "-1.6m"}
        left.plot(gpu, [rate[n] for n in gpu], "o-", lw=2.4, ms=7, color=color, label=size.upper())
        for n in gpu:
            left.text(n, rate[n] + offset, f"{rate[n]:.1f}", ha="center", color=color, weight="bold")
    left.set(xticks=gpu, yticks=range(0, 101, 25), xlim=(0.6, 4.4), ylim=(0, 100))
    left.set_xticklabels(["1 GPU", "2 GPUs", "4 GPUs"])
    left.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)

    right.grid(axis="x", color=GRID)
    right.set(xticks=range(0, 21, 5), xlim=(0, 20.25), ylim=(-0.46, 2.46))
    right.set_yticks([2, 1, 0], ["XL 1.6M · 2 GPUs", "XL 3.2M · 2 GPUs", "XXL 1.6M · 4 GPUs"])
    idle = {"facecolor": "#f1f5f8", "edgecolor": "#c7d4df", "hatch": "////", "lw": 0.5}
    for i, (train, finish) in zip((2, 1, 0), node.lanes.values(), strict=True):
        right.barh(i, train, height=0.5, color=XL)
        right.barh(i, finish - train, left=train, height=0.5, color=OTHER)
        right.text(
            train / 2, i, f"{train:.1f} h", ha="center", va="center", color="white", weight="bold"
        )
        if finish < node.elapsed:
            right.barh(i, node.elapsed - finish, left=finish, height=0.5, **idle)
        right.text(finish, i + 0.3, f"{finish:.1f} h", ha="right", va="bottom", weight="bold")
    right.legend(
        handles=[
            Patch(color=XL, label="Training"),
            Patch(color=OTHER, label="Other work"),
            Patch(**idle, label="Paid idle"),
        ],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        frameon=False,
        handlelength=1.6,
        columnspacing=1.2,
    )
    fig.text(
        0.5,
        0.034,
        "Left: isolated runs.  Right: concurrent rates, full schedules, 2 h fixed allowance.  Bars group costs, not execution order.",
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(ROOT / "benchmark.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
