"""All measured context-scan curves, including the early stop at 32.

uv run --no-project --with matplotlib==3.11.2 results/E1/context_curves.py
"""

from pathlib import Path

from scan_loss import CONTEXT_COLORS, INK, METRICS, MUTED, Line2D, load, plt, style

HERE = Path(__file__).resolve().parent
VIEWS = (
    ("Training examples", "One next-frame target per example", [4, 8, 16, 32, 60, 100, 200]),
    (
        "H100 training minutes",
        "Excludes scoring, setup and transfers",
        [0.7, 1, 2, 4, 8, 15, 30, 60, 120, 200],
    ),
    (
        "Input-frame uses",
        "Examples × history length, including repeats",
        [4, 10, 25, 64, 160, 400, 1000, 2500, 5000],
    ),
)


def draw(groups, path):
    fig, axes = plt.subplots(3, 3, figsize=(16, 13.5))
    fig.subplots_adjust(left=0.066, right=0.97, top=0.818, bottom=0.08, wspace=0.23, hspace=0.43)
    fig.text(0.035, 0.946, "How much history helps?", color=INK, weight="bold", size=23)
    fig.text(
        0.97,
        0.949,
        "H=1 training    /    Batch 4    /    Seed 17",
        ha="right",
        size=14,
        color=MUTED,
    )
    fig.text(
        0.036,
        0.911,
        "Same ordered targets for every history. Context 32 stops at 152k scored examples; all others reach 200k. Lower MSE is better.",
        size=13,
        color=MUTED,
    )
    handles = [
        Line2D([], [], lw=3, color=c, label=f"{n} frame{'s' if n > 1 else ''}")
        for n, c in CONTEXT_COLORS.items()
    ]
    handles.extend(
        [
            Line2D([], [], lw=2, color=INK, label="Validation"),
            Line2D([], [], lw=1.5, color=INK, ls="--", label="Train"),
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                mfc="white",
                mec=INK,
                mew=1.5,
                label="Full validation",
            ),
        ]
    )
    fig.legend(
        handles=handles,
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.026, 0.873),
        loc="center left",
        fontsize=11.4,
        labelcolor=INK,
        columnspacing=1.45,
    )
    for col, (metric, _, _) in enumerate(METRICS):
        for i, (name, _, ticks) in enumerate(VIEWS):
            ax = axes[i, col]
            if i == 0:
                ax.set_title(
                    [
                        "Reset  ·  +2 µs",
                        "Four-step mean  ·  +2 to +8 µs",
                        "Fourth prediction  ·  +8 µs",
                    ][col],
                    color=INK,
                    size=14,
                    weight="bold",
                    loc="left",
                    pad=13,
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            for n, g in reversed(groups.items()):
                c = CONTEXT_COLORS[n]

                def budget(point, history=n, view=i):
                    examples, minutes, _ = point
                    return (examples, minutes, examples * history)[view]

                points = g["monitor"][1:]
                for split, ls, lw, alpha in [
                    ("train", (0, (4, 2.4)), 1.12, 0.62),
                    ("valid", "-", 1.85, 0.98),
                ]:
                    ax.plot(
                        [budget(p) for p in points],
                        [p[2][f"{split}_{metric}"] for p in points],
                        ls=ls,
                        lw=lw,
                        alpha=alpha,
                        color=c,
                    )
                for p in g["full"]:
                    ax.plot(
                        budget(p),
                        p[2]["valid_" + metric],
                        "o",
                        mfc="white",
                        ms=5.8,
                        mec=c,
                        mew=1.5,
                        zorder=4,
                    )
            ax.set_xlim([(3.55, 227), (0.585, 245), (3.1, 6300)][i])
            ax.set_xticks(
                ticks,
                labels=[
                    str(t) if i == 1 else f"{t}k" if t < 1000 else f"{t / 1000:g}M" for t in ticks
                ],
            )
            ax.set_xlabel(name, color=INK, fontsize=12, labelpad=9, weight="bold")
            yticks = [
                [0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1],
                [0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.14],
                [0.06, 0.08, 0.10, 0.12, 0.15, 0.18],
            ][col]
            ax.set_yticks(yticks, labels=[f"{v:g}" for v in yticks])
            ax.set_ylim([(0.013, 0.109), (0.034, 0.151), (0.053, 0.21)][col])
            ax.set_ylabel("MSE", color=MUTED, size=10)
            style(ax)
    fig.text(
        0.035,
        0.031,
        "Log scales. Lines: fixed windows (512 train, 256 validation). Circles: 12,144 reset or 12,096 four-step validation windows. No extrapolation.",
        color=MUTED,
        size=11,
    )
    fig.text(
        0.035,
        0.01,
        "GPU time excludes evaluation and setup. Input-frame uses count every read of a history, including repeats. They are not unique frames.",
        color=MUTED,
        size=11,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw(load(HERE / "context-curves.csv", "context"), HERE / "context-curves.png")
