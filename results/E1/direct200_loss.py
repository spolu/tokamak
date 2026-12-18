"""Plot the same H=1 and H=4 evaluation losses for both direct fits.

uv run --no-project --with matplotlib==3.11.2 results/E1/direct200_loss.py
"""

import csv
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
FITS = {"h4": ("Direct H=4", "#ba4816"), "h8": ("Direct H=8", "#007d6c")}
PANELS = (
    ("loss", "H=1 loss", "Reset forecast at +2 μs"),
    ("h4_loss", "H=4 loss", "Mean over +2, +4, +6 and +8 μs"),
    ("lead_4", "Fourth step only", "Forecast at +8 μs"),
)
INK, MUTED = "#14283d", "#52667b"


def load(path):
    with path.open() as f:
        data = list(csv.DictReader(f))
    groups = {stage: {"monitor": [], "full": []} for stage in FITS}
    for row in data:
        stage, scope = row["stage"], row["scope"]
        x = int(row["frames"])
        if x != 32 * int(row["step"]) or x != int(stage[1:]) * int(row["examples"]):
            raise ValueError("Training frame count changed")
        scores = {}
        for split in ("train", "valid"):
            scores[split] = {"loss": float(row[split + "_loss"])}
            if split == "valid" or scope == "monitor":
                leads = [float(row[f"{split}_lead_{i}"]) for i in range(1, 5)]
                avg = float(row[split + "_h4_loss"])
                if not math.isclose(sum(leads) / 4, avg, rel_tol=1e-10):
                    raise ValueError("H=4 must average the four leads on four-step support")
                scores[split].update(h4_loss=avg, lead_4=leads[-1])
            if not all(math.isfinite(v) and v > 0 for v in scores[split].values()):
                raise ValueError("Expected positive MSE")
        if x:  # Zero-compute initialization has no position on a logarithmic axis.
            groups[stage][scope].append((x // 1000, scores))
    end = groups["h4"]["monitor"][-1][0]
    for g in groups.values():
        if end > 200 or [x for x, _ in g["monitor"]] != list(range(4, end + 1, 4)):
            raise ValueError("Missing or unpaired fixed-window checkpoints")
        if [x for x, _ in g["full"]] != [x for x in (40, 100, 200) if x <= end][: len(g["full"])]:
            raise ValueError("Unexpected full evaluations")
    if [x for x, _ in groups["h4"]["full"]] != [x for x, _ in groups["h8"]["full"]]:
        raise ValueError("Unpaired full evaluations")
    return groups, end


def draw(src, dest):
    groups, end = load(src)
    full = bool(groups["h4"]["full"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 8.3), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.704, bottom=0.304, wspace=0.105)
    fig.text(
        0.04,
        0.925,
        "Direct H=4 vs H=8  /  Train and validation loss",
        fontsize=22,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.873,
        f"{end}k of 200k predicted training frames each   ·   Standardized MSE   ·   Both axes logarithmic   ·   Lower is better",
        fontsize=12,
        color=MUTED,
    )
    marks = [Line2D([], [], lw=3, color=c, label=name) for name, c in FITS.values()]
    marks.extend(
        [
            Line2D([], [], color=INK, lw=2.3, label="Validation"),
            Line2D([], [], color=INK, lw=1.8, ls=(0, (4, 2)), label="Train"),
        ]
    )
    if full:
        marks.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                mfc="white",
                mec=INK,
                mew=1.6,
                ms=7,
                label="Full validation",
            )
        )
    fig.legend(
        handles=marks,
        loc="center left",
        bbox_to_anchor=(0.029, 0.82),
        frameon=False,
        ncol=len(marks),
        fontsize=12,
        labelcolor=INK,
    )
    values = [
        v
        for g in groups.values()
        for series in g.values()
        for _, q in series
        for score in q.values()
        for v in score.values()
    ]
    lo, hi = min(values) * 0.93, max(values) * 1.08
    xticks = (
        [4, 6, 8, 12, 16, 24, 32, 40] if end <= 40 else [4, 6, 10, 16, 25, 40, 60, 100, 150, 200]
    )
    xticks = [x for x in xticks if x <= end]
    yticks = [
        v / 100
        for v in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 25, 30, 40)
        if lo <= v / 100 <= hi
    ]
    for ax, (metric, title, subtitle) in zip(axes, PANELS, strict=True):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(3.75, end * 1.07)
        ax.set_ylim(lo, hi)
        ax.set_xticks(xticks, labels=[f"{v}k" for v in xticks])
        ax.set_yticks(yticks, labels=[f"{v:.3f}".rstrip("0") for v in yticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(color="#dfe6ec", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=11)
        ax.text(0, 1.14, title, transform=ax.transAxes, fontsize=15, weight="bold", color=INK)
        ax.text(0, 1.055, subtitle, transform=ax.transAxes, fontsize=11.5, color=MUTED)
        ax.set_xlabel("Predicted training frames", fontsize=11.5, color=MUTED, labelpad=9)
        for i, (stage, (name, color)) in enumerate(FITS.items()):
            x, points = zip(*groups[stage]["monitor"], strict=True)
            train = [q["train"][metric] for q in points]
            valid = [q["valid"][metric] for q in points]
            ax.plot(x, train, ls=(0, (4, 2.3)), color=color, lw=1.8)
            ax.plot(x, valid, color=color, lw=2.35)
            for k, score in groups[stage]["full"]:
                ax.plot(
                    k,
                    score["valid"][metric],
                    marker="o",
                    ms=7,
                    mfc="white",
                    mec=color,
                    mew=1.7,
                    zorder=6,
                )
            y = -0.38 - i * 0.092
            ax.text(0, y, name, transform=ax.transAxes, color=color, weight="bold", fontsize=11.5)
            for x0, value in ((0.64, train[-1]), (0.985, valid[-1])):
                ax.text(
                    x0,
                    y,
                    f"{value:.5f}",
                    transform=ax.transAxes,
                    color=INK,
                    ha="right",
                    fontsize=11.5,
                )
        for x0, heading in ((0, f"At {end}k"), (0.64, "Train"), (0.985, "Validation")):
            ax.text(
                x0,
                -0.28,
                heading,
                transform=ax.transAxes,
                color=MUTED,
                ha="right" if x0 else "left",
                fontsize=11,
            )
    fig.text(
        0.04,
        0.057,
        "Lines and tables: 512 fixed train windows and 256 fixed validation windows per metric. Each run has equal weight.",
        fontsize=11,
        color=MUTED,
    )
    note = (
        "Circles: full validation on 12,528 reset windows or 12,480 four-step windows."
        if full
        else "Full validation is not included in this snapshot."
    )
    fig.text(0.04, 0.024, note + "  Zero-compute initialization omitted.", fontsize=11, color=MUTED)
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw(HERE / "direct200-loss.csv", HERE / "direct200-loss.png")
