"""Replot the H=1-only control with its frame-matched comparators.

uv run --no-project --with matplotlib==3.11.2 results/E1/h1_200k.py
"""

import csv
import math
from pathlib import Path

from direct200_loss import FITS, INK, MUTED, PANELS, Line2D, NullLocator, plt

HERE = Path(__file__).resolve().parent
PATHS = {"h1": ("Direct H=1", "#155da6"), **FITS, "curriculum": ("H=1 → H=4", "#8a478f")}


def load(path):
    groups = {name: {"monitor": {}, "full": {}} for name in PATHS}
    with path.open() as f:
        for row in csv.DictReader(f):
            name, scope = row["path"], row["scope"]
            data = groups[name][scope]
            frames = int(row["frames"])
            if frames % 4000 or not 0 < frames <= 200_000 or frames in data:
                raise ValueError("Invalid training frame count")
            if name == "curriculum":
                expected = (
                    4 * int(row["step"]) if frames <= 100_000 else 100_000 + 32 * int(row["step"])
                )
            else:
                expected = (4 if name == "h1" else 32) * int(row["step"])
            if frames != expected:
                raise ValueError("Mismatched training work")
            scores = {}
            for panel in ("train", "valid"):
                scores[panel + "_loss"] = float(row[panel + "_loss"])
                if panel == "train" and scope == "full":
                    if row["train_h4_loss"] or row["train_lead_4"]:
                        raise ValueError("Full training scores are reset only")
                    continue
                leads = [float(row[f"{panel}_lead_{i}"]) for i in range(1, 5)]
                avg = float(row[panel + "_h4_loss"])
                if not math.isclose(sum(leads) / 4, avg, rel_tol=1e-10):
                    raise ValueError("Four-step mean does not match the individual leads")
                scores[panel + "_h4_loss"] = avg
                scores[panel + "_lead_4"] = leads[-1]
            if not all(math.isfinite(x) and x > 0 for x in scores.values()):
                raise ValueError("Expected positive, finite losses")
            data[frames] = scores
    end = max(groups["h1"]["monitor"])
    for group in groups.values():
        if list(group["monitor"]) != list(range(4000, end + 1, 4000)):
            raise ValueError("Missing matched monitor")
        if list(group["full"]) != [x for x in (40_000, 100_000, 200_000) if x <= end]:
            raise ValueError("Missing matched full validation")
    return groups, end


def draw(groups, end, dest, *, compare):
    fig, axes = plt.subplots(1, 3, figsize=(15, 8.5))
    fig.subplots_adjust(left=0.065, right=0.97, top=0.70, bottom=0.32, wspace=0.23)
    focus = groups["h1"]
    title = (
        "Validation at matched training compute"
        if compare
        else "H=1 only  /  Train and validation loss"
    )
    fig.text(0.04, 0.925, title, fontsize=22, weight="bold", color=INK)
    fig.text(
        0.04,
        0.875,
        f"{end // 1000}k of 200k predicted frames   ·   Standardized MSE   ·   Both axes logarithmic   ·   Lower is better",
        fontsize=12,
        color=MUTED,
    )
    if compare:
        labels = [(label, color, "-") for label, color in PATHS.values()]
    else:
        labels = [("Validation", PATHS["h1"][1], "-"), ("Train", "#b54714", (0, (4, 2)))]
    legend = [Line2D([], [], color=c, ls=ls, lw=2.6, label=label) for label, c, ls in labels]
    if focus["full"]:
        legend.append(
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                mfc="white",
                mec=INK,
                mew=1.6,
                ms=7,
                label="Full validation",
            )
        )
    fig.legend(
        handles=legend,
        loc="center left",
        bbox_to_anchor=(0.029, 0.817),
        frameon=False,
        ncol=len(legend),
        fontsize=12,
        labelcolor=INK,
    )
    for ax, (metric, heading, detail) in zip(axes, PANELS, strict=True):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(3750, end * 1.08)
        ticks = (
            [4, 6, 8, 12, 16, 24, 32, 40]
            if end <= 40_000
            else [4, 6, 10, 16, 25, 40, 60, 100, 150, 200]
        )
        ticks = [x for x in ticks if x * 1000 <= end]
        ax.set_xticks([x * 1000 for x in ticks], labels=[f"{x}k" for x in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.text(0, 1.14, heading, transform=ax.transAxes, fontsize=15, weight="bold", color=INK)
        ax.text(0, 1.055, detail, transform=ax.transAxes, fontsize=11.5, color=MUTED)
        ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10.5)
        ax.grid(color="#dfe6ec", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Predicted training frames", fontsize=11.5, color=MUTED, labelpad=9)
        if compare and end > 100_000:
            ax.axvline(100_000, color=PATHS["curriculum"][1], lw=1, ls=":")
        values = []
        for i, (label, color, ls) in enumerate(labels):
            g = groups[list(PATHS)[i]] if compare else focus
            valid = compare or i == 0
            column = ("valid_" if valid else "train_") + metric
            x = list(g["monitor"])
            y = [g["monitor"][k][column] for k in x]
            values.extend(y)
            ax.plot(x, y, ls=ls, color=color, lw=2.2, marker="." if len(x) < 8 else None, ms=7)
            if valid:
                for k, v in g["full"].items():
                    ax.plot(
                        k, v[column], marker="o", ms=7, mfc="white", mec=color, mew=1.7, zorder=6
                    )
                    values.append(v[column])
            pos = -0.302 - i * 0.098
            ax.text(
                0, pos, label, transform=ax.transAxes, color=color, weight="bold", fontsize=11.5
            )
            ax.text(
                0.99,
                pos,
                f"{y[-1]:.5f}",
                transform=ax.transAxes,
                color=INK,
                ha="right",
                fontsize=11.5,
            )
        lo, hi = min(values) * 0.91, max(values) * 1.10
        ticks = [
            v / 100
            for v in (
                1,
                1.5,
                2,
                2.5,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                12,
                14,
                16,
                20,
                25,
                30,
                40,
                50,
                60,
                80,
                100,
                150,
            )
            if lo <= v / 100 <= hi
        ]
        if len(ticks) >= 2:
            ax.set_yticks(ticks, labels=[f"{v:.3f}".rstrip("0") for v in ticks])
            ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(lo, hi)
    detail = (
        "Only the curriculum switches to H=4 at 100k frames."
        if compare
        else "Only H=1 enters the optimizer. Four-step forecasts use the model’s own outputs."
    )
    fig.text(
        0.04,
        0.052,
        f"Lines and values at {end // 1000}k: fixed windows, 16 per run. {detail}",
        fontsize=11,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.022,
        "512 training windows, 256 validation windows. Full validation uses 12,528 reset or 12,480 four-step windows. Equal run weights.",
        fontsize=10.5,
        color=MUTED,
    )
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    data, last = load(HERE / "h1-200k.csv")
    draw(data, last, HERE / "h1-200k-loss.png", compare=False)
    draw(data, last, HERE / "h1-200k-compare.png", compare=True)
