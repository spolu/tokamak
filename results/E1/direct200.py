"""Replot matched 200k runs. No training, private data or network access required.

uv run --no-project --with matplotlib==3.11.2 results/E1/direct200.py
"""

import csv
import math
from pathlib import Path

from h4_stages import BLUE, INK, MUTED, ORANGE, load, plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
GREEN = "#007d6c"
PATHS = {"warm": ("H=1 → H=4", BLUE), "h4": ("Direct H=4", ORANGE), "h8": ("Direct H=8", GREEN)}


def direct(source):
    with source.open() as f:
        data = list(csv.DictReader(f))
    if len(data) != 108:
        raise ValueError("Expected 54 evaluations per model")
    groups = {}
    for key, h in [("h4", 4), ("h8", 8)]:
        for scope in ("monitor", "full"):
            full = scope == "full"
            rows = [r for r in data if r["stage"] == key and r["scope"] == scope]
            expected = [1250, 3125, 6250] if full else list(range(0, 6251, 125))
            if [int(r["step"]) for r in rows] != expected:
                raise ValueError("Missing checkpoint")
            for row, step in zip(rows, expected, strict=True):
                if int(row["frames"]) != step * 32 or int(row["examples"]) * h != step * 32:
                    raise ValueError("Unmatched compute")
                for n in (4, 8):
                    # Lead 4 is always taken from the common four-step support.
                    col = "lead_" if n == 4 else "h8_lead_"
                    score = n == 4 or (step == 6250 if full else step % 625 == 0)
                    for split in ("valid", "train"):
                        present = score and (split == "valid" or not full)
                        raw = [row[f"{split}_{col}{i}"] for i in range(1, n + 1)]
                        avg = row[f"{split}_h{n}_loss"]
                        if not present:
                            if any(raw) or avg:
                                raise ValueError("Unexpected support")
                            continue
                        vals = list(map(float, raw))
                        if not all(math.isfinite(v) and v > 0 for v in vals) or not math.isclose(
                            sum(vals) / n, float(avg), rel_tol=1e-10
                        ):
                            raise ValueError("Inconsistent leads")
            groups[key, scope] = rows
    return groups


def points(records, lead):
    suffix = "lead_4" if lead == 4 else "h8_lead_8"
    values = []
    for row in records:
        if int(row["step"]) and row["valid_" + suffix]:
            train = row["train_" + suffix]
            values.append(
                (
                    int(row["frames"]) / 1000,
                    float(row["valid_" + suffix]),
                    float(train) if train else None,
                )
            )
    return values


def curves(groups, history, lead):
    result = {}
    if lead == 4:
        # The parent endpoint was measured twice; load() verifies their agreement.
        result["warm"] = (
            history["h1", "monitor"] + history["warm", "monitor"][1:],
            history["h1", "full"] + history["warm", "full"],
        )
    for key in ("h4", "h8"):
        result[key] = (points(groups[key, "monitor"], lead), points(groups[key, "full"], lead))
    return result


def format_loss(ax, values):
    ax.set_yscale("log")
    low, high = min(values) * 0.92, max(values) * 1.13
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
            18,
            22,
            26,
            32,
            40,
            50,
            60,
            80,
            100,
            150,
            200,
        )
        if low < v / 100 < high
    ]
    if len(ticks) >= 3:
        ax.set_yticks(ticks, labels=[f"{v:.3f}".rstrip("0") for v in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(low, high)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=11)
    ax.grid(color="#dfe6ec", lw=0.8)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.set_ylabel("Standardized MSE", color=INK, fontsize=11, labelpad=10)


def plot(groups, history, lead, dest):
    series = curves(groups, history, lead)
    four = lead == 4
    fig = plt.figure(figsize=(13.5, 8), facecolor="white")
    fig.text(
        0.045, 0.933, f"Forecast error at +{2 * lead} μs", fontsize=22, weight="bold", color=INK
    )
    fig.text(
        0.045,
        0.888,
        "200,000 predicted frames per path   ·   One forecast lead, not the rollout mean   ·   Lower is better",
        fontsize=12,
        color=MUTED,
    )
    handles = [Line2D([], [], color=PATHS[key][1], lw=3, label=PATHS[key][0]) for key in series]
    handles.extend(
        [
            Line2D([], [], color=INK, lw=2.2, label="Validation"),
            Line2D([], [], color=INK, lw=1.6, ls=(0, (4, 2)), label="Train"),
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                ms=7,
                mfc="white",
                mec=INK,
                mew=1.7,
                label="Full validation",
            ),
        ]
    )
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.034, 0.837),
        ncol=len(handles),
        frameon=False,
        fontsize=11.4,
        columnspacing=1.65,
        labelcolor=INK,
    )
    ax = fig.add_axes((0.095, 0.253, 0.853 if four else 0.433, 0.512))
    ax.set_xscale("log")
    ax.set_xlim(1.86 if four else 18.6, 211)
    ticks = ([2, 4, 6, 10, 15] if four else []) + [20, 30, 50, 75, 100, 150, 200]
    ax.set_xticks(ticks, labels=[f"{t}k" for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(
        "Cumulative predicted training frames (log scale)", color=INK, fontsize=12, labelpad=10
    )
    if four:
        ax.axvspan(100, 211, color="#eff6fa", zorder=-2)
        ax.axvline(100, lw=1, color=MUTED, ls=(0, (4, 3)))
        ax.text(
            103,
            0.93,
            "H=4 fine-tuning",
            transform=ax.get_xaxis_transform(),
            fontsize=10,
            color=BLUE,
            weight="bold",
        )
    else:
        ax.set_title("Eighth forecast across training", fontsize=11, color=INK, loc="left", pad=10)
    values = []
    for i, (key, (monitor, full)) in enumerate(series.items()):
        label, color = PATHS[key]
        x, y, z = zip(*monitor, strict=True)
        ax.plot(x, z, ls=(0, (4, 2.4)), color=color, lw=1.6)
        ax.plot(x, y, color=color, lw=2.25)
        ax.scatter(
            [v[0] for v in full],
            [v[1] for v in full],
            s=52,
            facecolor="white",
            edgecolor=color,
            lw=1.8,
            zorder=6,
        )
        values.extend([*y, *z, *(v[1] for v in full)])
        pos = 0.045 + i * (0.31 if four else 0.43)
        fig.text(pos, 0.121, label, fontsize=12, weight="bold", color=color)
        fig.text(
            pos, 0.087, f"Full validation at 200k: {full[-1][1]:.5f}", fontsize=11.5, color=INK
        )
    format_loss(ax, values)
    if not four:
        ax2 = fig.add_axes((0.64, 0.253, 0.308, 0.512))
        ax2.set_title(
            "All leads at 200k · full validation", fontsize=11, color=INK, loc="left", pad=10
        )
        ax2.set_xlabel("Forecast time (μs)", color=INK, fontsize=12, labelpad=10)
        times = range(2, 17, 2)
        ax2.set_xticks(times)
        vals = []
        for key in series:
            final = groups[key, "full"][-1]
            y = [float(final[f"valid_h8_lead_{i}"]) for i in range(1, 9)]
            ax2.plot(times, y, "o-", color=PATHS[key][1], markerfacecolor="white", mew=1.8, lw=2.2)
            vals.extend(y)
        format_loss(ax2, vals)
    n = 12480 if four else 12416
    fig.text(
        0.045,
        0.032,
        f"Lines over training: 512 fixed train and 256 fixed validation windows. Circles: all {n:,} validation windows. Equal run weights.",
        fontsize=10.6,
        color=MUTED,
    )
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    data = direct(HERE / "direct200.csv")
    history = load(HERE / "lead4.csv")
    for step in (4, 8):
        plot(data, history, step, HERE / f"direct200-{step * 2}us.png")
