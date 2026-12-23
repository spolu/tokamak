"""Draw matched validation scores on the nine shared fields. No private inputs."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

HERE = Path(__file__).parent / "live"
MODELS = (
    ("moment9", "9-field control", "#0b6d84"),
    ("moment13_common", "13-field feedback", "#bf5015"),
)
METRICS = (
    ("valid_loss", "One-step reset · +2 µs"),
    ("valid_h4_loss", "Mean over four free steps"),
    ("valid_lead_4", "Fourth free step · +8 µs"),
)


def draw(folder):
    with (folder / "curves.csv").open() as stream:
        data = [r for r in csv.DictReader(stream) if int(r["targets"]) > 0]
    monitor, full = ([r for r in data if r["scope"] == s] for s in ("monitor", "full"))
    if not monitor:
        raise ValueError("Need at least one post-update comparison")
    fig, grid = plt.subplots(1, 3, figsize=(13.2, 5.2))
    fig.subplots_adjust(left=0.062, right=0.98, bottom=0.24, top=0.705, wspace=0.27)
    ink, gray = "#142e47", "#435e70"
    fig.text(
        0.026,
        0.912,
        "FAFT zero-shift XL · validation error on the same nine fields",
        weight="bold",
        fontsize=18,
        color=ink,
    )
    handles = [Line2D([], [], lw=2.4, color=c, label=name) for _, name, c in MODELS]
    if full:
        handles.append(Line2D([], [], color=ink, marker="o", ls="none", label="Full validation"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.018, 0.88), ncols=3, frameon=False)
    for ax, (key, title) in zip(grid, METRICS, strict=True):
        for model, _, color in MODELS:
            col = f"{model}_{key}"
            x = [int(r["targets"]) / 1000 for r in monitor]
            y = [float(r[col]) for r in monitor]
            ax.plot(x, y, color=color, lw=1.8, marker="." if len(x) < 5 else None)
            ax.scatter(
                [int(r["targets"]) / 1000 for r in full],
                [float(r[col]) for r in full],
                color=color,
                edgecolor="white",
                s=55,
                zorder=3,
            )
        ax.set_title(title, fontsize=11, loc="left", weight="bold", color=ink, pad=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=gray)
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.grid(color="#dbe5ed", lw=0.8)
    fig.text(0.53, 0.113, "Sampled training targets (thousands)", ha="center", color=gray)
    fig.text(
        0.025,
        0.038,
        "Lines: 16 fixed windows per validation run. "
        + ("Dots: all eligible origins. " if full else "Monitor only. ")
        + "Step zero omitted. The four M3 errors do not enter these scores.",
        color=gray,
    )
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, default=HERE, nargs="?")
    draw(cli.parse_args().folder)
