"""Plot the local rollout error rise from the published FAFT zero-shift measurements."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator, PercentFormatter

HERE = Path(__file__).resolve().parent
INK, MUTED = "#14283d", "#52667b"
COLORS = {"m": "#0b658f", "l": "#00815f", "xl": "#a7367a"}


def monitors():
    with (HERE / "big/losses.csv").open() as f:
        rows = list(csv.DictReader(f))
    for job in COLORS:
        series = {}
        for r in rows:
            n = int(r["examples"])
            if r["job"] != job or r["scope"] != "monitor" or not 140000 <= n <= 260000:
                continue
            if n in series or n != 4 * int(r["step"]):
                raise ValueError("Duplicate or misaligned sample")
            series[n] = [float(r[f"valid_lead_{i}"]) for i in range(1, 5)]
        if sorted(series) != list(range(140000, 260001, 10000)):
            raise ValueError("Missing validation monitor")
        yield job, series


def plot():
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.2, 5.5), width_ratios=(1.4, 1))
    fig.subplots_adjust(left=0.069, right=0.97, bottom=0.237, top=0.735, wspace=0.21)
    fig.text(
        0.028, 0.905, "FAFT zero-shift   /   1M schedule", color=INK, fontsize=20, weight="bold"
    )
    left.set_title("Fourth-step validation MSE", loc="left", color=INK, fontsize=14, pad=12)
    right.set_title("Error increase by forecast lead", loc="left", color=INK, fontsize=14, pad=12)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe4ec")
        ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
    left.set_xscale("log")
    left.set_yscale("log")
    left.xaxis.set_minor_locator(NullLocator())
    left.yaxis.set_minor_locator(NullLocator())
    left.axvspan(195, 215, color="#e9eef4", zorder=-1)
    for job, s in monitors():
        x = sorted(s)
        left.plot(
            [n / 1000 for n in x],
            [s[n][3] for n in x],
            color=COLORS[job],
            lw=2.2,
            marker="o",
            ms=5,
            label=job.upper(),
        )
        delta = [
            (s[200000][i] + s[210000][i]) / (s[190000][i] + s[220000][i]) - 1 for i in range(4)
        ]
        right.plot([2, 4, 6, 8], delta, color=COLORS[job], lw=2.2, marker="o", ms=6)
    ticks = [140, 160, 180, 200, 210, 220, 240, 260]
    left.set_xticks(ticks, labels=[f"{t}k" for t in ticks])
    left.set_xlim(138, 265)
    ys = [0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09]
    left.set_yticks(ys, labels=[f"{y:.3f}" for y in ys])
    left.set_xlabel("Sampled targets · log axes", color=MUTED, labelpad=9)
    right.set_xticks([2, 4, 6, 8], labels=["+2", "+4", "+6", "+8"])
    right.set_ylim(0, 0.27)
    right.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.set_xlabel("Free prediction lead (µs)", color=MUTED, labelpad=9)
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="center right",
        bbox_to_anchor=(0.98, 0.93),
        frameon=False,
        ncol=3,
        fontsize=13,
        labelcolor=INK,
    )
    fig.text(
        0.029,
        0.05,
        "Same 256 validation windows at every checkpoint. Right: mean MSE at 200k and 210k (shaded) relative to the mean at 190k and 220k.",
        color=MUTED,
        fontsize=11,
    )
    fig.savefig(HERE / "bump.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
