"""Render projected-field diagnostics using only the public aggregate CSVs."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

INK = "#173246"
MUTED = "#48606c"
GRID = "#d9e3e7"
BLUE = "#2c64a5"
TEAL = "#006f62"
GOLD = "#ad6308"
RED = "#ae3d35"


def data(folder, name, **filters):
    with (folder / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in filters.items())]


def one(folder, name, **filters):
    (row,) = data(folder, name, **filters)
    return row


def page(title, subtitle):
    fig = plt.figure(figsize=(12, 6.1))
    fig.text(0.05, 0.905, title, size=18, weight="bold")
    fig.text(0.05, 0.842, subtitle, size=11, color=MUTED)
    return fig


def axis(fig, pos, title, direction="x"):
    ax = fig.add_axes(pos)
    ax.set_title(title, loc="left", pad=19, size=12)
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color=GRID, linewidth=0.9)
    ax.tick_params(length=0, pad=6)
    return ax


def finish(fig, out, key, note):
    fig.text(0.05, 0.041, note, size=9.6, color=MUTED)
    fig.savefig(out / (key + ".png"), dpi=165, facecolor="white")
    plt.close(fig)


def bars(ax, labels, values, span, colors, fmt="+.3f"):
    ax.set_xlim(*span)
    ax.axvline(0, color=INK, lw=0.8)
    rect = ax.barh(np.arange(len(values)), values, height=0.55, color=colors)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    for box, v, c in zip(rect, values, colors, strict=True):
        sign = 1 if v >= 0 else -1
        ax.text(
            v + sign * 0.018 * (span[1] - span[0]),
            box.get_y() + 0.5 * box.get_height(),
            format(v, fmt),
            ha="left" if sign > 0 else "right",
            va="center",
            color=c,
            weight="bold",
            size=10,
        )


def penalty(folder, out):
    fig = page(
        "The first radial penalty feeds k11 but damps total squared density",
        "At 10 µs, a small speed variation multiplies a large mean density jump. Projected field, fine timestep, two inner cells.",
    )
    sel = {"scheme": "P", "frame": 5, "sub": 2000}
    stats = {r["term"]: float(r["weighted"]) for r in data(folder, "speed", **sel)}
    ax = axis(fig, [0.169, 0.245, 0.313, 0.44], "k11 power rate (per µs)")
    bars(
        ax,
        ["Mean speed", "Mean jump", "Product", "Net penalty"],
        [stats[k] for k in ("mean_speed", "mean_jump", "product", "actual")],
        (-0.28, 0.6),
        [RED, TEAL, RED, INK],
    )
    ax = axis(fig, [0.655, 0.245, 0.307, 0.44], "Mean-jump term (per µs)")
    bars(
        ax,
        ["Actual speed", "Electric part", "Other part", "Uniform drift¹"],
        [stats[k] for k in ("mean_jump", "picked_electric", "picked_thermal", "uniform_electric")],
        (-0.16, 0.60),
        [TEAL, BLUE, RED, GOLD],
        "+.4f",
    )
    row = one(folder, "dissipation", **sel)
    fig.text(
        0.05,
        0.125,
        f"k11 jump amplitude is 1/{float(row['jump_ratio']):.1f} of the mean jump. All modes together: {float(row['all']):+.6f}/µs relative to total squared density.",
        size=10.4,
    )
    finish(
        fig,
        out,
        "penalty",
        "¹ Recompute the speed bound with y-averaged electric drift only. Fixed-state check, not an evolution. Power uses the nodal Jacobian.",
    )


def radial(folder, out):
    fig = page(
        "The radial slope falls before the mixed slope",
        "k11 electron density, 8–10 µs. Each curve uses integrated, accepted steps. Gkeyll provides endpoints only.",
    )
    axis0 = axis(fig, [0.092, 0.232, 0.371, 0.457], "Slope amplitude / starting amplitude", "y")
    axis1 = axis(fig, [0.572, 0.232, 0.365, 0.457], "Share on the two facing traces", "y")
    axis0.set_yscale("log")
    axis0.set_ylim(0.3, 240)
    axis0.set_yticks([0.5, 1, 3, 10, 30, 100], ["0.5×", "1×", "3×", "10×", "30×", "100×"])
    axis1.set_ylim(0.445, 1.022)
    axis1.set_yticks(np.arange(0.5, 1.01, 0.1))
    axis1.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in (axis0, axis1):
        ax.set_xlim(7.96, 10.06)
        ax.set_xticks(np.arange(8, 10.1, 0.5))
        ax.set_xlabel("Time (µs)")
    for mode, color in [("x_common", BLUE), ("xy_opposite", GOLD)]:
        h = data(folder, "history", scheme="P", sub=2000)
        axis0.plot(
            [float(r["time_us"]) for r in h],
            [float(r[mode + "_gain"]) for r in h],
            color=color,
            lw=2.2,
            marker="o",
            ms=4.5,
            label="Common x" if mode == "x_common" else "Opposite xy",
        )
        end = one(folder, "modes", scheme="P", sub=2000, mode=mode)
        axis0.scatter(
            [10.0012],
            [float(end["native_gain"])],
            color=TEAL,
            marker="D",
            s=47,
            edgecolors="white",
            linewidth=0.6,
        )
    axis0.annotate(
        "0.47×",
        xy=(8.201, 0.468),
        xytext=(8.49, 0.425),
        color=BLUE,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": BLUE},
    )
    axis0.text(9.82, 126, "Gkeyll 137–143×", ha="right", color=TEAL, weight="bold")
    axis0.legend(loc="upper left", frameon=False, borderpad=0.15)
    for arm, color, marker, label in [("N", BLUE, "o", "Shared nodes"), ("P", GOLD, "x", "Projection")]:
        h = data(folder, "history", scheme=arm, sub=2000)
        for p, ls in [("even", "--"), ("odd", "-")]:
            axis1.plot(
                [float(r["time_us"]) for r in h],
                [float(r[p + "_facing"]) for r in h],
                color=color,
                lw=2.6 if arm == "N" else 1.3,
                ls=ls,
                marker=marker,
                ms=6,
                mfc="white",
                label=label if p == "odd" else None,
            )
    for row in data(folder, "radial", scheme="kinetic"):
        axis1.scatter(
            [2 * int(row["frame"])],
            [float(row["facing_fraction"])],
            marker="D",
            s=39,
            color=TEAL,
            zorder=6,
            edgecolor="white",
            lw=0.6,
        )
    axis1.text(9.84, 0.953, "Gkeyll", color=TEAL, ha="right", weight="bold")
    axis1.text(8.76, 0.797, "Cell mean", color=INK, weight="bold")
    axis1.text(8.72, 0.563, "Binormal slope", color=INK, weight="bold")
    axis1.legend(loc="lower left", frameon=False, ncol=2, borderpad=0.1, fontsize=9.3)
    finish(
        fig,
        out,
        "radial",
        "Left: projected model. Right: N and P nearly coincide; dashed lines use mean and x, solid lines use y and xy. Diamonds: Gkeyll.",
    )


def exchange(folder, out):
    fig = page(
        "The two radial coefficients exchange power in the wrong direction",
        "A = common x, B = opposite xy. Positive means transfer from A into B. Same central advection stencil on each snapshot.",
    )
    ax = axis(fig, [0.157, 0.243, 0.29, 0.45], "Transfer into B (per µs)")

    def rate(arm, frame):
        return float(
            one(folder, "exchange", scheme=arm, frame=frame, sub=0 if arm == "kinetic" else 2000)[
                "xy_from_x"
            ]
        )

    bars(
        ax,
        ["Gkeyll 8 µs", "Model 8 µs", "Gkeyll 10 µs", "Model 10 µs"],
        [rate(s, t) for t in (4, 5) for s in ("kinetic", "P")],
        (-1.81, 3.54),
        [TEAL, BLUE, TEAL, RED],
        "+.2f",
    )
    ax = axis(fig, [0.654, 0.243, 0.311, 0.45], "Substitute Gkeyll inputs at 10 µs")

    def value(x, b, v):
        return float(
            one(
                folder,
                "crosses",
                scheme="P",
                sub=2000,
                frame=5,
                native_x=x,
                native_xy=b,
                native_velocity=v,
            )["to_xy_us"]
        )

    bars(
        ax,
        ["Velocity only", "A only", "B only", "A and B", "All three"],
        [value(*t) for t in [(0, 0, 1), (1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)]],
        (-1.96, 3.68),
        [RED, GOLD, GOLD, BLUE, TEAL],
        "+.2f",
    )
    fig.text(
        0.05,
        0.127,
        "Changing velocity alone keeps the wrong sign. Changing both density patterns restores the direction with model velocity.",
        size=10.4,
    )
    finish(
        fig,
        out,
        "exchange",
        "Projected model, fine timestep. Rates use each pair’s squared amplitude. Static substitutions do not modify any simulation.",
    )


def connection(folder, out):
    fig = page(
        "Projection corrects the map, not the incoming wave",
        "Left: k11 lower potential error at 10 µs. Right: independent k4 probe with opposite signs at full amplitude.",
    )
    ax = axis(fig, [0.179, 0.227, 0.294, 0.468], "Lower trace error", "x")
    ax.set_xlim(0, 1.21)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    keys = ["native_upper", "native_charge", "model"]
    pos = np.arange(3)
    for arm, color, d, name in [("N", BLUE, -0.165, "Shared nodes"), ("P", GOLD, 0.165, "Projection")]:
        vals = [
            float(
                one(folder, "fields", sub=2000, frame=5, scheme=arm, source=k, quantity="lower_V")[
                    "rel"
                ]
            )
            for k in keys
        ]
        rect = ax.barh(pos + d, vals, height=0.291, color=color, label=name)
        ax.bar_label(
            rect,
            labels=["<0.00001%" if v < 1e-6 else f"{100 * v:.1f}%" for v in vals],
            padding=4,
            color=color,
            weight="bold",
            fontsize=9.7,
        )
    ax.set_yticks(pos, ["Gkeyll upper", "Gkeyll charge", "Evolved charge"])
    ax.invert_yaxis()
    ax = axis(fig, [0.58, 0.227, 0.36, 0.468], "Signed k4 amplitude / initial amplitude", "y")
    for arm, color, mark, name in [("N", BLUE, "o", "Shared nodes"), ("P", GOLD, "s", "Projection")]:
        q = data(folder, "quarters", scheme=arm, sub=1000, factor=1)
        y = np.array([float(r["rms"]) for r in q])
        x = [float(r["time_us"]) for r in q]
        ax.plot(x, y / y[0], marker=mark, color=color, label=name, ms=5, lw=2.1)
        ax.text(4.10, y[-1] / y[0], f"{y[-1] / y[0]:.2f}×", color=color, weight="bold", va="center")
    ax.set_xlim(-0.07, 4.87)
    ax.set_xticks(range(5))
    ax.set_xlabel("Time since cold start (µs)")
    ax.legend(loc="upper left", frameon=False)
    finish(
        fig,
        out,
        "connection",
        "Gkeyll upper and charge are fixed-state diagnostics. Only the bottom bars use the autonomous endpoint. Probe gain is not spontaneous growth.",
    )


def main(folder, out):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.4,
            "axes.titleweight": "bold",
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    out.mkdir(exist_ok=True)
    for draw in (penalty, radial, exchange, connection):
        draw(folder, out)


if __name__ == "__main__":
    import sys

    main(*map(Path, sys.argv[1:]))
