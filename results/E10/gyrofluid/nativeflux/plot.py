"""Render aggregate native and archived fluid diagnostics. Never load a raw DG record."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter

INK = "#132e46"
BLUE = "#12678b"
OCHRE = "#b4490c"
GREY = "#496072"
RULE = "#d7e1e6"
PAIRS = (
    ("observed", 0, BLUE, "o", "Gkeyll · observed"),
    ("P", 2000, OCHRE, "s", "Four moments · P"),
)


def records(folder, name, **keys):
    with (folder / (name + ".csv")).open() as stream:
        return [r for r in csv.DictReader(stream) if all(r[k] == str(v) for k, v in keys.items())]


def page(title, subtitle):
    f, axes = plt.subplots(2, 2, figsize=(11.6, 7.6))
    f.subplots_adjust(top=0.776, bottom=0.128, left=0.088, right=0.966, hspace=0.53, wspace=0.265)
    f.text(0.048, 0.945, title, weight="bold", size=19, va="top")
    f.text(0.048, 0.893, subtitle, color=GREY, size=11, va="top")
    handles = [
        Line2D([], [], color=color, marker=marker, label=label, lw=2.2, ms=5)
        for _, _, color, marker, label in PAIRS
    ]
    f.legend(
        handles=handles,
        ncols=2,
        loc="upper right",
        bbox_to_anchor=(0.978, 0.858),
        frameon=False,
        borderaxespad=0,
        fontsize=10,
    )
    for ax in axes.ravel():
        ax.grid(axis="y", color=RULE, lw=0.75)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors=GREY)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color(RULE)
    return f, axes.ravel()


def save(f, dest, name, note):
    f.text(0.048, 0.038, note, color=GREY, size=9.4)
    f.savefig(dest / (name + ".png"), dpi=165, metadata={"Software": "Matplotlib"})
    plt.close(f)


def history(folder, dest):
    f, axes = page(
        "Radial structure of the k11 electron-density wave",
        "NT 00194  /  first two radial cells  /  each path uses its own clock and initial amplitude",
    )
    for ax, (key, label) in zip(
        axes,
        [
            ("a_gain", "A  ·  Common radial slope"),
            ("b_gain", "B  ·  Opposite mixed slope"),
            ("odd_facing", "C  ·  Binormal slope on facing traces"),
            ("x0_pair", "D  ·  Inner cell’s share of pair power"),
        ],
        strict=True,
    ):
        ax.set_title(label, loc="left")
        for model, sub, color, marker, _ in PAIRS:
            samples = records(folder, "history", species="electron", model=model, sub=sub)
            if [int(v["tick"]) for v in samples] != list(range(11)):
                raise ValueError("incomplete history")
            x = np.array([float(v["time_us"]) for v in samples])
            y = np.array([float(v[key]) for v in samples])
            ax.plot(
                x,
                y,
                marker=marker,
                lw=2.2,
                markersize=4.8,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.6,
            )
        ax.set_xlim(7.965, 10.035)
        ax.set_xticks(np.arange(8, 10.01, 0.5))
        if "gain" in key:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:g}×"))
            ax.tick_params(which="minor", length=0)
        else:
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.set_ylim(-0.03, 1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_xlabel("Time (µs)")
    save(
        f,
        dest,
        "growth",
        "Facing traces: x0 right and x1 left. Pair power uses cell means. P starts from the earlier replay. No phase or time alignment.",
    )


def paired(ax, keys, labels, values, percent=False):
    xx = np.arange(len(keys))
    all_values = np.array(values)
    lo = min(0.0, all_values.min())
    hi = max(0.0, all_values.max())
    span = hi - lo or 1
    ax.axhline(0, color=GREY, lw=0.9)
    for offset, series, (_, _, color, _, _) in zip((-0.19, 0.19), values, PAIRS, strict=True):
        ax.bar(xx + offset, series, width=0.33, color=color)
        for x, v in zip(xx + offset, series, strict=True):
            label = (f"{v:+.1%}" if percent else f"{v:+.2f}") if abs(v) > 0.0005 else "≈0"
            ax.annotate(
                label,
                (x, v),
                xytext=(0, 4 if v >= 0 else -4),
                textcoords="offset points",
                ha="center",
                va="bottom" if v >= 0 else "top",
                size=7.8 if percent else 8.5,
                weight="bold",
                color=color,
            )
    ax.set_xticks(xx, labels)
    ax.set_ylim(lo - 0.19 * span, hi + 0.19 * span)
    ax.set_xlim(-0.58, len(keys) - 0.42)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))


def balance(folder, dest):
    f, axes = page(
        "What changes k11 density power?",
        "NT 00194  /  electrons  /  signed actions along separate trajectories, not a kinetic intervention",
    )
    keys = ("mean_speed", "background", "product", "jump")
    a = {
        row["term"]: float(row["k11"])
        for row in records(folder, "actions", species="electron", tick=0)
    }
    (b,) = records(folder, "projection", sub=2000, tick=0)
    axes[0].set_title("A  ·  First-face jump / power increase", loc="left")
    paired(
        axes[0],
        keys,
        ["Mean speed", "Background", "Product", "Net jump"],
        [[float(row[k]) for k in keys] for row in (a, b)],
        True,
    )
    keys = ("x", "y", "z")
    labels = ["Radial", "Binormal", "Parallel"]
    for ax, (key, label) in zip(
        axes[1:],
        [
            ("k11", "B  ·  Directions / power increase"),
            ("k11_start_us", "C  ·  Initial power rate per µs"),
            ("joint", "D  ·  Directions / joint slope increase"),
        ],
        strict=True,
    ):
        vals = []
        for model, sub, *_ in PAIRS:
            q = {
                v["term"]: float(v[key])
                for v in records(folder, "directions", species="electron", model=model, sub=sub)
            }
            vals.append([q[k] for k in keys])
        ax.set_title(label, loc="left")
        paired(ax, keys, labels, vals)
    save(
        f,
        dest,
        "balance",
        "A, B, D: 8–10 µs, units of each net increase. C: first accepted stage, units of starting power. Exact replay failed before observation.",
    )


def entry(folder, dest):
    f, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    f.subplots_adjust(top=0.735, bottom=0.242, left=0.074, right=0.972, wspace=0.21)
    f.text(0.048, 0.924, "Where the two slope growth rates differ at 8 µs", weight="bold", size=19)
    f.text(
        0.048,
        0.852,
        "Squared-amplitude rate per µs   /   first accepted RHS   /   intermediate bars add Gkeyll minus P contributions",
        size=11,
        color=GREY,
    )
    specs = [
        (
            "A",
            "A  ·  Common radial slope",
            ("central", "jump", "second"),
            ["First face\ncentral", "First face\njump", "Second\nface"],
        ),
        (
            "B",
            "B  ·  Opposite mixed slope",
            ("lower_end", "upper_end"),
            ["Lower\nend face", "Upper\nend face"],
        ),
    ]
    for ax, (key, title, parts, labels) in zip(axes, specs, strict=True):
        rows = {r["term"]: r for r in records(folder, "entry_rates", sub=2000, mode=key)}
        final = float(rows["rhs"]["g_us"])
        initial = float(rows["rhs"]["p_us"])
        diffs = [float(rows[k]["gap_us"]) for k in parts]
        diffs.append(final - initial - sum(diffs))
        vals = [initial, *diffs, final]
        levels = np.cumsum([initial, *diffs])
        bottom = [0, *levels[:-1], 0]
        N = len(vals)
        ax.grid(axis="y", color=RULE, lw=0.75)
        ax.set_axisbelow(True)
        ax.axhline(0, color=GREY, lw=0.9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=GREY)
        ax.set_title(title, loc="left")
        colors = [OCHRE, *["#498279" if v > 0 else "#97496e" for v in diffs], BLUE]
        ax.bar(np.arange(N), vals, width=0.68, bottom=bottom, color=colors)
        for k, y in enumerate(levels):
            ax.plot([k + 0.34, k + 0.66], [y, y], color=GREY, lw=1, ls=":")
        for k, (offset, v) in enumerate(zip(bottom, vals, strict=True)):
            ax.annotate(
                f"{v:+.2f}",
                (k, offset + v),
                xytext=(0, 5 if v > 0 else -5),
                textcoords="offset points",
                ha="center",
                va="bottom" if v > 0 else "top",
                size=10,
                weight="bold",
                color=colors[k],
            )
        ax.set_xticks(np.arange(N), ["Fluid P", *labels, "Other\nterms", "Gkeyll"], fontsize=9.4)
        ax.set_xlim(-0.58, N - 0.42)
        lo = min(0, min(levels))
        hi = max(0, max(levels))
        ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.15 * (hi - lo))
    f.text(
        0.048,
        0.080,
        "A: radial faces x0/x1 and x1/x2.   B: shifted connection between z0 and z15, not material walls.",
        size=10.4,
        weight="bold",
    )
    save(
        f,
        dest,
        "entry",
        "Post hoc accounting on separate paths, not a flux replacement. The two panels use different vertical scales. Exact replay failed.",
    )


def render(folder, dest):
    mpl.rcParams.update(
        {
            "text.color": INK,
            "font.size": 10,
            "axes.labelcolor": GREY,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlepad": 11,
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": True,
            "figure.facecolor": "white",
        }
    )
    dest.mkdir()
    history(folder, dest)
    balance(folder, dest)
    entry(folder, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    render(args.folder, args.dest)
