# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2", "numpy==2.5.5"]
# ///
"""Rebuild the power response figure and contrasts from public aggregates only."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
STEPS = (0, 1, 2, 3, 25, 100, 350, 450)
CASES = ("00046", "00050", "00226", "00254")
POWERS = (0.1, 0.5, 1, 5)
INK, SUB, RULE = "#142e4a", "#405c72", "#d8e4ea"
STYLE = {
    "gkeyll": ("Gkeyll", INK, "o", "-"),
    "mse": ("XXL MSE", "#657894", "s", "--"),
    "relative": ("XXL relative L2", "#ab3469", "^", ":"),
    "deep": ("Deep XXL", "#c0490d", "D", "-"),
}


def read(name):
    with (HERE / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def panel():
    fields = ("dK_i", "dK_e", "dK_inner3_i", "dK_inner3_e", "rms_vs_1MW")
    values = {}
    for name in STYLE:
        rows = read(name)
        starts = (0,) if name == "gkeyll" else STEPS
        by = {(r["run"], int(r.get("origin", 0)), float(r["power_MW"])): r for r in rows}
        if (
            len(rows) != len(by)
            or len(by) != len(CASES) * len(starts) * 4
            or any(r.get("model", name) != name for r in rows)
        ):
            raise ValueError("Wrong power or time panel")
        x = np.array(
            [[[[float(by[s, t, p][f]) for f in fields] for p in POWERS] for t in starts] for s in CASES]
        )
        if not np.isfinite(x).all() or x[:, :, 2, -1].any():
            raise ValueError("Bad measurements or baseline")
        values[name] = x
    return values


def contrasts(values):
    for key, v in values.items():
        for t, x in zip(STEPS, v.transpose(1, 0, 2, 3), strict=False):
            for i, j in ((0, 1), (0, 2), (2, 3), (0, 3)):
                delta = x[:, j, :4] - x[:, i, :4]
                yield {
                    "model": key,
                    "origin_us": 2 * t,
                    "low_MW": POWERS[i],
                    "high_MW": POWERS[j],
                    "ion_J": delta[:, 0].mean(),
                    "elc_J": delta[:, 1].mean(),
                    "ion_inner3_J": delta[:, 2].mean(),
                    "elc_inner3_J": delta[:, 3].mean(),
                    "min_ion_J": delta[:, 0].min(),
                    "max_ion_J": delta[:, 0].max(),
                    "ion_positive": int((delta[:, 0] > 0).sum()),
                }


def style(ax, title, ylabel):
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RULE)
    ax.grid(axis="y", color=RULE, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5, labelsize=10, colors=SUB)
    ax.set_title(title, loc="left", size=12.3, weight="bold", pad=11, color=INK)
    ax.set_ylabel(ylabel, color=SUB)


def render(dest):
    v = panel()
    dest.mkdir(exist_ok=True, parents=True)
    data = list(contrasts(v))
    with (dest / "contrasts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    for row in data:
        if row["origin_us"] == 0:
            print(
                row["model"],
                row["low_MW"],
                row["high_MW"],
                np.round([row["ion_J"], row["elc_J"], row["ion_inner3_J"]], 4),
            )
    mpl.rcParams.update({"text.color": INK, "font.size": 11})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    fig.subplots_adjust(left=0.095, right=0.953, top=0.712, bottom=0.18, wspace=0.235, hspace=0.57)
    fig.text(
        0.044,
        0.952,
        "DEEP XXL    /    FIXED-HISTORY POWER SWEEP",
        color=STYLE["deep"][1],
        weight="bold",
        size=10.6,
    )
    fig.text(
        0.955,
        0.952,
        "GKEYLL    /    FOUR VALIDATION SHAPES",
        color=SUB,
        size=10,
        weight="bold",
        ha="right",
    )
    fig.text(
        0.042,
        0.894,
        "The heating response is already wrong on the first step",
        size=22.5,
        weight="bold",
    )
    fig.text(
        0.044,
        0.85,
        "With geometry and history fixed, Deep XXL captures 16% of the 0.1 → 1 MW ion response but 175% of the 1 → 5 MW response. No feedback.",
        size=12.3,
        color=SUB,
    )
    for j, species in enumerate(("Ion", "Electron")):
        ax = axes[0, j]
        style(
            ax, species + " kinetic energy    /    frame zero → 2 µs", "Change from initial state (J)"
        )
        ax.axhline(0, color=SUB, lw=0.85)
        for k, (name, col, m, ls) in STYLE.items():
            a = v[k][:, 0, :, j]
            y = a.mean(0)
            ax.plot(range(4), y, marker=m, color=col, lw=2.3, ms=6.5, ls=ls, label=name)
        ax.set(xticks=range(4), xticklabels=[f"{p:g} MW" for p in POWERS])
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.796),
        ncols=4,
        frameon=False,
        handlelength=3,
    )
    for j, (lo, hi) in enumerate(((0, 2), (2, 3))):
        ax = axes[1, j]
        style(
            ax,
            f"Ion response    /    {POWERS[hi]:g} minus {POWERS[lo]:g} MW",
            "Difference in one-step change (J)",
        )
        ax.axhline(0, color=SUB, lw=0.9)
        for k, (name, col, m, ls) in STYLE.items():
            a = v[k][:, :, hi, 0] - v[k][:, :, lo, 0]
            y = a.mean(0)
            ax.plot(np.arange(len(y)), y, marker=m, color=col, lw=2.1, ms=6.5, ls=ls)
            if k == "gkeyll":
                ax.annotate(
                    f"Gkeyll  {y[0]:.3f} J",
                    (0, y[0]),
                    xytext=(12, -4) if j == 0 else (66, 12),
                    arrowprops=None if j == 0 else {"arrowstyle": "-", "color": INK, "lw": 0.9},
                    textcoords="offset points",
                    color=INK,
                    fontsize=10,
                    zorder=5,
                    bbox={"fc": "white", "ec": "none", "alpha": 0.93, "pad": 1},
                )
        ax.set(
            xticks=range(8),
            xticklabels=[str(n * 2) for n in STEPS],
            xlabel="History ends at (µs)   ·   separate one-step probes",
            xlim=(-0.28, 7.23),
        )
        ax.margins(y=0.16)
    fig.text(
        0.044,
        0.065,
        "Means over four shapes. Energy uses the two second moments and cell volumes in the simulated sector. This is not a measurement of injected power.",
        color=INK,
        size=10.6,
    )
    fig.text(
        0.044,
        0.031,
        "Axes use equally spaced categories. Gkeyll has matched model inputs only at frame zero. Later probes use observed 1 MW histories, not paired solver targets.",
        color=SUB,
        size=10.4,
    )
    fig.savefig(dest / "response.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=HERE)
    render(parser.parse_args().dest)
