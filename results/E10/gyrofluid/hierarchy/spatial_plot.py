"""Render spatial field diagnostics, keeping finite-volume, Q1 and axial controls distinct."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK = "#142e44"
MUTED = "#506779"
NY24 = "#227da1"
NY48 = "#9e4817"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def comparison(base):
    loads = rows(base / "load.csv") + rows(base / "refined.csv")
    extra = rows(base / "parallel.csv")
    keys = sorted(
        {(int(v["frame"]) == 8, int(v["ny"]), v["run"], int(v["frame"]), int(v["k"])) for v in loads}
    )
    if len(keys) != 8 or len(loads) != 56 or len(extra) != 64:
        raise ValueError("coverage changed")
    result = []
    labels = []
    for _, ny, s, frame, k in keys:

        def group(table, field, ny=ny, s=s, frame=frame, k=k):
            return {
                v[field]: float(v["relative_l2"])
                for v in table
                if (int(v["ny"]), v["run"], int(v["frame"]), int(v["k"])) == (ny, s, frame, k)
            }

        a, b = group(loads, "rule"), group(extra, "control")
        np.testing.assert_allclose(a["measured_plane"], b["shared"], rtol=2.0e-8)
        result.append([a["fv"], a["mean"], a["measured_y"], a["measured_plane"], b["all8"]])
        labels.append(f"{'NT' if s == '00194' else 'PT'}    {ny} cells    k{k}    {2 * frame} µs")
    return labels, np.array(result)


def panel(base, out):
    labels, a = comparison(base)
    cmap = LinearSegmentedColormap.from_list(
        "errors",
        [
            (0, "#07504c"),
            (0.056, "#177564"),
            (0.12, "#d4f1e7"),
            (0.35, "#fff4df"),
            (0.62, "#f9c491"),
            (1, "#a54128"),
        ],
    )
    fig, ax = plt.subplots(figsize=(11.2, 6.65))
    fig.subplots_adjust(left=0.282, right=0.975, bottom=0.158, top=0.712)
    fig.text(
        0.028,
        0.933,
        "Spatial charge detail recovers the short-wave electric field",
        weight="bold",
        size=17,
    )
    fig.text(
        0.028,
        0.872,
        "Relative error in the binormal potential gradient at each indicated mode. Lower is better.",
        size=11.6,
    )
    heads = [
        "Fluid solve\nmean",
        "Bilinear\nmean",
        "Bilinear\nmean + y",
        "Bilinear\n1, x, y, xy",
        "Axial solve\n8 spatial terms",
    ]
    for i, label in enumerate(heads):
        ax.text(i, -0.78, label, ha="center", va="bottom", fontsize=11.5, weight="bold")
    for j in range(len(labels)):
        y = j + 0.55 * (j >= 4)
        ax.text(-0.625, y, labels[j], ha="right", va="center", size=11)
        for i, v in enumerate(a[j]):
            # Unclipped scale, maximum is the worst displayed error.
            tint = cmap(v / a.max())
            ax.add_patch(plt.Rectangle((i - 0.49, y - 0.476), 0.98, 0.952, color=tint, linewidth=0))
            ax.text(
                i,
                y,
                f"{100 * v:.1f}%",
                ha="center",
                va="center",
                weight="bold" if i >= 3 else "normal",
                size=12.4,
                color="white" if v / a.max() < 0.06 or v / a.max() > 0.91 else INK,
            )
    for y, t in ((1.5, "Early"), (6.05, "16 µs")):
        ax.text(
            -2.41,
            y,
            t,
            rotation=90,
            ha="center",
            va="center",
            color=MUTED,
            weight="bold",
            fontsize=10.4,
        )
    ax.axhline(3.77, xmin=0, xmax=1, color="#aab9c5", lw=0.9)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(8.05, -0.5)
    ax.axis("off")
    fig.text(
        0.028,
        0.086,
        "First four columns: same parallel projection. Last column: consistent parallel projection and a post-solve twist.",
        size=10.1,
        color=MUTED,
    )
    fig.text(
        0.028,
        0.04,
        "Native density coefficients supplied at one instant. No measured potential input. No time evolution.",
        size=10.1,
        color=MUTED,
    )
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)


def transfer(base, out):
    table = rows(base / "derivative.csv")
    fig, ax = plt.subplots(figsize=(9.6, 4.95))
    fig.subplots_adjust(left=0.103, right=0.959, bottom=0.24, top=0.77)
    fig.text(
        0.032, 0.917, "Centred differences lose the near-grid-scale gradient", weight="bold", size=17
    )
    fig.text(
        0.032,
        0.843,
        "Input: the correct potential cell means. Reference: the native within-cell y slope.",
        size=11.4,
    )
    x = np.linspace(0, 0.499, 600)
    ax.plot(x, np.cos(np.pi * x) ** 2, color=INK, lw=2.3, label="Continuous linear field", zorder=1)
    for n, color, marker, size in ((24, NY24, "o", 68), (48, NY48, "D", 90)):
        part = [
            v for v in table if v["field"] == "phi" and int(v["ny"]) == n and v["rule"] == "centered"
        ]
        ax.scatter(
            [int(v["k"]) / n for v in part],
            [float(v["ratio"]) for v in part],
            marker=marker,
            s=size,
            color=color if n == 24 else "none",
            lw=1.8,
            edgecolor=color,
            zorder=3,
            label=f"{n} cells",
        )
    ax.annotate(
        "k7 / 24  ·  37%",
        (0.292, 0.372),
        (0.165, 0.23),
        arrowprops={"arrowstyle": "-", "color": MUTED},
        fontsize=11.5,
    )
    ax.annotate(
        "k11 / 24 and k22 / 48  ·  1.7%",
        (11 / 24, 0.017),
        (0.265, 0.54),
        arrowprops={"arrowstyle": "-", "color": MUTED},
        fontsize=11.5,
    )
    ax.set_xlabel("Mode number  /  number of binormal cells", labelpad=7)
    ax.set_xlim(0, 0.5)
    ax.set_xticks(np.arange(6) / 10)
    ax.set_ylim(-0.045, 1.04)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, 0))
    ax.set_ylabel("Gradient amplitude retained", labelpad=7)
    ax.grid(axis="y", color="#dfebef", lw=0.8)
    ax.legend(loc="upper right", ncol=1, frameon=False, fontsize=10)
    fig.text(
        0.032,
        0.045,
        "The reference curve is cos²(πk/N) below Nyquist. Repeated checks at the same k/N overlap.",
        size=10.4,
        color=MUTED,
    )
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)


def draw(base, out):
    mpl.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b3c2ca",
        }
    )
    panel(base, out / "spatial.png")
    transfer(base, out / "derivative.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    draw(Path(__file__).parent, p.parse_args().out)
