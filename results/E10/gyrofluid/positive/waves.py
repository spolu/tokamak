"""Physical content of the endpoint mode, not the largest gain in isolation."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK = "#193147"
COLORS = {"ref": INK, 4: "#006A80", 6: "#AD4B18"}
CASES = (("00194", 24, 4), ("00194", 48, 4), ("00222", 24, 6), ("00222", 48, 6), ("00222", 48, 5))


def rows(src, name):
    with (src / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def case(r):
    return r["run"], int(r["ny"]), int(r["frame"])


def waves(src, dest):
    attempts = rows(src, "spectrum")
    summary = rows(src, "sectors")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#98A4AE",
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 9), layout=None)
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.11, top=0.81, hspace=0.6, wspace=0.2)
    fig.text(
        0.05, 0.957, "Which binormal waves carry the density fluctuations?", size=18, weight="bold"
    )
    fig.text(
        0.05,
        0.914,
        "Measured radial slopes  ·  2 µs  ·  finer time step  ·  Nyquist counted once",
        size=12,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=color,
                lw=2,
                marker="o",
                label="Gkeyll" if t == "ref" else f"{t} moments",
            )
            for t, color in COLORS.items()
        ]
        + [Line2D([], [], ls=":", lw=2, color=INK, label="Flagged trajectory")],
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.042, 0.897),
        ncol=4,
        handlelength=2.2,
        columnspacing=1.5,
        fontsize=11,
    )
    for i, config in enumerate(CASES):
        ax = axes.flat[i]
        sid, ny, tag = config
        title = f"{'NT' if sid == '00194' else 'PT'}  ·  Ny {ny}  ·  frames {tag} → {tag + 1}"
        ax.set_title(title, loc="left", size=11, weight="bold", pad=8)
        ax.set_xlim(0.5, ny // 2 + 0.5)
        ax.set_xticks([1, 3, 5, 7, 9, 11, 12] if ny == 24 else [1, 4, 7, 11, 14, 18, 22, 24])
        top = 100 if ny == 24 else (50 if tag == 6 else 25)
        ax.set_ylim(-0.03 * top, 1.04 * top)
        ax.set_yticks(np.arange(0, top + 1, 25 if ny == 24 else (10 if top == 50 else 5)))
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#DDE4EB", zorder=0)
        ax.set_axisbelow(True)
        if i % 2 == 0:
            ax.set_ylabel("Power share (%)")

        def target(r, config=config):
            return case(r) == config and r["steps"] == "2000" and r["arm"] == "radial"

        subset = [r for r in attempts if target(r)]
        if not subset:
            ax.text(0.5, 0.5, "No endpoint", ha="center", transform=ax.transAxes)
            continue
        curves = []
        for d in (4, 6):
            bins = sorted([r for r in subset if int(r["moments"]) == d], key=lambda r: int(r["k"]))
            if not bins:
                continue
            assert len(bins) == ny // 2
            if not curves:
                curves.append(("ref", bins, "ref_share", 1))
            curves.append((d, bins, "model_share", int(bins[0]["screen_pass"])))
        for key, bins, col, ok in curves:
            ax.plot(
                [int(r["k"]) for r in bins],
                [100 * float(r[col]) for r in bins],
                ls="-" if ok else ":",
                color=COLORS[key],
                marker="o",
                ms=4 if key == "ref" else 3,
                lw=1.8,
                zorder=3 if key == "ref" else 2,
                markerfacecolor="white" if key == "ref" else COLORS[key],
            )
    ax = axes.flat[5]
    ax.axis("off")
    ax.text(0.01, 0.98, "Spectrum overlap with Gkeyll", size=11, weight="bold", va="top")
    ax.text(0.67, 0.78, "Four", size=10, weight="bold", ha="right", color=COLORS[4])
    ax.text(0.92, 0.78, "Six", size=10, weight="bold", ha="right", color=COLORS[6])
    for i, config in enumerate(CASES):
        sid, ny, tag = config
        y = 0.62 - 0.15 * i
        ax.text(
            0.01,
            y,
            f"{'NT' if sid == '00194' else 'PT'}  ·  Ny {ny}  ·  {tag} → {tag + 1}",
            size=10,
        )
        for d, x in [(4, 0.67), (6, 0.92)]:
            group = [
                r
                for r in summary
                if case(r) == config
                and r["arm"] == "radial"
                and r["steps"] == "2000"
                and int(r["moments"]) == d
            ]
            val = "—"
            if group:
                (r,) = group
                val = f"{float(r['model_overlap']):.1%}" + (" *" if r["screen_pass"] == "0" else "")
            ax.text(x, y, val, ha="right", color=COLORS[d], weight="bold")
    fig.text(
        0.053,
        0.039,
        "Horizontal axis: mode k. Vertical scales differ. Overlap sums the smaller share at each k. * Flagged.",
        size=10,
    )
    fig.savefig(dest / "waves.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    waves(*map(Path, sys.argv[1:]))
