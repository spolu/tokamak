"""Matched-time radial distributions and power response. No simulation fields in outputs."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from . import atlas, comparison, profiles


def median_range(x):
    """Signed physical values, not nonnegative errors. Leave unknown values unbounded."""
    profiles.require(x.shape == (220, 34) and not np.isinf(x).any(), "Panel")
    known = np.isfinite(x)
    profiles.require(np.all(known.sum(0) > 110), "Unbounded radial median")
    return [np.median(np.where(known, x, v), axis=0) for v in (-np.inf, np.inf)]


def aggregate(cases):
    profiles.require(
        len(cases) == 220 and all(c["valid"] == 1000 for c in cases), "Require 220 complete rollouts"
    )
    rows = []
    for i, k in enumerate(profiles.METRICS):

        def matrix(view, i=i):
            return np.array(
                [[s[2][i][0] if s[2][i] else np.nan for s in c[view].values()] for c in cases]
            )

        ref = matrix("G")
        net = matrix("M")
        profiles.require(
            ref.shape == net.shape == (220, 34) and np.isfinite(ref).all(), "Reference support"
        )
        lower, upper = median_range(net)
        for j in range(34):
            rows.append(
                {
                    "metric": k,
                    "cell": j + 1,
                    "x_cm": round((j + 1.5) / 3 - 4, 6),
                    "gkeyll": np.median(ref[:, j]),
                    "model_lo": lower[j],
                    "model_hi": upper[j],
                    "model_runs": np.isfinite(net[:, j]).sum(),
                }
            )
    return rows


def power(cases):
    lookup = {(c["k"], c["d"], c["p"]): c for c in cases}
    shapes = sorted({(k, d) for k, d, _ in lookup if all((k, d, p) in lookup for p in profiles.POWERS)})
    profiles.require(len(lookup) == 220 and len(shapes) == 52, "Power roster")
    rows = []
    for i, k in enumerate(profiles.METRICS):
        for view, label in [("G", "Gkeyll"), ("M", "Deep XL MSE")]:
            x = np.array(
                [[lookup[a, d, p][view][12][2][i][0] for p in profiles.POWERS] for a, d in shapes]
            )
            profiles.require(x.shape == (52, 4) and np.isfinite(x).all(), "Separatrix coverage")
            rows.append(
                {
                    "metric": k,
                    "source": label,
                    "shapes": len(x),
                    "strictly_increasing": np.all(np.diff(x, axis=1) > 0, axis=1).sum(),
                    "median_5_minus_0.1": np.median(x[:, -1] - x[:, 0]),
                }
            )
    return rows


def draw(dest):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    with (dest / "radial.csv").open() as f:
        table = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.15, hspace=0.48, wspace=0.24)
    a, b = atlas.INK, "#c45b1a"
    fig.text(0.038, 0.935, "Shaping pilot   /   220 cold starts", fontsize=22, weight="bold", color=a)
    fig.text(
        0.038,
        0.887,
        "Median radial profiles at the outboard midplane   ·   Each pair uses the same 100 frames, ending at archive end or 2 ms, whichever comes first.",
        color=atlas.MUTED,
        fontsize=11,
    )
    for ax, (k, (name, unit, _)) in zip(axes.flat, profiles.METRICS.items(), strict=True):
        group = [r for r in table if r["metric"] == k]
        profiles.require([int(r["cell"]) for r in group] == list(profiles.RADII), "Radius order")
        x, y, lo, hi = [
            np.array([float(r[tag]) for r in group])
            for tag in ("x_cm", "gkeyll", "model_lo", "model_hi")
        ]
        ax.axvspan(0, 7.5, color="#eff5f8")
        ax.axvline(0, color="#638395", lw=1, ls="--")
        ax.set_xlim(x[0], x[-1])
        ax.set_xticks([-3, 0, 3, 6])
        ax.grid(axis="y", color="#d6e0e6", lw=0.6)
        ax.set_title(name, loc="left", color=a, weight="bold", size=12, pad=9)
        ax.set_title(unit, loc="right", color=atlas.MUTED, size=10, pad=9)
        if min(min(y), min(lo)) < 0:
            ax.axhline(0, lw=0.8, color="#7e94a5")
        ax.plot(x, y, color=a, lw=2.2)
        ax.fill_between(x, lo, hi, color=b, alpha=0.27)
        ax.plot(x, lo, color=b, lw=1.6)
        ax.plot(x, hi, color=b, lw=1.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=atlas.MUTED, pad=5)
    fig.legend(
        handles=[
            Line2D([], [], color=a, lw=2, label="Gkeyll"),
            Line2D([], [], color=b, lw=2, label="Deep XL MSE · median bounds"),
            Patch(facecolor="#e5eef5", label="Scrape-off layer"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.972),
        frameon=False,
        ncol=3,
        fontsize=10,
    )
    fig.text(0.52, 0.072, "Distance from separatrix (cm)", ha="center", color=a, fontsize=11)
    fig.text(
        0.038,
        0.021,
        "Orange bounds allow every missing model value to fall below or above all observed values. Not confidence intervals. Training runs only.  Source: Hoffmann et al. · TCV Miller scan.",
        fontsize=9,
        color=atlas.MUTED,
    )
    fig.savefig(dest / "radial.png", dpi=155)
    plt.close(fig)


def export(dest, **kwargs):
    profiles.guard(dest)
    if any(kwargs.values()):
        profiles.require(all(kwargs.values()), "Supply all five input paths")
        cases = comparison.join(**kwargs)
        dest.mkdir(parents=True, exist_ok=True)
        for name, rows in [("radial", aggregate(cases)), ("power", power(cases))]:
            with (dest / (name + ".csv")).open("x") as out:
                table = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
                table.writeheader()
                table.writerows(rows)
    draw(dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "index", "cuts", "geometry", "stats", "dest"):
        parser.add_argument("--" + k, type=Path, required=k == "dest")
    export(**vars(parser.parse_args()))
