"""Native Gkeyll startup: plot only the aggregate first-step measurements."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def draw(path, dest):
    with (path / "first.csv").open() as f:
        rows = list(csv.DictReader(f))
    keyed = {(r["run"], r["field"], r["arm"]): r for r in rows if r["component"] == "mean"}
    cases = [(sid, field) for sid in ("00194", "00222") for field in ("ne", "ni")]
    groups = [["NT · electrons", "NT · ions"], ["PT · electrons", "PT · ions"]]
    y = np.array([3.2, 2.2, 1, 0])
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(left=0.18, right=0.97, top=0.72, bottom=0.24)
    fig.text(
        0.035,
        0.915,
        "The first density perturbation comes mostly from the periodic seam",
        weight="bold",
        fontsize=13.2,
    )
    fig.text(
        0.036,
        0.845,
        "Native Gkeyll  /  one step, 4.75–5.04 ns  /  identical starting fields within each geometry",
        color="#435566",
        fontsize=10,
    )

    def values(arm, key):
        return np.array([float(keyed[sid, field, arm][key]) for sid, field in cases])

    a, b = values("base", "rms"), values("seam", "rms")
    init = values("base", "initial_rms")
    np.testing.assert_array_equal(init, values("seam", "initial_rms"))
    ax.hlines(y, b, a, color="#aab9c5", lw=2, zorder=1)
    for x, label, c, marker in (
        (init, "Before update", "#778695", "|"),
        (b, "Centred endpoints", "#017972", "o"),
        (a, "Original endpoints", "#c75220", "o"),
    ):
        ax.scatter(x, y, c=c, s=70, label=label, marker=marker, zorder=3)
    for lo, hi, v in zip(b, a, y, strict=True):
        ax.text(
            np.sqrt(lo * hi),
            v + 0.12,
            f"{hi / lo:,.0f}×",
            ha="center",
            va="bottom",
            fontsize=10,
            weight="bold",
        )
    ax.set(
        xscale="log",
        xlim=(1.8e-16, 6e-11),
        ylim=(-0.45, 3.8),
        yticks=y,
        yticklabels=[label for group in groups for label in group],
    )
    ax.set_xlabel("Whole-domain density fluctuation RMS / reference density", labelpad=7)
    ax.grid(axis="x", lw=0.6, color="#d5dde3")
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.legend(loc="lower center", bbox_to_anchor=(0.43, 0.97), ncol=3, frameon=False, fontsize=9)
    fig.text(
        0.035,
        0.045,
        "NT / PT: negative / positive triangularity. Ion residuals approach float64 roundoff. No measurement of later growth.",
        fontsize=9,
        color="#435566",
    )
    fig.savefig(dest, dpi=160)


if __name__ == "__main__":
    root = Path(__file__).parent
    draw(root, root / "first.png")
