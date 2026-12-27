"""Figures from E10-C8-D public summaries; no checkpoint or fields needed."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).parent
TEAL, RUST, PURPLE = "#007b7f", "#bc4e18", "#7050a0"
INK, GRAY, LINE = "#142e46", "#50677a", "#dae6eb"


def rows(name, **conditions):
    with (HERE / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in conditions.items())]


def axis(fig, rect):
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5, labelsize=10, colors=GRAY)
    return ax


def title(fig, name, note):
    fig.text(0.028, 0.944, name, size=18.5, weight="bold", color=INK)
    fig.text(0.028, 0.9, note, size=11, color=GRAY)


def label(fig, x, y, name, note):
    fig.text(x, y, name, size=12.4, weight="bold", color=INK)
    fig.text(x, y - 0.039, note, size=10, color=GRAY)


def save(fig, name, note):
    fig.text(0.028, 0.023, note, color=GRAY, size=9.7)
    fig.savefig(HERE / (name + ".png"), dpi=165, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def bars(fig, rect, data, keys, metric, step, places):
    ax = axis(fig, rect)
    a = np.array([100 * float(data[k][metric]) for k, _, _ in keys])
    y = np.arange(len(a))
    ax.barh(y, a, color=[c for _, _, c in keys], height=0.62)
    ax.set_ylim(len(y) - 0.45, -0.55)
    ax.set_yticks(y, [l for _, l, _ in keys])
    ax.set_xlim(0, max(a) * 1.25)
    ax.set_xticks(np.arange(0, max(a) * 1.1, step))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x", color=LINE)
    for i, x in enumerate(a):
        ax.text(x + 0.024 * max(a), i, f"{x:.{places}f}%", va="center", color=INK, size=9.7)


def effect():
    fig = plt.figure(figsize=(14, 9.1))
    title(
        fig,
        "Half the electron diamagnetic drift improves phase prediction",
        "E10-C8-D   /   B2.H11   /   Mean binormal flow   /   Median of 16 validation simulations   /   +2 µs",
    )
    label(
        fig,
        0.028,
        0.825,
        "A    Predicting the next rotation",
        "Phase loss reduction versus stationary phase · higher is better",
    )
    label(
        fig,
        0.526,
        0.825,
        "B    Restoring that rotation inside FAFT",
        "Electron density MSE increase vs intact FAFT · lower is better",
    )
    phase = {r["rule"]: r for r in rows("phase", region="all", us=2, field="pair")}
    score = {r["rule"]: r for r in rows("edits", field="elc_M0")}
    keys = [
        ("measured", "Measured E×B", GRAY),
        ("legacy", "1.25 × E×B", GRAY),
        ("gain", "Fitted speed", GRAY),
        ("regional", "Two regional speeds", GRAY),
        ("pressure", "Two-species fit", PURPLE),
        ("half", "E×B + ½ electron drift", TEAL),
    ]
    bars(fig, [0.178, 0.524, 0.295, 0.221], phase, keys, "gain", 20, 1)
    bars(fig, [0.676, 0.524, 0.293, 0.221], score, keys, "mse_change", 5, 2)
    label(
        fig,
        0.028,
        0.416,
        "C    The electron correction changes direction relative to E×B",
        "Signed cosine of the two displacement profiles · points show medians, lines span all runs",
    )
    ax = axis(fig, [0.079, 0.113, 0.392, 0.216])
    data = rows("radial")
    ax.axvspan(-0.5, 5.5, color="#e7f6f2")
    ax.axvline(5.5, color=GRAY, ls="--", lw=1)
    ax.axhline(0, color=GRAY, lw=0.9)
    for i, r in enumerate(data):
        c = TEAL if i < 6 else RUST
        ax.plot([i, i], [float(r["cosine_lo"]), float(r["cosine_hi"])], color=c, lw=1.5)
        ax.plot(i, float(r["cosine"]), "o", color=c, ms=5.5)
    ax.text(2.5, -0.83, "Closed", ha="center", color=TEAL, size=10.4, weight="bold")
    ax.text(12.5, 0.78, "Scrape-off layer", ha="center", color=RUST, size=10.4, weight="bold")
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlim(-0.5, 17.5)
    ax.set_xticks([0, 2, 4, 5, 6, 7, 8, 10, 12, 14, 16, 17])
    ax.grid(axis="y", color=LINE)
    ax.set_xlabel("Radial patch  ·  two cells each", size=10, color=GRAY)
    label(
        fig,
        0.54,
        0.416,
        "D    Two sides of the separatrix",
        "Phase loss reduction by region · same rule on both sides",
    )
    ax = axis(fig, [0.62, 0.113, 0.34, 0.216])
    ax.grid(axis="y", color=LINE)
    for j, key in enumerate(["measured", "legacy", "half"]):
        vals = [
            100 * float(rows("phase", field="pair", region=area, us=2, rule=key)[0]["gain"])
            for area in ("closed", "sol")
        ]
        at = np.array([0, 1.22]) + 0.29 * (j - 1)
        col = [GRAY, PURPLE, TEAL][j]
        ax.bar(at, vals, 0.25, color=col, label=["E×B", "1.25×", "+ ½ electron"][j])
        for k, val in zip(at, vals, strict=True):
            ax.text(k, val + 2.2, f"{val:.1f}", color=INK, ha="center", size=9.6)
    ax.set_xticks([0, 1.22], ["Closed", "Scrape-off layer"])
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.legend(loc="upper right", ncols=1, frameon=False, fontsize=9)
    save(
        fig,
        "drift",
        "The two-species fit was specified first. The half-electron rule was rounded from the eight training pilots before validation. Only the leading pair’s prior phase is edited.",
    )


def checks():
    fig = plt.figure(figsize=(14, 8.5))
    title(
        fig,
        "Does sampling alone create the pressure advantage?",
        "Same starting density and velocity profiles   /   Measured solver evolution versus a known pure E×B translation   /   16 simulations",
    )
    label(fig, 0.028, 0.815, "A    Real density", "Phase loss reduction versus stationary phase")
    label(
        fig,
        0.524,
        0.815,
        "B    Pure E×B control",
        "Apply the known shift at native resolution, then sample",
    )
    for j, source in enumerate(["real", "pure"]):
        ax = axis(fig, [0.077 + 0.49 * j, 0.507, 0.388, 0.227])
        ax.grid(axis="y", color=LINE)
        for i, key in enumerate(["measured", "half"]):
            x = np.arange(4) + (i - 0.5) * 0.352
            y = [
                100
                * float(
                    rows("resolution", region="all", rule=key, us=t, data=source + str(n))[0][
                        "gain"
                    ]
                )
                for t, n in [(2, 12), (2, 24), (4, 12), (4, 24)]
            ]
            ax.bar(x, y, 0.321, color=[GRAY, TEAL][i])
            for k, val in zip(x, y, strict=True):
                ax.text(k, val + 2, f"{val:.1f}", ha="center", size=9.5, color=INK)
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_xticks(
            range(4),
            ["+2 µs\n12 points", "+2 µs\n24 points", "+4 µs\n12 points", "+4 µs\n24 points"],
        )
    fig.text(
        0.028,
        0.405,
        "Gray: measured E×B      Green: E×B + ½ electron drift      Numbers of points refer to the periodic binormal direction.",
        size=10,
        color=GRAY,
    )
    label(
        fig,
        0.028,
        0.331,
        "C    A fixed spatial offset is competitive without pressure",
        "Additional control: +2 µs phase of the learned pair, 18 later histories per case. Every comparison retains the measured E×B profile.",
    )
    for i, (k, name, c) in enumerate(
        [
            ("constant", "One fitted offset", GRAY),
            ("radial", "18 radial offsets", GRAY),
            ("spatial", "144 spatial offsets", PURPLE),
            ("half", "½ electron drift", TEAL),
        ]
    ):
        r = rows("offsets", us=2, region="all", metric="phase", rule=k)[0]
        x = 0.028 + 0.245 * i
        fig.text(x, 0.168, f"{100 * float(r['skill']):.1f}%", weight="bold", color=c, size=20)
        fig.text(x, 0.119, name, size=11, color=INK)
    save(
        fig,
        "sampling",
        "The synthetic control tests sampling and interpolation, not convergence of the Gkeyll solver. A competitive fixed profile prevents a unique identification of electron physics.",
    )


if __name__ == "__main__":
    effect()
    checks()
