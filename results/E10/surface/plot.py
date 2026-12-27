"""E10 · figures from public, paired aggregates only."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
TEAL = "#007d72"
RUST = "#c45021"
BLUE = "#395fa3"
INK = "#142e43"
GRAY = "#486174"
LIGHT = "#dfe6ec"
X = (np.arange(1, 35) + 0.5 - 12) * 10 / 3


def select(name, **where):
    with (HERE / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in where.items())]


def col(rows, k):
    return np.array([float(r[k]) for r in rows])


def page(title, subtitle):
    fig = plt.figure(figsize=(13, 8))
    fig.text(0.028, 0.942, title, weight="bold", size=19, color=INK)
    fig.text(0.028, 0.898, subtitle, size=11, color=GRAY)
    return fig


def panel(fig, box, title, note):
    x, y, _, h = box
    fig.text(x, y + h + 0.064, title, size=13, color=INK, weight="bold")
    fig.text(x, y + h + 0.026, note, size=10, color=GRAY)
    ax = fig.add_axes(box)
    ax.spines[:].set_visible(False)
    ax.tick_params(pad=5, colors=GRAY, labelsize=9.6, length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LIGHT, lw=0.75)
    ax.axhline(0, color="#879aaa", lw=0.8)
    return ax


def legend(ax, **kw):
    ax.legend(
        frameon=False,
        fontsize=9.6,
        handlelength=1.65,
        columnspacing=1.25,
        handletextpad=0.45,
        labelcolor=INK,
        **kw,
    )


def save(fig, name):
    fig.savefig(HERE / (name + ".png"), dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def profile(rows, k):
    return np.array([col([r for r in rows if int(r["x"]) == x], k).mean() for x in range(1, 35)])


def shell_axis(ax):
    ax.axvspan(0, 77, color="#edf5f5", zorder=-5)
    ax.axvline(0, color=GRAY, lw=1, ls="--")
    ax.set(xlim=(-37, 77), xticks=[-30, -20, -10, 0, 10, 20, 30, 40, 50, 60, 70])
    ax.set_xlabel("Radial grid coordinate relative to the last closed surface (mm)")


def radial():
    fig = page(
        "The dominant scale of the triangularity difference changes near the separatrix",
        "Gkeyll   /   turbulent ion particle flux from E×B drift   /   Δ = negative minus positive triangularity at fixed elongation, |δ|, power and age",
    )
    rows = select("radial", window="overlap")
    ax = panel(
        fig,
        [0.078, 0.545, 0.89, 0.23],
        "A    The two bands exchange roles",
        "12 pairs with full fields   ·   mean difference in radial crossing rate, integrated around each shell   ·   each point is one radial cell",
    )
    shell_axis(ax)
    for key, label, color, marker in [
        ("mid_delta", "Modes 3–5", RUST, "s"),
        ("low_delta", "Modes 1–2", TEAL, "o"),
        ("G_delta", "All modes", INK, None),
    ]:
        ax.plot(
            X,
            profile(rows, key),
            color=color,
            lw=2.25 if marker else 1.55,
            ls="-" if marker else "--",
            marker=marker,
            ms=4.2,
            label=label,
        )
    ax.set_ylabel("Δ rate (10²⁰ ions/s)")
    ax.set(ylim=(-6, 44), yticks=[0, 10, 20, 30, 40])
    ax.text(-18, 37, "Closed field lines", color=GRAY, ha="center", size=10)
    ax.text(13, 37, "Open field lines", color=GRAY, ha="center", size=10)
    legend(ax, ncol=3, loc="upper right")
    ax = panel(
        fig,
        [0.078, 0.119, 0.4, 0.233],
        "B    The two |δ| = 0.60 groups stand out",
        "Modes 1–2 minus modes 3–5   ·   four powers per shape group",
    )
    shell_axis(ax)
    ax.set_xlabel("Radial grid coordinate relative to separatrix (mm)")
    ax.set_xticks([-30, -15, 0, 15, 30, 45, 60, 75])
    ax.set_ylabel("Difference in Δ rates (10²⁰ ions/s)")
    for k, d, c, ls in [(1.2, 0.15, GRAY, ":"), (1.7, 0.6, BLUE, "--"), (1.8, 0.6, TEAL, "-")]:
        q = [r for r in rows if float(r["kappa"]) == k]
        ax.plot(
            X,
            profile(q, "low_delta") - profile(q, "mid_delta"),
            color=c,
            lw=2,
            ls=ls,
            label=f"κ {k:.1f}   |δ| {d:.2f}",
        )
    ax.set_ylim(-75, 62)
    legend(ax, loc="lower right")
    ax = panel(
        fig,
        [0.57, 0.119, 0.398, 0.233],
        "C    Local check on 92 other pairs",
        "Rise in the fraction of flux carried by modes 1–2, edge to outer SOL",
    )
    t = select("local-radii", window="common", panel="new")

    def fraction(x, sign):
        group = sorted([r for r in t if int(r["x"]) == x], key=lambda r: r["nt"])
        return 100 * col(group, "low_" + sign) / col(group, "G_" + sign)

    pt, nt = [fraction(26, s) - fraction(5, s) for s in ("pt", "nt")]
    ax.fill_between([0, 75], [0, 75], 75, color="#edf5f5", zorder=-5)
    ax.plot([0, 75], [0, 75], color=GRAY, ls="--", lw=1)
    ax.scatter(
        pt,
        nt,
        s=29,
        color=np.where(nt > pt, TEAL, RUST),
        alpha=0.88,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.text(
        73,
        7,
        f"{sum(nt > pt)}/{len(pt)} larger rise at negative δ",
        ha="right",
        color=TEAL,
        weight="bold",
        size=9.6,
    )
    ax.set(xlim=(0, 75), ylim=(0, 75), xticks=range(0, 76, 15), yticks=range(0, 76, 15))
    ax.set_xlabel("Positive δ (percentage points)")
    ax.set_ylabel("Negative δ (percentage points)")
    fig.text(
        0.027,
        0.018,
        "A: the crossing moves by one cell with the derivative stencil. C: outboard midplane sample only, not a second surface measurement. SOL = scrape-off layer.",
        size=9.7,
        color=GRAY,
    )
    save(fig, "radial")


def mechanism():
    fig = page(
        "What changes the flux carried by modes 1–2?",
        "Negative minus positive triangularity   /   signed contributions to a mean difference, not causes or fractions of variance",
    )
    q = select("summary", by="all", panel="surface", window="overlap")
    ax = panel(
        fig,
        [0.087, 0.545, 0.397, 0.23],
        "A    One ring, 92 additional pairs",
        "First open cell at the outboard midplane   ·   original weights",
    )
    local = select("local", panel="new", window="common")
    factors = [("N", "Density"), ("V", "Velocity"), ("O", "Overlap"), ("A", "Phase")]
    for j, (k, c) in enumerate([(1, TEAL), (2, BLUE)]):
        vals = [col(local, f"k{k}_" + key).mean() for key, _ in factors]
        bars = ax.bar(np.arange(4) + (j - 0.5) * 0.37, vals, width=0.34, color=c, label=f"Mode {k}")
        ax.bar_label(bars, fmt="%.2f", fontsize=8.5, color=GRAY, padding=2)
    ax.set(xticks=range(4), xticklabels=[f[1] for f in factors], ylim=(-0.06, 0.36))
    ax.set_ylabel("Δ flux density (10²⁰ m⁻² s⁻¹)")
    legend(ax, ncol=2, loc="upper left")
    ax = panel(
        fig,
        [0.572, 0.545, 0.397, 0.23],
        "B    Whole shells, 12 pairs",
        "Phase contributes most near the separatrix, velocity amplitude farther out",
    )
    factors.append(("measure", "Weight"))
    for j, (x, label, c) in enumerate(
        [(11, "Last closed", BLUE), (12, "First open", TEAL), (26, "Outer SOL", RUST)]
    ):
        (r,) = [r for r in q if int(r["x"]) == x]
        ax.bar(
            np.arange(5) + (j - 1) * 0.26,
            [float(r[k]) for k, _ in factors],
            width=0.245,
            color=c,
            label=label,
        )
    ax.set(
        xticks=range(5),
        xticklabels=[f[1] for f in factors],
        ylim=(-1.5, 10.8),
        yticks=[0, 2, 4, 6, 8, 10],
    )
    ax.set_ylabel("Δ rate (10²⁰ ions/s)")
    legend(ax, ncol=3, loc="upper left")
    ax = panel(
        fig,
        [0.087, 0.121, 0.397, 0.246],
        "C    Looking around the first open shell",
        "Mean contribution of each angular cell to the integrated difference",
    )
    ang = select("angles", x=12)
    deg = np.arange(16) * 22.5 - 168.75
    for k, label, c, m in [("low", "Modes 1–2", TEAL, "o"), ("mid", "Modes 3–5", RUST, "s")]:
        ax.plot(
            deg,
            [col([r for r in ang if int(r["z"]) == i], k).mean() for i in range(16)],
            marker=m,
            color=c,
            lw=2,
            label=label,
            ms=4.5,
        )
    ax.set(xlim=(-180, 180), ylim=(-2, 6.65), xticks=[-180, -90, 0, 90, 180])
    ax.set_ylabel("Δ rate (10²⁰ ions/s)")
    ax.set_xlabel("Poloidal coordinate z (degrees); outboard midplane at 0°")
    legend(ax, ncol=2, loc="upper center")
    ax = panel(
        fig,
        [0.572, 0.121, 0.397, 0.246],
        "D    Which side contributes more?",
        "All modes   ·   dividing by simulation angle or physical major radius",
    )
    t = select("halves", window="overlap", x=12)
    for j, (key, label, c) in enumerate([("in", "Inner", BLUE), ("out", "Outer", TEAL)]):
        vals = [
            col([r for r in t if r["division"] == way], "G_" + key).mean()
            for way in ("coordinate", "radius")
        ]
        bars = ax.bar(np.arange(2) + (j - 0.5) * 0.31, vals, width=0.29, color=c, label=label)
        ax.bar_label(bars, fmt="%+.1f", padding=3, fontsize=10, color=INK)
    ax.set(
        xticks=[0, 1],
        xticklabels=["Split at z = ±90°", "Split at mid-radius"],
        ylim=(-12, 45),
        yticks=[-10, 0, 10, 20, 30, 40],
    )
    ax.set_ylabel("Δ rate (10²⁰ ions/s)")
    legend(ax, ncol=2, loc="upper left")
    fig.text(
        0.027,
        0.017,
        "Overlap: coincidence of large fluctuations in time. Phase: amplitude-weighted mean cosine. Weight: shell integration measure. Both partitions in D sum to the same rate.",
        size=9.6,
        color=GRAY,
    )
    save(fig, "mechanism")


if __name__ == "__main__":
    plt.rcParams.update({"axes.labelcolor": GRAY, "axes.labelsize": 10})
    radial()
    mechanism()
