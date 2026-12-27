"""Draw the independent-panel crossover and its controls using aggregate CSVs only."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
TEAL = "#007969"
RUST = "#c45221"
BLUE = "#405fa3"
INK = "#142d43"
GRAY = "#486174"
LIGHT = "#dde6ed"
VIOLET = "#895194"
COLORS = (GRAY, BLUE, VIOLET, TEAL)
X = (np.arange(1, 35) + 0.5 - 12) * 10 / 3


def load(root, name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def select(rows, **filters):
    return [r for r in rows if all(r[k] == str(v) for k, v in filters.items())]


def col(rows, k):
    return np.array([float(r[k]) for r in rows])


def profile(means, window="common", cohort="new104", units="rate"):
    rows = sorted(
        select(means, cohort=cohort, window=window, units=units), key=lambda r: int(r["x"])
    )
    np.testing.assert_array_equal(col(rows, "x"), np.arange(1, 35))
    return rows


def page(title, subtitle):
    fig = plt.figure(figsize=(13.25, 8.35))
    fig.text(0.028, 0.944, title, size=19, weight="bold", color=INK)
    fig.text(0.028, 0.899, subtitle, size=11, color=GRAY)
    return fig


def panel(fig, box, title, note):
    x, y, _, h = box
    fig.text(x, y + h + 0.063, title, size=13, color=INK, weight="bold")
    fig.text(x, y + h + 0.025, note, size=10, color=GRAY)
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
        fontsize=9.4,
        handlelength=1.6,
        columnspacing=1.1,
        handletextpad=0.45,
        labelcolor=INK,
        **kw,
    )


def save(fig, root, name, caption):
    fig.text(0.028, 0.019, caption, size=9.55, color=GRAY)
    fig.savefig(root / (name + ".png"), dpi=160, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def shells(ax, *, wide=True):
    ax.axvspan(0, 77, color="#edf5f5", zorder=-5)
    ax.axvline(0, color=GRAY, lw=1, ls="--")
    ax.set(xlim=(-37, 77), xticks=np.arange(-30, 76, 10 if wide else 15))
    ax.set_xlabel("Radial grid coordinate relative to the separatrix (mm)")


def primary(root):
    means = load(root, "means")
    main = profile(means)
    fig = page(
        "The triangularity contrast changes scale near the separatrix",
        "Gkeyll   /   104 additional pairs   /   Δ = negative minus positive triangularity at fixed elongation, |δ|, power and simulation age",
    )
    ax = panel(
        fig,
        [0.078, 0.545, 0.89, 0.23],
        "A    Turbulent ion transport around each shell",
        "Mean change in outward E×B crossing rate   ·   34 interior radial cells   ·   16 poloidal positions   ·   400 µs per simulation",
    )
    shells(ax)
    for key, label, color, marker in [
        ("mid", "Modes 3–5", RUST, "s"),
        ("low", "Modes 1–2", TEAL, "o"),
        ("G", "All modes", INK, None),
    ]:
        ax.plot(
            X,
            col(main, key),
            color=color,
            lw=2.3 if marker else 1.65,
            ls="-" if marker else "--",
            marker=marker,
            ms=4.2,
            label=label,
        )
    ax.set_ylabel("Δ rate (10²⁰ ions/s)")
    low, high = ax.get_ylim()
    ax.set_ylim(low - 0.03 * (high - low), high + 0.26 * (high - low))
    ax.text(
        0.157, 0.902, "Closed field lines", color=GRAY, ha="center", size=10, transform=ax.transAxes
    )
    ax.text(
        0.46, 0.902, "Open field lines", color=GRAY, ha="center", size=10, transform=ax.transAxes
    )
    legend(ax, ncol=3, loc="upper right")
    rows = [r for r in select(load(root, "pairs"), units="rate") if r["panel"] != "pilot"]
    if len(rows) != 104:
        raise ValueError("Primary cohort changed")
    x, y = col(rows, "closed"), col(rows, "open")
    ax = panel(
        fig,
        [0.078, 0.12, 0.394, 0.23],
        "B    Which pairs show the regional crossover?",
        f"{sum((x < 0) & (y > 0))}/104 in shaded quadrant   ·   {sum(y > x)}/104 above equality",
    )
    ax.axvline(0, color=GRAY, lw=0.85)
    xx = (min(x.min(), 0) - 2, max(x.max(), 0) + 2)
    yy = (min(y.min(), 0) - 2, max(y.max(), 0) + 2)
    ax.fill_between([xx[0], 0], 0, yy[1], color="#e0f3ed", zorder=-4)
    ax.plot(xx, xx, ls="--", color=GRAY, lw=0.85)
    for d, c in zip((0.15, 0.30, 0.45, 0.60), COLORS, strict=True):
        use = col(rows, "abs_delta") == d
        ax.scatter(
            x[use],
            y[use],
            s=30,
            color=c,
            alpha=0.86,
            edgecolor="white",
            linewidth=0.5,
            label=f"{d:.2f}",
        )
    ax.set(
        xlim=xx,
        ylim=yy,
        xlabel="Closed region: Δ1–2 minus Δ3–5",
        ylabel="Open region: Δ1–2 minus Δ3–5",
    )
    legend(ax, ncol=1, loc="upper right", title="|δ|", title_fontsize=9, labelspacing=0.25)
    ax = panel(
        fig,
        [0.565, 0.12, 0.40, 0.23],
        "C    The same switch in both panels",
        "Above zero: larger difference in modes 1–2. Below: in modes 3–5.",
    )
    shells(ax, wide=False)
    for cohort, window, label, c, ls in [
        ("pilot12", "overlap", "Original 12, pilot ages", GRAY, ":"),
        ("pilot12", "common", "Original 12, 400 µs", BLUE, "--"),
        ("new104", "common", "Additional 104", INK, "-"),
    ]:
        ax.plot(X, col(profile(means, window, cohort), "D"), color=c, ls=ls, lw=2, label=label)
    ax.set_ylabel("Difference in Δ rates (10²⁰ ions/s)")
    legend(ax, loc="lower right")
    save(
        fig,
        root,
        "crossover",
        "B: each point averages the difference across 11 closed and 23 open cells, in 10²⁰ ions/s. These are signed differences in transport, not turbulence intensity or total power loss.",
    )


def checks(root):
    means = load(root, "means")
    fig = page(
        "How robust is the change of scale?",
        "104 additional pairs   /   modes 1–2 minus modes 3–5 in the NT − PT difference   /   positive values favor the longer scales",
    )
    ax = panel(
        fig,
        [0.081, 0.54, 0.39, 0.235],
        "A    Same profiles, different controls",
        "Cell centers around the last closed surface   ·   3.33 mm spacing",
    )
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    for win, lab, c, style in [
        ("early", "First 200 µs", RUST, ":"),
        ("late", "Last 200 µs", BLUE, "--"),
        ("spectral", "Spectral y derivative", VIOLET, "-."),
        ("common", "Primary", INK, "-"),
    ]:
        ax.plot(
            X[6:18],
            col(profile(means, win), "D")[6:18],
            color=c,
            ls=style,
            lw=2,
            label=lab,
            marker="o" if win == "common" else None,
            ms=4,
        )
    ax.set_xlabel("Radial coordinate relative to separatrix (mm)")
    ax.set_ylabel("Difference in Δ rates (10²⁰ ions/s)")
    legend(ax, loc="upper left")
    ax = panel(
        fig,
        [0.565, 0.54, 0.40, 0.235],
        "B    Dependence on shaping strength",
        "Each line averages over the available elongations and powers",
    )
    shells(ax, wide=False)
    q = [r for r in select(load(root, "profiles"), window="common") if r["panel"] != "pilot"]
    for d, c in zip((0.15, 0.30, 0.45, 0.60), COLORS, strict=True):
        subset = [r for r in q if float(r["abs_delta"]) == d]
        v = (
            col(subset, "low_nt")
            - col(subset, "low_pt")
            - col(subset, "mid_nt")
            + col(subset, "mid_pt")
        )
        a = col(subset, "x")
        ax.plot(X, [v[a == x].mean() for x in range(1, 35)], lw=1.95, color=c, label=f"|δ| {d:.2f}")
    ax.set_ylabel("Difference in Δ rates (10²⁰ ions/s)")
    legend(ax, loc="lower right", ncol=2)
    ax = panel(
        fig,
        [0.081, 0.12, 0.39, 0.23],
        "C    Fraction of flux in modes 1–2",
        "Mean per-run share of the turbulent ion channel at four radii",
    )
    for j, (sign, label, c) in enumerate([("nt", "Negative δ", TEAL), ("pt", "Positive δ", RUST)]):
        vals = []
        for x in (5, 11, 12, 26):
            at = select(q, x=x)
            if not np.all(col(at, "G_" + sign) > 0):
                raise ValueError("Incomplete fractional support")
            vals.append(100 * np.mean(col(at, "low_" + sign) / col(at, "G_" + sign)))
        bars = ax.bar(np.arange(4) + (j - 0.5) * 0.37, vals, width=0.34, color=c, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9, color=INK)
    ax.set(
        xticks=range(4),
        xticklabels=["Edge", "Last closed", "First open", "Outer SOL"],
        ylabel="Share (%)",
    )
    ax.set_ylim(0, ax.get_ylim()[1] * 1.17)
    legend(ax, ncol=2, loc="upper left")
    ax = panel(
        fig,
        [0.565, 0.12, 0.40, 0.23],
        "D    What contributes to the low-band change?",
        "Exact split of Δ modes 1–2   ·   signed contributions, not causes",
    )
    f = select(load(root, "accounting"), cohort="new104")
    for j, (x, label, c) in enumerate(
        [(11, "Last closed", BLUE), (12, "First open", TEAL), (26, "Outer SOL", RUST)]
    ):
        (r,) = select(f, x=x)
        ax.bar(
            np.arange(5) + (j - 1) * 0.26,
            [float(r[k]) for k in ("N", "V", "O", "A", "measure")],
            width=0.244,
            color=c,
            label=label,
        )
    ax.set(
        xticks=range(5),
        xticklabels=["Density", "Velocity", "Overlap", "Phase", "Weight"],
        ylabel="Δ rate (10²⁰ ions/s)",
    )
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.07 * (hi - lo), hi + 0.19 * (hi - lo))
    legend(ax, ncol=3, loc="upper left")
    save(
        fig,
        root,
        "checks",
        "SOL = scrape-off layer. Overlap measures whether large amplitudes coincide; phase measures density–velocity alignment weighted by amplitudes. Weight is the shell integration factor.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, nargs="?", default=HERE)
    path = cli.parse_args().directory
    plt.rcParams.update({"axes.labelcolor": GRAY, "axes.labelsize": 10})
    primary(path)
    checks(path)
