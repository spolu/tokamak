"""E10-SEP figures from public aggregate measurements only."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).parent
TEAL = "#00786a"
RUST = "#c44817"
BLUE = "#415d9d"
GRAY = "#496277"
INK = "#102d44"
LIGHT = "#d8e3ea"
PALE = "#edf5f5"
X = np.arange(1, 35)
R = (X - 11.5) * 10 / 3


def load(name, **filters):
    with (HERE / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in filters.items())]


def col(rows, k):
    return np.array([float(r[k]) for r in rows])


def canvas(title, note):
    fig = plt.figure(figsize=(13.25, 8.5))
    fig.text(0.034, 0.946, title, size=19, weight="bold", color=INK)
    fig.text(0.034, 0.898, note, size=11, color=GRAY)
    return fig


def axis(fig, box, title=None, note=None):
    x, y, _, h = box
    if title:
        fig.text(x, y + h + 0.057, title, size=13, weight="bold", color=INK)
    if note:
        fig.text(x, y + h + 0.022, note, size=10, color=GRAY)
    ax = fig.add_axes(box)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LIGHT, lw=0.8)
    ax.tick_params(pad=5, colors=GRAY, labelsize=10, length=0)
    return ax


def radial(ax, n=34):
    ax.axvspan(0, R[n - 1] + 1.65, color=PALE, zorder=-5)
    ax.axvline(0, color=GRAY, lw=1, ls="--")
    ax.set_xlim(R[0] - 1.65, R[n - 1] + 1.65)
    ax.set_xticks(np.arange(-30, 78 if n == 34 else 32, 10))


def legend(ax, **kw):
    ax.legend(
        frameon=False,
        handlelength=kw.pop("handlelength", 1.7),
        handletextpad=0.5,
        labelcolor=INK,
        fontsize=10,
        **kw,
    )


def save(fig, out, stem, note):
    fig.text(0.034, 0.015, note, size=9.6, color=GRAY)
    fig.savefig(out / (stem + ".png"), dpi=160, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def scales(out):
    rows = load("profiles", group="pooled116", window="common")
    np.testing.assert_array_equal(col(rows, "x"), X)
    fig = canvas(
        "The change of scale survives two tests without fixed Fourier bands",
        "E10-SEP    /    116 Gkeyll pairs    /    Negative minus positive triangularity    /    Equal weights, matched 400 µs windows",
    )
    ax = axis(
        fig,
        [0.075, 0.54, 0.884, 0.233],
        "A    Three signed measures cross zero near the separatrix",
        "Original: modes 1–2 minus 3–5.   Two-point: density and drift 20 mm apart.   Smooth: long minus short with equal weight at 80 mm.",
    )
    radial(ax)
    ax.axhline(0, color=GRAY, lw=0.9)
    for key, label, color, marker in (
        ("D", "Original bands", GRAY, None),
        ("lag", "Two-point", RUST, "o"),
        ("smooth", "Smooth split", TEAL, "s"),
    ):
        ax.plot(
            R, col(rows, key), label=label, color=color, marker=marker, markersize=4, linewidth=1.9
        )
    ax.set(
        ylim=(-23.5, 28),
        ylabel="Contrast (10²⁰ ions/s)",
        xlabel="Radial coordinate relative to the separatrix (mm)",
    )
    ax.text(-34, 20.5, "Closed lines", color=GRAY, weight="bold")
    ax.text(40, 20.5, "Open lines", color=TEAL, weight="bold")
    legend(ax, loc="lower right", ncol=3, columnspacing=1.6)
    ax = axis(
        fig,
        [0.075, 0.117, 0.40, 0.225],
        "B    How much does the chosen scale matter?",
        "Shaded range: opposite regional signs across all four checks.",
    )
    rows2 = load("sweep", group="pooled116", window="common")
    ax.axvspan(62, 142, color=PALE, zorder=-5)
    ax.axhline(0, color=GRAY, lw=0.9)
    ax.axvline(80, color=GRAY, ls="--", lw=1)
    for key, label, color in (("closed", "Closed", RUST), ("open", "Open", TEAL)):
        ax.plot(col(rows2, "mm"), col(rows2, key), label=label, lw=2.3, color=color)
    ax.set(
        xlim=(40, 160),
        ylim=(-15, 20),
        xticks=np.arange(40, 161, 20),
        xlabel="Smooth split wavelength (mm)",
        ylabel="Regional mean (10²⁰ ions/s)",
    )
    legend(ax, loc="upper right", ncol=2)
    ax = axis(
        fig,
        [0.565, 0.117, 0.397, 0.225],
        "C    Which cells contribute to the change?",
        "Original band contrast at first open cell minus last closed cell.",
    )
    steps = load("angles", group="pooled116")
    step = col([r for r in steps if r["x"] == "12"], "D") - col(
        [r for r in steps if r["x"] == "11"], "D"
    )
    colors = [RUST, BLUE, *([TEAL] * 12), BLUE, RUST]
    ax.bar(np.arange(16), step, width=0.81, color=colors)
    ax.axhline(0, color=GRAY, lw=0.9)
    ax.set(
        xticks=[0, 1, 3, 5, 7, 8, 10, 12, 14, 15],
        xlabel="Poloidal cell  ·  limiter at both ends",
        ylabel="Contribution (10²⁰ ions/s)",
        ylim=(0, 2.45),
        xlim=(-0.7, 15.7),
    )
    for x, label, color in [
        (0.01, "Ends 2%", RUST),
        (0.29, "Neighbors 17%", BLUE),
        (0.68, "Interior 81%", TEAL),
    ]:
        ax.text(x, 0.90, label, color=color, weight="bold", transform=ax.transAxes, size=10)
    save(
        fig,
        out,
        "scales",
        "A positive contrast is not a flux reversal.  B shows full-window means. The checks use the full window, its halves and a spectral derivative.  C is additive, not causal.",
    )


def parity(out):
    fig = canvas(
        "The boundary shift predicts an alternating pattern in simulated transport",
        "E10-SEP    /    Means over 232 simulations    /    Modes 3–5    /    Measured away from the parallel ends, using poloidal cells 2–13",
    )
    fig.text(0.078, 0.817, "Potential coherence along the field", weight="bold", color=INK, size=13)
    fig.text(0.554, 0.817, "Turbulent ion transport by mode", weight="bold", color=INK, size=13)
    fig.text(
        0.078, 0.780, "Share of power in the part constant along the 12 cells", size=10, color=GRAY
    )
    fig.text(0.554, 0.780, "Signed rate through these cells  ·  10²⁰ ions/s", size=10, color=GRAY)
    for j, field in enumerate(("phi", "rate")):
        rows = load("parity-radii", field=field, group="pooled116", arm="average")
        np.testing.assert_array_equal(col(rows, "x"), X)
        for i, k in enumerate((3, 4, 5)):
            ax = axis(fig, [0.078 + 0.476 * j, 0.581 - 0.218 * i, 0.403, 0.172])
            radial(ax, 22)
            if j == 0:
                ax.set(ylim=(0.30, 1.02), yticks=[0.4, 0.6, 0.8, 1])
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            else:
                ax.set(ylim=[(-5, 31), (-17, 39), (-5, 25)][i])
                ax.axhline(0, color=GRAY, lw=0.7)
            if i < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Radial coordinate relative to the separatrix (mm)")
            if not j:
                ax.set_ylabel(f"k = {k}", weight="bold", color=INK, labelpad=6)
            if not i:
                ax.text(
                    0.22, 1.018, "Closed", size=9.5, transform=ax.transAxes, color=GRAY, ha="center"
                )
                ax.text(
                    0.78, 1.018, "Open", size=9.5, transform=ax.transAxes, color=TEAL, ha="center"
                )
            series = col(rows, f"k{k}")
            ax.plot(R[:22], series[:22], color=INK, lw=1.8, marker=".", ms=5)
            for row in load("nodes", k=k):
                x = int(row["x"]) - 1
                even = int(row["m"]) % 2 == 0
                color = TEAL if even else RUST
                ax.plot(
                    R[x],
                    series[x],
                    marker="o" if even else "D",
                    ms=7.5 if even else 6.6,
                    mec=color,
                    mew=1.5,
                    mfc=color if row["region"] == "closed" else "white",
                    zorder=3,
                )
    specs = [
        ("o", TEAL, "Even winding: same phase"),
        ("D", RUST, "Odd winding: opposite phase"),
        ("o", GRAY, "Open control: no imposed connection"),
    ]
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker=m,
            mec=c,
            mew=1.5,
            mfc="white" if c == GRAY else c,
            ms=7,
            label=label,
        )
        for m, c, label in specs
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.515, 0.041),
        frameon=False,
        ncol=3,
        labelcolor=INK,
        fontsize=10.4,
    )
    save(
        fig,
        out,
        "parity",
        "Markers show sampled radii nearest integer m = 3kq.  The imposed shift gives phase πm, versus 2πm for a full turn.  Compare local peaks and dips, not absolute levels.",
    )


def boundary(out):
    fig = canvas(
        "Which points does Gkeyll connect across the parallel boundary?",
        "E10-SEP    /    Closed field lines    /    The archived potential matches the input deck, not the same-position map after one turn.",
    )
    ax = axis(
        fig,
        [0.076, 0.555, 0.391, 0.225],
        "A    Two candidate donors at the last closed cell",
        "24 periodic cells per sector  ·  q = 2.5798 at the cell center",
    )
    ax.set_axis_off()
    ax.set(xlim=(-9, 2), ylim=(-0.4, 1.5))
    for y, label in ((0, "Lower"), (1, "Upper")):
        ax.plot([-8.5, 1.5], [y, y], color=LIGHT, lw=3)
        ax.plot(range(-8, 2), [y] * 10, ls="", marker="|", ms=12, mew=1.45, color="#7491a4")
        ax.text(1.7, y, label, va="center", size=10, color=GRAY)
    ax.plot(0, 0, "o", ms=8, color=INK)
    ax.text(0, -0.30, "Target", color=INK, ha="center", size=10, weight="bold")
    for n, label, color in (
        (-6.254, "Full turn: −6.25 cells", RUST),
        (-3.127, "Deck: −3.13 cells", TEAL),
    ):
        ax.annotate(
            "",
            xy=(n, 0.995),
            xytext=(0, 0.01),
            arrowprops={"arrowstyle": "-|>", "lw": 2.1, "color": color, "mutation_scale": 13},
        )
        ax.text(
            n + (0.47 if color == TEAL else -0.5),
            1.22,
            label,
            weight="bold",
            color=color,
            ha="center",
            size=10,
        )
    ax = axis(
        fig,
        [0.563, 0.555, 0.399, 0.225],
        "B    Which shift matches the two end cells?",
        "Potential correlation  ·  232 simulations  ·  11 closed radii",
    )
    rows = load("connections", group="pooled116", field="phi", arm="both")
    rows = [r for r in rows if r["region"].isdigit() and int(r["region"]) <= 11]
    for key, label, color in [
        ("deck", "Deck", TEAL),
        ("turn", "Full turn", RUST),
        ("zero", "No shift", GRAY),
    ]:
        ax.plot(X[:11], col(rows, key), color=color, ms=4.4, marker="o", lw=1.9, label=label)
    ax.set(
        ylim=(-0.48, 1),
        xlim=(0.8, 11.2),
        xticks=[1, 3, 5, 7, 9, 11],
        xlabel="Radial cell (11 = last closed)",
    )
    legend(ax, loc="lower center", ncol=3, columnspacing=1.1)
    ax = axis(
        fig,
        [0.076, 0.122, 0.405, 0.23],
        "C    Direct check on the native boundary faces",
        "One pilot  ·  relative error in potential fluctuations  ·  log scale",
    )
    ax.grid(False)
    ax.grid(axis="x", color=LIGHT)
    for i, (epoch, label, color) in enumerate(
        (
            ("75c25360e3de", "Earlier solver · 58 frames", BLUE),
            ("6362e2a19fa5", "Final solver · 73 frames", TEAL),
        )
    ):
        rows = load("faces", epoch=epoch, view="fluctuation", region="closed")
        val = {r["shift"]: float(r["relative"]) for r in rows}
        ax.scatter(
            [val[n] for n in ("callback", "deck", "turn", "zero")],
            np.arange(4) + 0.085 - 0.17 * i,
            label=label,
            color=color,
            s=46,
            edgecolor="white",
            zorder=3,
        )
    ax.set(
        xscale="log",
        xlim=(1e-14, 1e2),
        ylim=(-0.47, 3.8),
        yticks=np.arange(4),
        yticklabels=["Callback", "1.5q", "3q", "No shift"],
        xlabel="Relative L² error (smaller is better)",
    )
    ax.axvline(1e-6, ymax=0.82, lw=1.1, color=RUST, ls="--")
    ax.text(2.2e-6, 1.83, "Pass limit", color=RUST, size=9)
    legend(ax, loc="upper left", ncol=2, borderaxespad=0, columnspacing=1, handlelength=1)
    ax = axis(
        fig,
        [0.563, 0.122, 0.399, 0.23],
        "D    The pattern also reaches the interior",
        "Even-winding preference in ion transport  ·  10²⁰ ions/s",
    )
    rows = load("parity-pairs", window="common", field="rate")
    for key, label, color in [("closed", "Closed", TEAL), ("open", "Open control", GRAY)]:
        values = np.column_stack(
            [
                np.mean([col(rows, f"{key}_{s}_{k}") for k in (3, 4, 5)], axis=0)
                for s in ("nt", "pt")
            ]
        ).ravel()
        ax.plot(np.arange(1, 233), np.sort(values), color=color, label=label, lw=2.5)
    ax.set(
        xlim=(0, 233),
        xticks=[1, 50, 100, 150, 200, 232],
        xlabel="Simulation rank (sorted separately)",
    )
    ax.axhline(0, color=GRAY, lw=0.7)
    legend(ax, loc="upper left")
    save(
        fig,
        out,
        "boundary",
        "A uses the nearest periodic image.  C replays the numerical callback or uses its 1.5q approximation.  D uses cells 2–13 and modes 3–5.  No solver setting was changed.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE)
    out = cli.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    for fn in (scales, parity, boundary):
        fn(out)
