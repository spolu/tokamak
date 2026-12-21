"""E3B aggregate plots, no field data or model access."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).parent
INK, SOFT = "#172f47", "#52677a"
STYLES = {
    "B": ("Gkeyll", INK, "-"),
    "cold": ("Repeat frame zero", "#d84e1d", "-"),
    "short": ("6 µs bootstrap", "#7853bc", (0, (3, 2))),
    "long": ("100 µs bootstrap", "#00867c", (0, (6, 2))),
}
PROFILES = [
    ("ne", "Electron density\n$10^{19}$ m$^{-3}$", 1e-19),
    ("Te", "Electron temp.\neV", 1),
    ("Ti", "Ion temp.\neV", 1),
    ("exb_turb", "Turbulent $E×B$ flux\n$10^{21}$ m$^{-2}$ s$^{-1}$", 1e-21),
]
FIG11 = [
    ("ne_rel", "Density RMS\n% of mean", 100),
    ("phi_rel", "Potential RMS\n% of mean $T_e/e$", 100),
    ("ne_skew", "Density\nskewness", 1),
    PROFILES[-1],
]
TRANSPORT = [
    ("exb_skew", "Turbulent flux\nskewness", 1),
    ("Gammae", "Electron particle flux\n$10^{21}$ m$^{-2}$ s$^{-1}$", 1e-21),
    ("Qe", "Electron heat flux\nkW m$^{-2}$", 1e-3),
    ("Qi", "Ion heat flux\nkW m$^{-2}$", 1e-3),
]


def load(name):
    with (HERE / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def canvas(title, subtitle, headers, rows):
    cols = len(headers)
    width = 10.8 if cols == 2 else 14.8
    fig, grid = plt.subplots(len(rows), cols, figsize=(width, 10.8), sharex=True, sharey="row")
    fig.subplots_adjust(left=2 / width, right=0.981, top=0.823, bottom=0.107, wspace=0.08, hspace=0.17)
    fig.text(0.025, 0.95, title, fontsize=18, fontweight="bold", color=INK)
    fig.text(0.025, 0.914, subtitle, fontsize=11, color=SOFT)
    handles = [
        Line2D([], [], label=txt, color=color, ls=ls, lw=2.2) for txt, color, ls in STYLES.values()
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.017, 0.875),
        ncol=4,
        frameon=False,
        handlelength=2.9,
        columnspacing=1.5,
        labelcolor=INK,
        fontsize=10,
    )
    for i, (_, label, _) in enumerate(rows):
        for j, header in enumerate(headers):
            ax = grid[i, j]
            if i == 0:
                ax.set_title(header, fontsize=11, color=INK, fontweight="bold", pad=10)
            if j == 0:
                ax.set_ylabel(
                    label, fontsize=10.4, rotation=0, ha="right", va="center", color=INK, labelpad=18
                )
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dfe7ed", lw=0.75)
            ax.spines[["right", "top"]].set_visible(False)
            for k in ("left", "bottom"):
                ax.spines[k].set_color("#bdcad5")
            ax.tick_params(labelsize=9.4, colors=SOFT, length=2)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    return fig, grid


def finish(fig, name, xlabel, footer):
    fig.text(0.55, 0.056, xlabel, color=INK, ha="center", fontsize=11)
    fig.text(0.025, 0.011, footer, fontsize=9.4, color=SOFT)
    fig.savefig(HERE / f"{name}.png", dpi=155, facecolor="white", bbox_inches="tight", pad_inches=0.19)
    plt.close(fig)


def line(ax, k, x, y):
    _, color, style = STYLES[k]
    ax.plot(x, y, color=color, lw=2.25 if k == "B" else 1.65, ls=style)


def profiles(name, title, rows, *, contrast=False):
    raw = load("contrasts" if contrast else "profiles")
    delta = "abs_delta" if contrast else "delta"
    data = [r for r in raw if float(r["power_MW"]) == 1]
    groups = sorted({(float(r["kappa"]), float(r[delta])) for r in data})
    titles = [
        f"κ = {k:.1f}    ·    δ = " + (f"±{d:.2f}" if contrast else f"{d:+.2f}".replace("-", "−"))
        for k, d in groups
    ]
    subtitle = "1 MW   /   Outboard midplane   /   800–998 µs   /   " + (
        "Positive minus negative triangularity" if contrast else "Four unseen shapes"
    )
    fig, axes = canvas(title, subtitle, titles, rows)
    for j, key in enumerate(groups):
        group = [r for r in data if (float(r["kappa"]), float(r[delta])) == key]
        for i, (metric, _, factor) in enumerate(rows):
            items = sorted([r for r in group if r["metric"] == metric], key=lambda r: int(r["cell"]))
            if [int(r["cell"]) for r in items] != list(range(1, 35)):
                raise ValueError("Missing radial cell")
            x = [float(r["x_cm"]) for r in items]
            ax = axes[i, j]
            ax.axvline(0, color="#8c98a6", ls=":", lw=1)
            if contrast or metric in ("ne_skew", "exb_skew", "exb_turb", "Gammae", "Qe", "Qi"):
                ax.axhline(0, color="#acb9c9", lw=0.9)
            for k in STYLES:
                y = np.array([float(r[k] or "nan") for r in items]) * factor
                if k == "B":
                    err = (
                        np.array(
                            [
                                float(r["B_se"] or "nan") if r["B_undersampled"] == "0" else np.nan
                                for r in items
                            ]
                        )
                        * factor
                    )
                    ax.fill_between(x, y - err, y + err, color=INK, lw=0, alpha=0.12)
                line(ax, k, x, y)
            ax.set_xlim(-3.65, 7.65)
            ax.set_xticks(np.arange(-3, 8, 2))
    finish(
        fig,
        name,
        "Radial coordinate relative to the separatrix (cm)    ·    SOL to the right of zero",
        "Shading: ±1 Gkeyll block SE where resolved. Dotted line: separatrix. No clipping. Gaps indicate unavailable estimates.",
    )


def traces():
    raw = load("traces")
    rows = [
        ("relative_ne_rms", "Density RMS\n% of mean", 100),
        ("ne", "Electron density\n$10^{19}$ m$^{-3}$", 1e-19),
        ("exb_turb", "Turbulent $E×B$ flux\n$10^{21}$ m$^{-2}$ s$^{-1}$", 1e-21),
        ("vy", "Mean binormal\ndrift (km/s)", 1e-3),
    ]
    fig, axes = canvas(
        "How turbulence develops from the initial state",
        "Medians across 16 validation runs   /   20 µs bins   /   Supplied history is never plotted as a prediction",
        ["Edge  ·  r/a ≈ 0.9", "Separatrix  ·  r/a ≈ 1.0", "SOL  ·  r/a ≈ 1.2"],
        rows,
    )
    for j, site in enumerate(("edge", "separatrix", "SOL")):
        for i, (metric, _, factor) in enumerate(rows):
            ax = axes[i, j]
            ax.axvspan(800, 998, color="#eff4f7", zorder=-1)
            ax.set_xlim(0, 1000)
            if metric in ("vy", "exb_turb"):
                ax.axhline(0, color="#bdcad5", lw=0.8)
            for k in STYLES:
                start = "truth" if k == "B" else k
                block = [r for r in raw if r["site"] == site and r["start"] == start]
                by_t = {t: [] for t in range(20, 1001, 20)}
                for r in block:
                    by_t[int(r["end_us"])].append(float(r[metric] or "nan"))
                values = np.array(list(by_t.values()))
                if values.shape != (50, 16):
                    raise ValueError("Incomplete time series")
                line(ax, k, np.arange(10, 1000, 20), np.median(values, axis=1) * factor)
    finish(
        fig,
        "startup",
        "Simulation age (µs)   ·   Shaded interval: primary score window",
        "Full bins only. A median needs all 16 runs. RMS and turbulent flux here subtract the binormal mean at each frame.",
    )


def response():
    """All eight held-out sign flips. Keep each shape and power visible."""
    data = [r for r in load("contrasts") if r["site"]]
    sites = ("edge", "separatrix", "SOL")
    fig, axes = canvas(
        "Does FAFT recover the effect of reversing triangularity?",
        "Positive minus negative triangularity   /   800–998 µs   /   Each group of four points is one matched pair",
        ["Edge", "Separatrix", "SOL"],
        PROFILES,
    )
    for i, (metric, _, factor) in enumerate(PROFILES):
        for j, site in enumerate(sites):
            ax = axes[i, j]
            rows = sorted(
                [r for r in data if r["metric"] == metric and r["site"] == site],
                key=lambda r: (float(r["kappa"]), float(r["power_MW"])),
            )
            if len(rows) != 8:
                raise ValueError("Missing shape pair")
            x = np.arange(8)
            ax.axvspan(3.5, 7.5, color="#eef4f7", zorder=-1)
            ax.axhline(0, color="#8194a4", lw=1.0)
            ax.set_xlim(-0.5, 7.5)
            ax.set_xticks(x, [f"{float(r['power_MW']):g}" for r in rows])
            for k, shift in zip(STYLES, (-0.24, -0.08, 0.08, 0.24), strict=True):
                y = np.array([float(r[k] or "nan") for r in rows]) * factor
                color = STYLES[k][1]
                face = ["white" if k == "B" and r["resolved"] == "0" else color for r in rows]
                ax.scatter(x + shift, y, s=24, facecolors=face, edgecolors=color, lw=1.2, zorder=3)
            if i == 3:
                for center, title in [(0.25, "κ 1.2 · |δ| 0.15"), (0.75, "κ 1.8 · |δ| 0.60")]:
                    ax.text(
                        center,
                        -0.226,
                        title,
                        transform=ax.transAxes,
                        color=SOFT,
                        ha="center",
                        fontsize=9.4,
                    )
    finish(
        fig,
        "pairs",
        "Heating power (MW) within each shape group",
        "Open Gkeyll points: sign changes between windows or contrast unresolved by block errors. Missing points: unavailable estimates.",
    )


def edge():
    """Keep the edge scale visible and put the physical limit beside the trace."""
    import json

    from matplotlib.ticker import FixedLocator, FuncFormatter

    setup = json.loads((HERE.parent / "E3/setup.json").read_bytes())
    limit = 100 * setup["rules"]["grid_fraction_limit"][2]
    data = [r for r in load("traces") if r["site"] == "edge"]
    counts = [r for r in load("validity") if r["channel"] == "Tpar_e" and r["scope"] == "primary"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.7), gridspec_kw={"width_ratios": [1.52, 1]})
    fig.subplots_adjust(left=0.063, right=0.981, top=0.69, bottom=0.18, wspace=0.265)
    fig.text(
        0.028,
        0.91,
        "Six microseconds of Gkeyll history sustain edge fluctuations, but physical violations persist",
        color=INK,
        fontsize=15.3,
        fontweight="bold",
    )
    for ax, title in zip(
        (left, right),
        ("Edge density RMS / mean  ·  16-run median", "Nonpositive parallel electron temperature"),
        strict=True,
    ):
        ax.set_title(title, fontsize=11, loc="left", color=INK, fontweight="bold", pad=10)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bdcad5")
        ax.tick_params(colors=SOFT, length=2)
        ax.grid(axis="y", color="#dfe7ed", lw=0.75)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}%"))
    handles = []
    for k, (label, color, ls) in STYLES.items():
        start = "truth" if k == "B" else k
        times = np.arange(20, 1001, 20)
        y = np.array(
            [
                [
                    float(r["relative_ne_rms"] or "nan")
                    for r in data
                    if r["start"] == start and int(r["end_us"]) == t
                ]
                for t in times
            ]
        )
        if y.shape != (50, 16):
            raise ValueError("Incomplete edge trace")
        line(left, k, times - 10, 100 * np.median(y, axis=1))
        handles.append(Line2D([], [], label=label, color=color, ls=ls, lw=2.2))
    fig.legend(
        handles=handles,
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.021, 0.829),
        loc="center left",
        labelcolor=INK,
        fontsize=10,
    )
    left.set_xlim(0, 1000)
    left.set_ylim(bottom=0)
    left.set_xlabel("Simulation age (µs)  ·  20 µs bins", color=SOFT, labelpad=9)
    right.set_yscale("log")
    right.set_ylim(0.08, 10)
    right.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10]))
    right.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}%"))
    right.minorticks_off()
    right.axhline(limit, lw=1.5, color=INK, ls="--")
    right.text(-0.4, limit * 1.1, f"Train32 limit  {limit:.3f}%", color=INK, fontsize=9, va="bottom")
    for i, k in enumerate(("cold", "short", "long")):
        y = [100 * int(r["grid_count"]) / int(r["grid_samples"]) for r in counts if r["start"] == k]
        if len(y) != 16 or min(y) <= 0:
            raise ValueError("Unsupported grid count")
        right.scatter(
            i + np.linspace(-0.19, 0.19, len(y)), y, c=STYLES[k][1], s=22, alpha=0.72, linewidth=0
        )
        right.hlines(np.median(y), i - 0.29, i + 0.29, color=INK, lw=2.3)
    right.set_xticks(range(3), ["Cold", "6 µs", "100 µs"])
    right.set_xlim(-0.48, 2.48)
    right.set_xlabel("Share of all grid cells × frames  ·  800–998 µs", color=SOFT, labelpad=9)
    fig.text(
        0.03,
        0.018,
        "Left: each frame’s binormal fluctuations, no supplied frames.    Right: one dot per run, bars show medians. Log scale.",
        color=SOFT,
        fontsize=9.6,
    )
    fig.savefig(HERE / "edge.png", dpi=166, bbox_inches="tight", pad_inches=0.19)
    plt.close(fig)


if __name__ == "__main__":
    edge()
    traces()
    response()
    profiles("profiles", "Mean profiles and turbulent particle transport", PROFILES)
    profiles("turbulence", "Density bursts and potential fluctuations", FIG11)
    profiles("transport", "Transport skewness and signed fluxes", TRANSPORT)
    profiles("shaping", "Response to reversing triangularity", PROFILES, contrast=True)
