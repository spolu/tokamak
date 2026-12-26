# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2", "numpy==2.5.5"]
# ///
"""Rebuild the thermal-drift figures with public aggregates only."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SHAPES = ((1.2, -0.15), (1.2, 0.15), (1.8, -0.6), (1.8, 0.6))
POWERS = (0.1, 0.5, 1, 5)
MODELS = ("gkeyll", "mse", "relative", "deep")
INK, SUB, RULE = "#142e4a", "#455f74", "#d7e3ea"
DEEP, AUX = "#bf4f0e", "#008171"
STYLE = (
    ("Gkeyll", INK, "-", "o"),
    ("XXL MSE", "#657894", "--", "s"),
    ("XXL relative L2", "#a73668", ":", "^"),
    ("Deep XXL", DEEP, "-", "D"),
)


def rows(name):
    with (HERE / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def thermal(raw, long=False):
    """Shape × power × 40 µs bin × site × source. Never pool unequal late ages."""
    points = {}
    for r in raw:
        k, d, p = (float(r[x]) for x in ("kappa", "delta", "power_MW"))
        key = (k, d, p, int(r["first"]), int(r["cell"]))
        if key in points:
            raise ValueError("Duplicate power contrast")
        points[key] = [float(r[m + "_Ti"]) for m in MODELS]
    if len(points) != 1440:
        raise ValueError("Incomplete age coverage")
    shapes = SHAPES[:2] if long else SHAPES
    starts = range(100, 900 if long else 500, 20)
    arr = np.array(
        [
            points[k, d, p, start, cell]
            for k, d in shapes
            for p in POWERS
            for start in starts
            for cell in (5, 12, 26)
        ]
    )
    if not np.isfinite(arr).all():
        raise ValueError("Incomplete temperature bins")
    return arr.reshape(len(shapes), 4, len(starts), 3, 4)


def page(section, title, lead):
    fig = plt.figure(figsize=(14, 9.3))
    fig.text(
        0.044,
        0.952,
        "DEEP XXL    /    THERMAL DRIFT      •      " + section,
        color=DEEP,
        weight="bold",
        size=10.6,
    )
    fig.text(
        0.958, 0.952, "TCV MILLER SCAN   /   VALIDATION", ha="right", color=SUB, size=10, weight="bold"
    )
    fig.text(0.042, 0.894, title, size=22.5, color=INK, weight="bold")
    fig.text(0.044, 0.85, lead, color=SUB, size=12.3)
    return fig


def footer(fig, a, b):
    fig.add_artist(Line2D([0.044, 0.956], [0.092, 0.092], transform=fig.transFigure, lw=1, color=RULE))
    fig.text(0.044, 0.055, a, color=INK, size=10.7)
    fig.text(0.044, 0.023, b, color=SUB, size=10.2)


def decorate(ax, title):
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(RULE)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, lw=0.7)
    ax.tick_params(length=0, pad=5, labelsize=10, colors=SUB)
    ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12.4, pad=10)


def power():
    raw = rows("history")
    v = thermal(raw)
    contrast = v[:, 2] - v[:, 0]
    if not np.all(abs(contrast[..., 1:]) < contrast[..., :1]):
        raise ValueError("Changed matched power result")
    print(
        "Magnitude below Gkeyll, 1 vs 0.1 MW:",
        (abs(contrast[..., 1:]) < contrast[..., :1]).sum((0, 1, 2)),
    )
    common = v[:, :, :, 1].reshape(4, 4, 4, 5, 4).mean((0, 3))
    low = thermal(raw, True)[:, :, :, 1].reshape(2, 4, 8, 5, 4).mean((0, 3))
    print("Common age means by power", common[:, -1].round(2))
    print("Last complete 200 µs block through 1.8 ms, low kappa only", (low[-1] - low[0])[-1].round(2))
    fig = page(
        "01    /    HEATING POWER",
        "Cold forecasts respond too weakly to a change in heating",
        "At 800–998 µs, the 1 vs 0.1 MW rise in separatrix ion temperature is 59.3 eV in Gkeyll but only 13.3 eV in Deep XXL. The 0.1 MW runs are too hot.",
    )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.10, right=0.947, top=0.712, bottom=0.18, hspace=0.57, wspace=0.24)
    for ax, y, title in zip(
        axes[0],
        (common[:, 0], common[:, -1]),
        (
            "200–398 µs   /   before any solver revision change",
            "800–998 µs   /   same age for all 16 runs",
        ),
        strict=True,
    ):
        decorate(ax, title)
        for i, (name, col, ls, m) in enumerate(STYLE):
            ax.plot(range(4), y[:, i], color=col, lw=2.2, ls=ls, marker=m, ms=6, label=name)
        ax.set(
            xticks=range(4),
            xticklabels=[f"{p:g} MW" for p in POWERS],
            ylim=(80, 218),
            ylabel="Ion temperature (eV)",
        )
    for ax, y, title in zip(
        axes[1],
        (common[2] - common[0], low[3] - low[0]),
        (
            "1 minus 0.1 MW   /   all four shapes",
            "5 minus 0.1 MW   /   two longer runs per power, κ = 1.2",
        ),
        strict=True,
    ):
        decorate(ax, title)
        t = 0.3 + 0.2 * np.arange(len(y))
        ax.axhline(0, color=SUB, lw=0.95)
        if len(y) == 8:
            ax.axvline(1, ls=":", color=SUB, lw=1.1)
        for i, (_, col, ls, m) in enumerate(STYLE):
            ax.plot(t, y[:, i], color=col, lw=2.2, ls=ls, marker=m, ms=6)
        ax.set(xticks=t, ylabel="Temperature difference (eV)", xlabel="Midpoint of 200 µs window (ms)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.795),
        ncols=4,
        frameon=False,
        handlelength=3,
    )
    footer(
        fig,
        "Subtract at fixed elongation and triangularity, then average the differences across shapes. Upper plots use equally spaced power categories.",
        "The dotted vertical line marks the Gkeyll solver change in the longer runs. All models start from frame zero. No forecast gets a reset at the switch.",
    )
    return fig


def shape():
    fig = page(
        "02    /    LEVEL AND SHAPE",
        "Matching the temperature level does not recover ion heat flux",
        "We rescale the cold predictions using Gkeyll’s final ion temperature. This tests where error enters, not a way to make forecasts.",
    )
    axes = fig.subplots(2, 3, sharex=True)
    fig.subplots_adjust(left=0.105, right=0.953, top=0.71, bottom=0.178, hspace=0.37, wspace=0.24)
    profiles = rows("../report/profiles")
    errors = {r["run"]: r for r in rows("errors") if r["window"] == "tail" and r["model"] == "deep"}
    for j, sid in enumerate(("00044", "00046", "00252")):
        data = {}
        for key in ("Ti", "Qi"):
            part = sorted(
                [r for r in profiles if r["run"] == sid and r["metric"] == key],
                key=lambda r: int(r["cell"]),
            )
            np.testing.assert_array_equal([int(r["cell"]) for r in part], np.arange(1, 35))
            data[key] = np.array([[float(r[k]) for r in part] for k in ("gkeyll", "cold_deep")])
        x = np.array([float(r["x_cm"]) for r in part])
        gain = data["Ti"][0] / data["Ti"][1]
        for i, key in enumerate(("Ti", "Qi")):
            ax = axes[i, j]
            b, c = data[key] * (1 if i == 0 else 0.001)
            title = (
                f"{sid}    /    {part[0]['power_MW']} MW"
                if i == 0
                else f"Heat error: {float(errors[sid]['Qi']):.0%} → {float(errors[sid]['Qi_scaled']):.0%}"
            )
            decorate(ax, title)
            ax.axvline(0, ls=":", color=SUB, lw=0.95)
            if i == 1:
                ax.axhline(0, color=SUB, lw=0.7)
            ax.plot(x, b, color=INK, label="Gkeyll", lw=2.7)
            ax.plot(x, c, color=DEEP, label="Deep XXL · cold", lw=2.1, marker="o", ms=4, markevery=4)
            ax.plot(
                x,
                c * (gain if i else gain[11]),
                color=AUX,
                ls="--",
                lw=2.15,
                label="Rescaled using Gkeyll",
            )
            ax.set(xticks=[-3, 0, 3, 6], xlim=(-3.65, 7.65))
            if not j:
                ax.set_ylabel("Ion heat flux (kW/m²)" if i else "Ion temperature (eV)")
            if not i:
                ax.plot(x[11], b[11], "o", mfc="white", mec=AUX, mew=1.8, ms=8)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.798),
        ncols=3,
        frameon=False,
        handlelength=3,
    )
    fig.text(0.53, 0.12, "Distance from the separatrix (cm)", ha="center", color=INK, size=11)
    footer(
        fig,
        "Top: one ratio at the circled cell sets the whole temperature scale. Score the other 33 cells. Bottom: use each cell’s own ratio and hold ion particle flux fixed.",
        "These examples use complete final windows. Vertical scales differ by panel. No rescaling enters a rollout. The heat flux is a covariance, not the mean temperature.",
    )
    return fig


def heat():
    raw = [r for r in rows("heat") if r["model"] == "deep" and r["window"] == "tail"]
    sub = sorted([r for r in raw if r["cell"] == "12"], key=lambda r: r["run"])
    dominant = sum(
        abs(float(r["f_space"]) - float(r["g_space"])) > abs(float(r["f_time"]) - float(r["g_time"]))
        for r in raw
    )
    if (len(raw), len(sub), dominant) != (48, 16, 47):
        raise ValueError("Changed heat covariance panel")
    fig = page(
        "03    /    CONDUCTIVE ION HEAT",
        "Most heat-flux error comes from fluctuations within snapshots",
        "In 47 of 48 run–site pairs, the absolute error in binormal covariance exceeds that in the covariance of the binormal means over time.",
    )
    ax, bx = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.12, right=0.953, top=0.717, bottom=0.176, wspace=0.135)
    decorate(ax, "Signed ion heat flux at the separatrix")
    decorate(bx, "Contribution to error   /   Deep XXL minus Gkeyll")
    y = np.arange(16)
    for a in (ax, bx):
        a.yaxis.grid(False)
        a.xaxis.grid(True, lw=0.6, color=RULE)
        a.axvline(0, lw=1, color=SUB)
        for i in [3.5, 7.5, 11.5]:
            a.axhline(i, color=RULE, lw=1.05)
        for j in range(0, 16, 2):
            a.axhspan(j - 0.5, j + 0.5, fc="#f3f6f9", zorder=-2)
        a.set(ylim=(15.55, -0.55), xlabel="kW/m²")
    ax.set_yticks(y, labels=[r["run"] for r in sub])
    ax.set_ylabel("Validation run", labelpad=9)
    g, c, e, ds, dt = (
        np.array(
            [
                [
                    float(r["gkeyll"]),
                    float(r["forecast"]),
                    float(r["se"] or "nan"),
                    float(r["f_space"]) - float(r["g_space"]),
                    float(r["f_time"]) - float(r["g_time"]),
                ]
                for r in sub
            ]
        ).T
        / 1000
    )
    np.testing.assert_allclose(ds + dt, c - g, atol=2e-7)
    ax.errorbar(
        g,
        y - 0.125,
        xerr=e,
        fmt="o",
        ms=6,
        color=INK,
        capsize=2,
        elinewidth=1.3,
        label="Gkeyll ± 1 block SE",
    )
    ax.scatter(c, y + 0.125, s=38, color=DEEP, marker="D", label="Deep XXL · cold", zorder=4)
    bx.barh(y, ds, height=0.48, color="#346d93", label="Within snapshots")
    bx.scatter(
        dt,
        y,
        s=40,
        marker="D",
        color="#ad335c",
        edgecolors="white",
        linewidths=0.55,
        label="Between means",
        zorder=4,
    )
    for a in (ax, bx):
        a.legend(
            loc="center",
            bbox_to_anchor=(0.5, 1.14),
            ncols=2,
            frameon=False,
            fontsize=10.5,
            columnspacing=1.1,
        )
    footer(
        fig,
        "Right: split the temperature–ion particle flux covariance into the average within each snapshot and the covariance of spatial means over time. The errors add.",
        "Left: only 9/16 signs match, but some reference values are near zero. The 48 measurements cover three radii in 16 runs, not 48 independent simulations.",
    )
    return fig


def build(dest):
    mpl.rcParams.update(
        {"font.size": 11, "text.color": INK, "axes.labelcolor": SUB, "pdf.fonttype": 42}
    )
    dest.mkdir(exist_ok=True, parents=True)
    with PdfPages(
        dest / "thermal-drift.pdf",
        metadata={"CreationDate": None, "Title": "Deep XXL · Thermal drift from frame zero"},
    ) as pdf:
        for f in (power, shape, heat):
            fig = f()
            pdf.savefig(fig)
            fig.savefig(dest / f"{f.__name__}.png", dpi=160)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=HERE)
    build(parser.parse_args().dest)
