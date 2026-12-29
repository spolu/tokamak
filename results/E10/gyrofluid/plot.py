"""Plot the aggregate step scores and window-level ion heat measurements, no inference."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gyrofluid import heat, inputs
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, ScalarFormatter

INK = "#172d44"
MUTED = "#53697a"
AQUA = "#007d7a"
RED = "#c04d22"
GRID = "#dee5e9"
HERE = Path(__file__).parent


def theme():
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": GRID,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.axisbelow": True,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "font.family": "DejaVu Sans",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "savefig.dpi": 170,
        }
    )


def title(ax, head, sub):
    ax.set_title(head, loc="left", pad=25, fontsize=14)
    ax.text(0, 1.027, sub, color=MUTED, transform=ax.transAxes, fontsize=10)


def points(ax, w, x, y, size=24):
    color = np.where(w.delta < 0, AQUA, RED)
    ax.grid()
    ax.axhline(0, color=MUTED, lw=1)
    ax.axvline(0, color=MUTED, lw=1)
    ax.scatter(x, y, c=color, s=size, alpha=0.78, edgecolors="white", linewidths=0.35, zorder=3)


def ion(w, raw, dest):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.7))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.815, bottom=0.115, wspace=0.235, hspace=0.61)
    fig.text(
        0.055,
        0.949,
        "The same ion heat flux can look uphill or downhill",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.055,
        0.913,
        "Outboard midplane   /   first open cell   /   positive heat is outward   /   one point per simulation",
        color=MUTED,
        fontsize=12,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker="o", ls="", ms=8, label=lab)
            for c, lab in [(AQUA, "Negative triangularity"), (RED, "Positive triangularity")]
        ],
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.975, 0.902),
        ncol=2,
        fontsize=10,
    )
    a, b = w["trainG"], w["trainM"]
    for ax, k, h in zip(
        axes[0],
        ["edge", "outer"],
        ["A   Edge to first open cell  ·  23.3 mm", "B   First to second open cell  ·  3.3 mm"],
        strict=True,
    ):
        drop = a.gradient(k)[1]
        pts = int(np.sum(drop * a.heat > 0))
        title(
            ax,
            h,
            f"Gkeyll   ·   {pts}/220 downhill   ·   rank correlation {heat.rho(drop, a.heat):+.2f}",
        )
        points(ax, a, drop, a.heat)
        ax.set_ylim(-7.3, 3.4)
        ax.set_ylabel("Ion heat  (kW/m²)")
        if k == "outer":
            ax.set_xscale("asinh", linear_width=1)
            ax.xaxis.set_major_locator(FixedLocator([-15, -8, -4, -2, -1, 0, 1, 2]))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_xlabel("Ion temperature drop  (eV, nonlinear scale)")
        else:
            ax.set_xlabel("Ion temperature drop  (eV)")
    ax = axes[1, 0]
    v = w["validB"]
    pred = v.estimate("outer", 1 / 40)
    with raw.open() as f:
        val = [r for r in csv.DictReader(f) if r["data"] == "validB" and r["periodic"] == "0"]
    assert tuple(r["case"] for r in val) == v.ids
    title(
        ax,
        "C   One-cell rule  ·  validation",
        f"Gkeyll   ·   {sum(pred * v.heat > 0)}/16 signs   ·   MAE {abs(pred - v.heat).mean():.2f} kW/m²   ·   bars: 1 block SE",
    )
    ax.errorbar(
        pred,
        v.heat,
        xerr=[float(r["estimate_se"]) for r in val],
        yerr=[float(r["total_se"]) for r in val],
        fmt="none",
        ecolor="#94a6b0",
        alpha=0.85,
    )
    points(ax, v, pred, v.heat, 60)
    ax.plot([-6, 2], [-6, 2], ls="--", lw=1, c=INK)
    ax.set(
        xlim=(-5.8, 2),
        ylim=(-5.8, 2),
        xlabel="Estimated ion heat  (kW/m²)",
        ylabel="Measured ion heat  (kW/m²)",
    )
    ax = axes[1, 1]
    x = b.estimate("outer", 1 / 40) - a.estimate("outer", 1 / 40)
    y = b.heat - a.heat
    title(
        ax,
        "D   Deep XL minus Gkeyll  ·  matched",
        f"220 model–simulation pairs   ·   rank correlation {heat.rho(x, y):+.2f}",
    )
    points(ax, a, x, y)
    lim = (min(x.min(), y.min()) - 0.4, max(x.max(), y.max()) + 0.4)
    ax.plot(lim, lim, ls="--", lw=1, c=INK)
    ax.set(
        xlim=lim,
        ylim=lim,
        xlabel="Estimated difference  (kW/m²)",
        ylabel="Measured difference  (kW/m²)",
    )
    fig.text(
        0.055,
        0.033,
        "Same-window estimates use particle flux. They do not predict the next window. Dashed lines: equality.",
        fontsize=11,
        color=MUTED,
    )
    fig.savefig(dest / "heat.png")
    plt.close(fig)


def motion(dest):
    with (HERE / "scores.csv").open() as f:
        rows = {
            (r["source"], r["equation"], r["rule"]): 1 - float(r["median_ratio"])
            for r in csv.DictReader(f)
            if r["order"] == "4"
        }
    fig, ax = plt.subplots(1, 2, figsize=(11.8, 5.6), sharey=True)
    fig.subplots_adjust(top=0.735, left=0.224, right=0.963, bottom=0.21, wspace=0.14)
    fig.text(
        0.047, 0.906, "Moving an eddy is easier than changing a profile", weight="bold", fontsize=20
    )
    fig.text(
        0.047,
        0.84,
        "Ion density   /   next 2 µs   /   median squared-error reduction vs persistence   /   16 validation simulations",
        color=MUTED,
        fontsize=11,
    )
    for a, zone, label in zip(
        ax, ("closed", "open"), ("Closed field lines", "Open field lines"), strict=True
    ):
        a.set_title(label, loc="left", pad=10, fontsize=14)
        a.set_xlim(-2, 100)
        a.set_xticks(np.arange(0, 101, 20), [f"{n}%" for n in range(0, 101, 20)])
        a.grid(axis="x")
        a.set_yticks(
            [5, 4, 3, 1, 0],
            [
                "Rotation alone",
                "+ instantaneous rate",
                "+ aligned history",
                "Instantaneous rate",
                "+ aligned history",
            ],
        )
        a.axhline(2.4, color=GRID, lw=1)
        a.set_ylim(-0.7, 6.45)
        for y, header in [(5.8, "FLUCTUATIONS"), (1.8, "RADIAL PROFILE")]:
            a.text(0, y, header, fontsize=9, weight="bold", color=MUTED)
        for y, projection, rule in [
            (5, "fluct", "rotation"),
            (4, "fluct", "instant"),
            (3, "fluct", "three"),
            (1, "profile", "instant"),
            (0, "profile", "three"),
        ]:
            key = f"step/i/n/{zone}/{projection}"
            v = 100 * rows["validation", key, rule]
            m = 100 * rows["deep", key, rule]
            a.barh(y, v, height=0.48, color=AQUA if rule == "three" else "#95b9bf")
            a.plot(m, y, "D", color=RED, ms=6, mec="white", mew=0.7)
            a.text(max(v, m) + 2.5, y, f"{v:.0f}%", weight="bold", va="center", fontsize=11)
    fig.text(0.049, 0.098, "Bars: Gkeyll", color=AQUA, weight="bold")
    fig.text(0.212, 0.098, "◆  Same rule within Deep XL trajectories", color=RED, weight="bold")
    fig.text(
        0.049,
        0.039,
        "All fits use eight training simulations. Profiles average the interior field-line segment. No autonomous rollout.",
        color=MUTED,
    )
    fig.savefig(dest / "motion.png")
    plt.close(fig)


def maps(w, dest):
    n, t = w.gradient("outer")
    q, gamma = w.heat, w.values[:, heat.SEP, 2]
    np.testing.assert_array_equal(w.power.reshape(255, 4), np.tile([0.1, 0.5, 1, 5], (255, 1)))
    np.testing.assert_allclose(
        w.delta.reshape(15, 17, 4)[:, :, 0], np.tile(np.linspace(-0.6, 0.6, 17), (15, 1))
    )
    assert w.ids == tuple(f"d{i:04d}" for i in range(1020))
    fig = plt.figure(figsize=(13, 10))
    gs = fig.add_gridspec(
        3,
        5,
        width_ratios=[1, 1, 1, 1, 0.058],
        left=0.13,
        right=0.933,
        bottom=0.132,
        top=0.845,
        wspace=0.16,
        hspace=0.22,
    )
    fig.text(0.04, 0.946, "Deep XL: local gradients and transport at 2 ms", weight="bold", fontsize=21)
    fig.text(
        0.04,
        0.904,
        "1,020 cold starts   /   first two open cells   /   differences are inner minus outer   /   colors use signed asinh scales",
        fontsize=12,
        color=MUTED,
    )
    palette = matplotlib.colors.LinearSegmentedColormap.from_list(
        "contrast", ["#17396c", "#3884ab", "#fbfbf6", "#e78a48", "#89302d"]
    )
    for i, (label, values, scale, ticks) in enumerate(
        [
            ("Ion temperature\ndrop (eV)", t, 0.65, [-20, -5, -1, 0, 1, 5, 20]),
            ("Ion heat flux\n(kW/m²)", q, 0.65, [-8, -3, -1, 0, 1, 3, 8]),
            ("Electron density\ndrop (10¹⁸ m⁻³)", n, 0.5, [-2, -1, 0, 1, 2]),
        ]
    ):
        maximum = np.max(abs(values))
        norm = matplotlib.colors.AsinhNorm(linear_width=scale, vmin=-maximum, vmax=maximum)
        for col, p in enumerate([0.1, 0.5, 1, 5]):
            ax = fig.add_subplot(gs[i, col])
            panel = values[w.power == p].reshape(15, 17)
            im = ax.imshow(
                panel, norm=norm, origin="lower", interpolation="nearest", aspect="auto", cmap=palette
            )
            if i == 0:
                ax.set_title(f"{p:g} MW", pad=10)
            if i == 2:
                y, x = np.where(gamma[w.power == p].reshape(15, 17) < 0)
                ax.scatter(x, y, s=19, facecolors="none", edgecolors="white", lw=1.1)
                ax.set_xticks([0, 8, 16], ["−0.6", "0", "+0.6"])
            else:
                ax.set_xticks([])
            if col == 0:
                ax.set_yticks([0, 7, 14], ["1.1", "1.45", "1.8"])
                ax.set_ylabel(label, weight="bold", labelpad=9)
            else:
                ax.set_yticks([])
        bar = fig.colorbar(im, cax=fig.add_subplot(gs[i, 4]), ticks=ticks, format="%g")
        bar.ax.minorticks_off()
    fig.text(
        0.52,
        0.063,
        "Triangularity δ   →      /      Elongation κ increases upward",
        ha="center",
        color=MUTED,
    )
    fig.text(
        0.04,
        0.021,
        "White rings: inward particle flux. All 36 coincide with an outward density rise. Neural fields, not new Gkeyll simulations.",
        color=INK,
        fontsize=11,
    )
    fig.savefig(dest / "dense.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("channels", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    inputs.guard(args.root, args.channels, args.dest)
    args.dest.mkdir(parents=True, exist_ok=True)
    theme()
    motion(args.dest)
    windows = heat.load(args.root)
    ion(windows, args.channels, args.dest)
    maps(windows["denseB"], args.dest)
