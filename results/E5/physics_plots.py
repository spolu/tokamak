"""Draw the two completed E5 endpoints using public aggregate tables only."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).parent / "physics"
INK, GRAY = "#172f44", "#526779"
COLORS = {"B": INK, "xl": "#206cb6", "xxl": "#00856b", "prior": "#bb572b"}
NAMES = {"B": "Gkeyll", "xl": "XL 1.6M", "xxl": "XXL 1.6M", "prior": "E4b startup XL 400k"}
COLORS["long"] = "#c25112"
NAMES["long"] = "XL 3.2M"
COLORS["short"] = "#af4b1d"
NAMES["short"] = "XXL 1M"
WINDOWS = {"age": "Cold · 800–998 µs", "tail": "Cold · final 200 µs", "warm": "Warm · final 200 µs"}


def load(root, key):
    with (root / f"{key}.csv").open() as stream:
        return list(csv.DictReader(stream))


def canvas(title, note, n, m, size, keys=("B", "xl", "xxl"), **kwargs):
    fig, grid = plt.subplots(n, m, figsize=size, squeeze=False, **kwargs)
    width, height = size
    fig.subplots_adjust(
        left=1.1 / width,
        right=0.98,
        bottom=0.92 / height,
        top=1 - 1.6 / height,
        hspace=0.36,
        wspace=0.23,
    )
    fig.text(0.028, 1 - 0.34 / height, title, size=17, weight="bold", color=INK)
    fig.text(0.029, 1 - 0.62 / height, note, size=10.4, color=GRAY)
    handles = [Line2D([], [], lw=2.4, color=COLORS[k], label=NAMES[k]) for k in keys]
    fig.legend(
        handles=handles,
        ncols=len(keys),
        frameon=False,
        bbox_to_anchor=(0.021, 1 - 0.93 / height),
        loc="center left",
        fontsize=11,
        labelcolor=INK,
    )
    for ax in grid.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=GRAY, labelsize=9.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe7ec", lw=0.8)
    return fig, grid


def save(fig, path, note):
    fig.text(0.03, 0.16 / fig.get_figheight(), note, color=GRAY, size=9.7)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def label(ax, name):
    ax.set_title(name, loc="left", color=INK, size=11.5, weight="bold", pad=10)


def cases(root, rows, keys=("prior", "xl", "xxl")):
    def panel(records):
        return {
            (r["run"], r["window"]): r
            for r in records
            if r["site"] == "separatrix" and r["metric"] == "exb_turb"
        }

    data = panel(rows)
    old = panel(load(Path(__file__).parent.parent / "E4b", "profiles"))
    ids = sorted({k[0] for k in data})
    if len(data) != 48 or len(ids) != 16 or data.keys() != old.keys():
        raise ValueError("Missing flux outcomes")
    fig, axes = canvas(
        "Separatrix particle transport in every validation run",
        "Turbulent E×B flux as a fraction of each run’s Gkeyll value. The dotted line marks half; the solid line marks agreement.",
        1,
        3,
        (13.5, 7.8),
        keys,
        sharey=True,
    )
    fig.subplots_adjust(left=0.195, wspace=0.10)
    captions = []
    for sid in ids:
        r = data[sid, "tail"]
        captions.append(
            f"{sid}     {float(r['kappa']):.1f}    {float(r['delta']):+.2f}    {float(r['power_MW']):g}"
        )
    for ax, (w, title) in zip(axes[0], WINDOWS.items(), strict=True):
        label(ax, title)
        for start in [0, 8]:
            ax.axhspan(start - 0.5, start + 3.5, color="#f3f6f9", zorder=-2)
        ax.axvline(1, color=INK, lw=1.1)
        ax.axvline(0.5, color=GRAY, ls=":", lw=1)
        for i, sid in enumerate(ids):
            v, prev = data[sid, w], old[sid, w]
            b = float(v["B"])
            if b <= 0 or not np.isclose(b, float(prev["B"]), rtol=1e-8):
                raise ValueError("Unmatched denominator")
            values = [float(prev["trained"] if k == "prior" else v[k]) / b for k in keys]
            ax.plot([min(values), max(values)], [i, i], color="#a4b7c4", lw=1.25, zorder=1)
            for k, x, dy in zip(keys, values, (-0.17, 0, 0.17), strict=True):
                ax.scatter(x, i + dy, s=37, color=COLORS[k], edgecolor="white", lw=0.6, zorder=2)
        ax.set_yticks(range(16), captions, fontfamily="monospace")
        ax.set_ylim(15.6, -0.6)
        ax.set_xticks(np.arange(0, 2.6, 0.5))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlim(-0.28, 2.68)
    fig.text(
        0.024, 1 - 1.47 / 7.8, "Run      κ       δ      MW", fontfamily="monospace", size=10, color=GRAY
    )
    save(
        fig,
        root / "cases.png",
        "Each row uses the same archived simulation for all fits. Cold windows share one uninterrupted forecast. The half-flux threshold is descriptive, not a physical pass.",
    )


def ion(root, rows, keys=("B", "xl", "xxl")):
    fig, axes = canvas(
        "Ion temperature across the separatrix",
        "κ = 1.8, δ = +0.60  ·  Outboard midplane  ·  Temperature relative to cell 10. D and H use the two marked shoulders, not fitted extrema.",
        3,
        2,
        (11.5, 9),
        keys,
        sharex=True,
    )
    for i, (w, window) in enumerate(WINDOWS.items()):
        for j, (sid, power) in enumerate((("00252", "0.1"), ("00254", "1"))):
            ax = axes[i, j]
            label(ax, f"{window}   /   {power} MW   ·   {sid}")
            rec = sorted(
                (
                    r
                    for r in rows
                    if r["window"] == w
                    and r["metric"] == "Ti"
                    and r["run"] == sid
                    and 4 <= int(r["cell"]) <= 17
                ),
                key=lambda r: int(r["cell"]),
            )
            if [int(v["cell"]) for v in rec] != list(range(4, 18)):
                raise ValueError("No ion profile")
            x = np.array([float(v["x_cm"]) for v in rec])
            ax.axvline(0, color=GRAY, lw=1, ls=":")
            ax.axhline(0, color=GRAY, lw=0.7)
            for k in keys:
                y = np.array([float(r[k] or "nan") for r in rec])
                y -= y[6]
                ax.plot(x, y, color=COLORS[k], lw=2, marker="o", ms=5, markevery=[1, 6, 11])
            ax.set_xticks([-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5])
            if not j:
                ax.set_ylabel("ΔTi (eV)", color=GRAY)
    fig.text(0.5, 0.058, "Distance from separatrix (cm)", ha="center", size=11, color=INK)
    save(
        fig,
        root / "holes.png",
        "Dots: cells 5, 10 and 15. H = Ti[15] − Ti[10]. The 1 MW final target has drift; its positive mean rebound is not a resolved detection.",
    )


def startup(root, rows, keys=("xl", "xxl"), traces=None):
    signs = {r["run"]: float(r["delta"]) > 0 for r in rows}
    if traces is None:
        traces = load(root, "traces")
    fields = (
        ("edge", "ne_rms", "Edge density RMS"),
        ("edge", "ne", "Edge density"),
        ("separatrix", "exb_turb", "Separatrix turbulent flux"),
    )
    fig, axes = canvas(
        "Autonomous startup by triangularity",
        "Medians across eight simulations per sign. Ratios compare ten successive 20 µs bins with the same Gkeyll bins; shading spans the middle 50%.",
        2,
        3,
        (13.5, 7.6),
        keys,
        sharex=True,
        sharey="col",
    )
    for j, (site, metric, title) in enumerate(fields):
        series = {}
        for r in traces:
            if r["site"] == site:
                series.setdefault((r["run"], r["model"]), []).append(float(r[metric]))
        for i, sign in enumerate([False, True]):
            ax = axes[i, j]
            label(ax, title + ("  ·  δ > 0" if sign else "  ·  δ < 0"))
            ids = sorted(sid for sid, s in signs.items() if s == sign)

            def blocks(key, ids=ids, series=series):
                return np.array([series[sid, key] for sid in ids]).reshape(8, 5, 10).mean(2)

            ref = blocks("truth")
            if not np.all(ref > 0):
                raise ValueError("Nonpositive reference")
            x = np.arange(200, 1001, 200)
            ax.axhline(1, color=INK, lw=1, ls=":")
            for k in keys:
                y = blocks(k) / ref
                q = np.quantile(y, [0.25, 0.5, 0.75], axis=0)
                ax.fill_between(x, q[0], q[2], color=COLORS[k], alpha=0.10, lw=0)
                ax.plot(x, q[1], lw=2, marker="o", ms=5, color=COLORS[k])
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_xticks(x)
    fig.text(0.5, 0.065, "End of 200 µs block", ha="center", size=11, color=INK)
    save(
        fig,
        root / "startup.png",
        "100% = archived value. The last block covers frames 401–500. It is not the jointly centered common-age window (frames 400–499).",
    )


def profiles(root, rows, w, contrast=False, keys=("B", "xl", "xxl")):
    key = "abs_delta" if contrast else "delta"
    data = [r for r in rows if r["window"] == w and float(r["power_MW"]) == 1]
    shapes = sorted({(float(r["kappa"]), float(r[key])) for r in data})
    fields = [
        ("ne", "Density\n10¹⁹ m⁻³", 1e-19),
        ("Te", "Electron T\neV", 1),
        ("Ti", "Ion T\neV", 1),
        ("ne_rel", "Density RMS\n%", 100),
        ("ne_skew", "Density\nskewness", 1),
        ("exb_turb", "Turbulent flux\n10²⁰ m⁻² s⁻¹", 1e-20),
        ("Qe", "Electron heat\nkW/m²", 0.001),
    ]
    title = "Triangularity contrasts" if contrast else "Radial profiles"
    fig, axes = canvas(
        title + "   /   " + WINDOWS[w],
        "1 MW  ·  Outboard midplane  ·  "
        + (
            "Positive minus negative δ at fixed κ and |δ|"
            if contrast
            else "Both signs of triangularity, both shape groups"
        ),
        len(fields),
        len(shapes),
        (10.7 if contrast else 14, 12),
        keys,
        sharex=True,
        sharey="row",
    )
    fig.subplots_adjust(left=0.143 if contrast else 0.113, wspace=0.10, hspace=0.22)
    for j, (kap, delta) in enumerate(shapes):
        label(axes[0, j], f"κ = {kap:.1f}    δ = " + (f"±{delta:.2f}" if contrast else f"{delta:+.2f}"))
        for i, (metric, name, factor) in enumerate(fields):
            ax = axes[i, j]
            p = sorted(
                (
                    r
                    for r in data
                    if float(r["kappa"]) == kap and float(r[key]) == delta and r["metric"] == metric
                ),
                key=lambda r: int(r["cell"]),
            )
            if [int(v["cell"]) for v in p] != list(range(1, 35)):
                raise ValueError("Missing radius")
            x = [float(r["x_cm"]) for r in p]
            ax.axvline(0, ls=":", lw=1, color=GRAY)
            if contrast or metric in ("ne_skew", "exb_turb", "Qe"):
                ax.axhline(0, lw=0.8, color="#a4b7c4")
            for k in keys:
                y = np.array([float(r[k] or "nan") for r in p]) * factor
                se = (
                    np.array(
                        [
                            float(r[k + "_se"] or "nan")
                            if r[k + "_short"] == "0" and r[k + "_drift"] == "0"
                            else np.nan
                            for r in p
                        ]
                    )
                    * factor
                )
                ax.fill_between(x, y - se, y + se, color=COLORS[k], alpha=0.10, lw=0)
                ax.plot(x, y, lw=1.7, color=COLORS[k])
            ax.set_xticks([-3, 0, 3, 6])
            if j == 0:
                ax.set_ylabel(
                    name, rotation=0, ha="right", va="center", color=GRAY, size=9.5, labelpad=9
                )
    fig.text(0.5, 0.042, "Distance from separatrix (cm)", ha="center", size=11, color=INK)
    save(
        fig,
        root / f"{w}-{'contrasts' if contrast else 'profiles'}.png",
        "Bands: ±1 block jackknife SE without drift or sampling flags. Missing values produce gaps. No clipping.",
    )


def plot(root):
    rows = load(root, "profiles")
    diff = load(root, "contrasts")
    cases(root, rows)
    ion(root, rows)
    startup(root, rows)
    for w in WINDOWS:
        profiles(root, rows, w)
        profiles(root, diff, w, True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    plot(cli.parse_args().root)
