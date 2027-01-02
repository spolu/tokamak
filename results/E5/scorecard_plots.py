"""Render the E5 comparison from fits.csv alone; no private data, inference or network."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from scipy.stats import spearmanr

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

INK = "#172f45"
SLATE = "#475f70"
TEAL = "#007267"
RUST = "#ab4816"
RULE = "#cad6da"
BG = "#fdfdfa"
MONO = "DejaVu Sans Mono"
SERIF = "DejaVu Serif"
STARTS = ("cold", "warm")
SITES = ("edge", "separatrix", "sol")
COLORS = {
    "MSE": "#17649b",
    "Relative L2": TEAL,
    "RMSE": "#a54b1e",
    "MAE": "#8c4a91",
    "MSE + R": "#6156ae",
    "Radial MSE": "#825e00",
    "MSE + TV": "#c9335c",
    "MSE + Qi": "#548114",
}


def number(v, n=5):
    return f"{float(v):.{n}f}" if v != "" else "—"


def sheet(page, title, subtitle):
    f = plt.figure(figsize=(16.7, 11.4), facecolor=BG)
    f.text(
        0.036,
        0.948,
        "E5     /     TCV MILLER SCAN      •      TRAIN 220     /     VALIDATION 16",
        family=MONO,
        size=11,
        color=TEAL,
    )
    f.text(0.964, 0.948, f"{page:02d}   /   04", ha="right", family=MONO, color=SLATE, size=11)
    f.text(0.035, 0.888, title, family=SERIF, size=26, color=INK)
    f.text(0.036, 0.848, subtitle, size=12.4, color=SLATE)
    f.text(
        0.036,
        0.024,
        "Gkeyll TCV Miller scan   /   Hoffmann et al.   /   doi:10.5281/zenodo.20146930    ·    doi:10.1088/1741-4326/ae4eff",
        color=SLATE,
        size=9.6,
    )
    f.text(
        0.964,
        0.024,
        "FAFT ZERO-SHIFT    /    ONE SEED    /    NO TEST RUNS",
        ha="right",
        family=MONO,
        color=SLATE,
        size=9,
    )
    return f


def notes(fig, lines):
    for i, line in enumerate(lines):
        fig.text(0.037, 0.129 - 0.022 * i, line, size=10.6, color=SLATE)


def table(fig, rows, heads, widths, cells, groups, highlights=None, *, top=0.747, height=0.574):
    boundary = 0.036 + 0.928 * np.r_[0, np.cumsum(widths) / np.sum(widths)]
    h = height / len(rows)
    texts = []
    for a, b, name in groups:
        fig.text(
            (boundary[a] + boundary[b]) / 2,
            top + 0.055,
            name,
            color=TEAL,
            fontsize=11,
            family=MONO,
            ha="center",
        )
        fig.add_artist(
            Line2D(
                [boundary[a] + 0.004, boundary[b] - 0.004],
                [top + 0.046, top + 0.046],
                transform=fig.transFigure,
                lw=0.95,
                color=TEAL,
            )
        )
    for j, key in enumerate(heads):
        x = (boundary[j] + boundary[j + 1]) / 2
        t = fig.text(x, top + 0.023, key, ha="center", va="center", color=SLATE, fontsize=10.7)
        texts.append((j, t))
    for i, r in enumerate(rows):
        y = top - (i + 0.5) * h
        if i % 2 == 0:
            fig.add_artist(
                Rectangle(
                    (0.036, y - h / 2), 0.928, h, transform=fig.transFigure, color="#eef3f3", lw=0
                )
            )
        for j, value in enumerate(cells(r)):
            x = (boundary[j] + boundary[j + 1]) / 2
            state = highlights(r, j) if highlights else ""
            c = {"best": TEAL, "partial": RUST}.get(state, INK)
            if state == "best":
                fig.add_artist(
                    Rectangle(
                        (boundary[j] + 0.001, y - h * 0.47),
                        boundary[j + 1] - boundary[j] - 0.002,
                        h * 0.94,
                        transform=fig.transFigure,
                        color="#d1eee4",
                        lw=0,
                    )
                )
            t = fig.text(
                x if j else boundary[0] + 0.004,
                y,
                str(value),
                family=MONO,
                ha="center" if j else "left",
                va="center",
                fontsize=10.2 if j else 10.1,
                color=c,
                weight="bold" if state == "best" else "normal",
            )
            texts.append((j, t))
    for y in (top, top - len(rows) * h):
        fig.add_artist(Line2D([0.036, 0.964], [y, y], transform=fig.transFigure, color=RULE, lw=1))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for j, t in texts:
        bb = t.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        if bb.x0 < boundary[j] or bb.x1 > boundary[j + 1]:
            raise ValueError((j, t.get_text(), "column overflow"))
        if bb.height >= h:
            raise ValueError((t.get_text(), "row overflow"))


def forecasts(rows):
    fig = sheet(
        1,
        "Forecasts from observed histories",
        f"{len(rows)} completed fits, ordered by full one-step validation MSE. All columns use the terminal checkpoint, not a different checkpoint for each horizon.",
    )

    def cells(r):
        return [
            r["model"],
            r["name"],
            f"{int(r['parameters']) / 1e6:.2f}",
            f"C{r['context']} B{r['batch']}",
            r["ranks"],
            f"MSE + {float(r['auxiliary_coefficient']):g}R" if r["loss"] == "MSE + R" else r["loss"],
            r["sampling"],
            f"{int(r['step']) // 1000}k",
            number(r["optimizer_gpu_h"], 1),
            *[number(r[k], 6) for k in metrics[:4]],
            number(r[metrics[4]], 4),
        ]

    metrics = ["train_mse", "validation_mse", "four_step_mse", "lead_8us_mse", "warm_200us_mse"]
    best = {j: min(float(r[k]) for r in rows if r[k]) for j, k in enumerate(metrics, 9)}

    def flag(r, j):
        if j >= 9 and r[metrics[j - 9]] and float(r[metrics[j - 9]]) == best[j]:
            return "best"

    table(
        fig,
        rows,
        [
            "Run",
            "Model",
            "M params",
            "C / B",
            "Ranks",
            "Loss",
            "Draws",
            "Steps",
            "GPU·h",
            "Train",
            "Valid",
            "Mean 1–4",
            "+8 µs",
            "+200 µs",
        ],
        [20, 10, 9, 8, 6, 12, 9, 7, 8, 10, 10, 10, 10, 9],
        cells,
        [(0, 3, "ARCHITECTURE"), (3, 9, "TRAINING"), (9, 11, "RESET MSE"), (11, 14, "FUTURE MSE")],
        flag,
    )
    notes(
        fig,
        [
            "C = history frames. B = global batch. 85/10/5 = ordinary draws / first 100 targets / first 20. GPU·h counts optimizer work on H100s, not the whole job.",
            "R = realizability. TV = log temperature variance. Qi = signed ion heat. These auxiliary losses apply only during training. See fits.csv for the exact coefficients.",
            "Standardized MSE over nine fields, averaged equally over simulations. Reset: 173,963 training and 12,144 validation origins. Mean 1–4 and +8 µs: 12,096 validation origins.",
            "+200 µs: the last frame of one 100-step warm rollout per simulation, not a full scan. Green marks the column minimum. See fits.csv for full precision and best-reset steps.",
        ],
    )
    return fig


def sites(rows):
    fig = sheet(
        2,
        "Six errors per model, with measurement coverage",
        "Cold starts use only frame zero. Warm starts use the last observed history before the same final 100 frames. Lower error is better.",
    )
    keys = [f"{w}_{s}" for w in STARTS for s in SITES]

    def cells(r):
        return [
            r["model"],
            number(r["validation_mse"], 6),
            *[f"{number(r[k + '_site_error'], 4)} {r[k + '_runs']:>2}/16" for k in keys],
        ]

    def flag(r, j):
        if j < 2:
            return ""
        k = keys[j - 2]
        if r[k + "_runs"] != "16":
            return "partial"
        if float(r[k + "_site_error"]) == min(
            float(x[k + "_site_error"]) for x in rows if x[k + "_runs"] == "16"
        ):
            return "best"

    table(
        fig,
        rows,
        ["Run", "Valid MSE", *(["Edge", "Separatrix", "SOL"] * 2)],
        [22, 12, 16, 16, 16, 16, 16, 16],
        cells,
        [(0, 2, "FORECAST"), (2, 5, "COLD    /    FINAL 100"), (5, 8, "WARM    /    FINAL 100")],
        flag,
    )
    notes(
        fig,
        [
            "Each entry is a mean normalized absolute error and the number of measurable runs. Green: lowest with 16/16 coverage. Rust: incomplete coverage, not directly comparable.",
            "At each site, scale each absolute error by the mean absolute Gkeyll value over all 16 cases. Average nₑ, Tₑ, Tᵢ, turbulent Γ, Qₑ and Qᵢ equally, then average the usable runs.",
            "Midplane cells 5 / 12 / 26. A nonpositive density anywhere in 100 frames × 24 binormal cells blocks the site. No zeros substituted. See site-errors.md for matched subsets.",
        ],
    )
    return fig


def diagnostics(rows):
    fig = sheet(
        3,
        "Physical checks beyond forecast error",
        "Grid and full-profile counts are out of 16. Flux and heat columns count matches or reversals over measurable separatrix windows.",
    )

    grid_passes = sum(int(r["cold_grid"]) for r in rows)

    def ratio(r, start, key):
        n = r[start + "_flux_n"]
        return r[start + "_" + key] + "/" + n if int(n) else "—"

    def cells(r):
        return [
            r["model"],
            r["cold_grid"],
            r["cold_profiles"],
            ratio(r, "cold", "flux_within20"),
            ratio(r, "cold", "inward"),
            ratio(r, "cold", "qi_sign"),
            f"{float(r['cold_heating_eV']):+.1f}" if r["cold_heating_eV"] else "—",
            r["warm_grid"],
            r["warm_profiles"],
            ratio(r, "warm", "flux_within20"),
            ratio(r, "warm", "qi_sign"),
            r["warm_stable"],
            r["warm_power_pass"] + "/21" if r["warm_power_resolved"] == "21" else "—",
            "Pass" if r["warm_eligible"] == "True" else "Fail",
        ]

    table(
        fig,
        rows,
        [
            "Run",
            "Grid",
            "Profiles",
            "Γ ±20%",
            "Γ < 0",
            "Qᵢ sign",
            "ΔTᵢ eV",
            "Grid",
            "Profiles",
            "Γ ±20%",
            "Qᵢ sign",
            "Stable",
            "Power",
            "Gate",
        ],
        [22, 6, 9, 9, 8, 8, 9, 6, 9, 9, 8, 8, 8, 7],
        cells,
        [(0, 1, "MODEL"), (1, 7, "COLD"), (7, 14, "WARM")],
        lambda r, j: "best" if j == 13 and r["warm_eligible"] == "True" else "",
    )
    notes(
        fig,
        [
            "Grid: whole-trajectory admissibility. Profiles: all 34 final midplane radii usable. Γ: turbulent electron particle flux. Qᵢ: conductive ion heat flux. Signs include small values.",
            "Cold ΔTᵢ: 1 minus 0.1 MW, averaged over four shapes at 800–998 µs. Gkeyll +59.35 eV. Missing pairs give a dash; no replacement. These are diagnostic, not significance tests.",
            f"Stable adds midplane and density-ratio checks. Warm gate: all 16 stable, reset below persistence, 21/21 power checks (dash if unresolved). Cold grid passes: {grid_passes}/{16 * len(rows)}.",
        ],
    )
    return fig


def association(rows):
    fig = sheet(
        4,
        "Does low one-step error carry over to free runs?",
        "Each point is one fitted model. Spearman ρ compares model ranks, not individual simulations. Positive values mean lower MSE tends to accompany lower site error.",
    )
    axes = fig.subplots(2, 3, sharex=True, sharey="row")
    fig.subplots_adjust(left=0.085, right=0.97, top=0.74, bottom=0.209, hspace=0.46, wspace=0.13)
    legend = [
        Line2D([], [], marker="o", ms=7, color=c, ls="", label=name)
        for name, c in COLORS.items()
        if any(r["loss"] == name for r in rows)
    ]
    legend.append(
        Line2D(
            [], [], marker="o", ms=7, mfc=BG, mec=SLATE, ls="", label="Fewer than 16 usable simulations"
        )
    )
    fig.legend(
        handles=legend,
        frameon=False,
        ncol=len(legend),
        handlelength=1,
        columnspacing=1.35,
        loc="upper left",
        bbox_to_anchor=(0.027, 0.834),
        fontsize=11,
    )
    stats = []
    for i, w in enumerate(STARTS):
        for j, s in enumerate(SITES):
            ax = axes[i, j]
            key = w + "_" + s
            ax.set_facecolor(BG)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color=RULE, lw=0.7)
            ax.tick_params(length=0, pad=6, colors=SLATE)
            ax.set_axisbelow(True)
            points = [
                (
                    float(r["validation_mse"]) * 1e3,
                    float(r[key + "_site_error"]),
                    r[key + "_runs"] == "16",
                    r["loss"],
                )
                for r in rows
                if r[key + "_site_error"]
            ]
            for x, y, ok, loss in points:
                ax.scatter(
                    x,
                    y,
                    s=56,
                    edgecolors=COLORS[loss],
                    facecolors=COLORS[loss] if ok else BG,
                    linewidths=1.5,
                    zorder=3,
                    alpha=0.88,
                )
            correlations = []
            for complete in (False, True):
                xy = np.array([(x, y) for x, y, ok, _ in points if ok or not complete])
                rho = float(spearmanr(*xy.T).statistic)
                correlations.append(rho)
                stats.append(
                    {
                        "start": w,
                        "site": s,
                        "support": "complete" if complete else "available",
                        "models": len(xy),
                        "spearman": rho,
                    }
                )
            ax.set_title(
                f"({chr(97 + i * 3 + j)})  {w.title()} · {s.title() if s != 'sol' else 'SOL'}",
                loc="left",
                size=14,
                family=SERIF,
                color=INK,
                pad=13,
            )
            ax.text(
                1,
                1.065,
                f"n {len(points)}  ρ {correlations[0]:+.2f}",
                ha="right",
                transform=ax.transAxes,
                family=MONO,
                size=12,
                color=INK,
            )
            ax.set_xticks([2.5, 3, 4, 5, 7, 10])
            ax.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:g}"))
            ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
            ax.set_yticks([0.2, 0.5, 1, 2, 5, 10] if not i else [0.06, 0.1, 0.2, 0.4, 0.6, 1])
            ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:g}"))
            ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
            if not j:
                ax.set_ylabel("Site error · log scale", color=INK, fontsize=11)
            if i:
                ax.set_xlabel("Validation MSE (×10⁻³)", color=INK, labelpad=9, fontsize=11)
            xmin, xmax = 2.1, 13
            lo, hi = (0.18, 13) if not i else (0.05, 1.3)
            if not all(xmin < x < xmax and lo < y < hi for x, y, _, _ in points):
                raise ValueError("Update shared plot limits before displaying new endpoints")
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(lo, hi)
    notes(
        fig,
        [
            "Both axes use log scales. Hollow points have partial coverage. Omit a fit only where no simulation supports the site. n counts plotted fits.",
            "The fits share data and a seed. Architecture, history, training draws, batch and optimizer budgets vary. The relationships do not isolate a training-loss effect.",
            "The cold SOL includes a large MAE outlier. Signed temperatures and fluxes are retained. See correlations.csv for the 16/16 coverage comparison.",
        ],
    )
    return fig, stats


def render(root):
    with (root / "fits.csv").open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: float(r["validation_mse"]))
    mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "text.color": INK})
    with PdfPages(
        root / "TCV-E5.pdf",
        metadata={"CreationDate": None, "ModDate": None, "Title": "E5 · TCV validation scorecard"},
    ) as pdf:
        for func in (forecasts, sites, diagnostics, association):
            f = func(rows)
            if func is association:
                f, stats = f
                with (root / "correlations.csv").open("w", newline="") as stream:
                    w = csv.DictWriter(stream, fieldnames=stats[0], lineterminator="\n")
                    w.writeheader()
                    w.writerows(stats)
            pdf.savefig(f)
            f.savefig(root / (func.__name__ + ".png"), dpi=145)
            plt.close(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)
