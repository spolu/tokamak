"""A–E or factorial A/C/D/E scorecard from public aggregates. No new forecasts or replays."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from results.E5 import scorecard_plots as report

ROOT = Path(__file__).resolve().parent
MODELS = {
    "m222": ("A   222", "#405673"),
    "m122": ("B   122", "#8e7754"),
    "mo-c": ("C   O222", "#007b75"),
    "mo-d": ("D   222 + R", "#a54679"),
    "mo-e": ("E   O222 + R", "#c74c00"),
}
KEYS = [w + "_" + s for w in report.STARTS for s in report.SITES]


def read(name):
    with (ROOT / name).open() as stream:
        return [r for r in csv.DictReader(stream) if r.get("model", r.get("run")) in MODELS]


def collect(*, acde=False):
    names = [name for name in MODELS if not acde or name != "m122"]
    fits = [r for r in read("../scorecard/fits.csv") if r["model"] in names]
    if sorted(r["model"] for r in fits) != sorted(names):
        raise ValueError("Expected one terminal record per selected fit")
    fits.sort(key=lambda r: list(MODELS).index(r["model"]))
    for r in fits:
        if (r["step"], r["best_step"], r["context"], r["batch"], r["sampling"]) != (
            "400000",
            "400000",
            "4",
            "8",
            "85/10/5",
        ):
            raise ValueError("Unexpected endpoint or sampling policy")
        r["label"], r["color"] = MODELS[r["model"]]
    # The original matched flag includes models outside A–E. Recompute it per column.
    observations = read("site-errors-by-run.csv")
    matched = {}
    roster = None
    for key in KEYS:
        start, site = key.split("_")
        window = "tail" if start == "cold" else "warm"
        values = []
        for r in fits:
            part = [
                o
                for o in observations
                if (o["model"], o["site"], o["window"]) == (r["model"], site, window)
            ]
            ids = [o["run"] for o in part]
            if roster is None:
                roster = ids
            if len(ids) != 16 or len(set(ids)) != 16 or ids != roster:
                raise ValueError("Different validation roster")
            if any(bool(o["gap"]) == bool(o["site_error"]) for o in part):
                raise ValueError("Inconsistent site support")
            v = np.array([float(o["site_error"]) if o["site_error"] else np.nan for o in part])
            if np.isfinite(v).sum() != int(r[key + "_runs"]):
                raise ValueError("Different site coverage")
            np.testing.assert_allclose(np.nanmean(v), float(r[key + "_site_error"]), rtol=1e-12)
            values.append(v)
        panel = np.stack(values)
        shared = np.isfinite(panel).all(axis=0)
        matched[key] = (int(shared.sum()), panel[:, shared].mean(axis=1) if shared.any() else None)
    return fits, matched


def chart(fig, rect, title, *, grid="y"):
    ax = fig.add_axes(rect, facecolor=report.BG)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=report.RULE, linewidth=0.65)
    ax.tick_params(length=0, pad=6, colors=report.SLATE, labelsize=10)
    ax.set_title(title, loc="left", family=report.SERIF, size=15, color=report.INK, pad=12)
    return ax


def forecasts(fits):
    acde = len(fits) == 4
    fig = report.sheet(
        1,
        "A · C · D · E   /   Overlap and realizability"
        if acde
        else "A–E   /   Forecasts from observed histories",
        "C has the lowest error at every forecast lead. At +8 µs, overlap reduces MSE by 9.4% without the penalty (A → C) and 3.8% with it (D → E)."
        if acde
        else "B has the lowest mean error through +8 µs. C is close at similar cost. Their fourth-step wins split 8–8 across the 16 validation simulations.",
    )
    metrics = ["train_mse", "validation_mse", "four_step_mse", "lead_8us_mse", "warm_200us_mse"]
    best = [min(float(r[k]) for r in fits) for k in metrics]
    report.table(
        fig,
        fits,
        [
            "Fit",
            "Parameters",
            "C / B",
            "Loss",
            "GPU·h",
            "Train",
            "Valid",
            "Mean 1–4",
            "+8 µs",
            "+200 µs",
        ],
        [17, 15, 10, 11, 10, 12, 12, 12, 12, 12],
        lambda r: [
            r["label"],
            f"{int(r['parameters']):,}",
            "C4 B8",
            r["loss"],
            report.number(r["optimizer_gpu_h"], 2),
            *[report.number(r[k], 6) for k in metrics],
        ],
        [
            (0, 2, "M   /   SIX BLOCKS"),
            (2, 5, "TRAINING"),
            (5, 7, "RESET MSE"),
            (7, 9, "FUTURE MSE"),
            (9, 10, "WARM"),
        ],
        lambda r, j: "best" if j >= 5 and float(r[metrics[j - 5]]) == best[j - 5] else "",
        height=0.175,
    )
    scans = [r for r in read("progress.csv") if r["scope"] == "full"]
    for j, (metric, title) in enumerate(
        (("reset", "a   Validation reset  /  +2 µs"), ("lead4", "b   Fourth prediction  /  +8 µs"))
    ):
        ax = chart(fig, [0.082 + j * 0.477, 0.25, 0.394, 0.224], title)
        for r in fits:
            part = sorted((s for s in scans if s["run"] == r["model"]), key=lambda s: int(s["step"]))
            steps = [int(s["step"]) // 1000 for s in part]
            if steps != list(range(50, 401, 50)):
                raise ValueError("Missing full scan")
            values = [float(s[metric]) for s in part]
            np.testing.assert_allclose(values[-1], float(r[metrics[1 if not j else 3]]), rtol=1e-12)
            ax.plot(steps, values, color=r["color"], lw=1.8, marker="o", ms=4.2, label=r["label"])
        ax.set_xticks(steps)
        ax.set_xlabel("Optimizer updates (thousands)", labelpad=5)
        ax.set_ylabel("Standardized MSE")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center right",
        bbox_to_anchor=(0.969, 0.533),
        ncol=len(fits),
        frameon=False,
        fontsize=10,
    )
    report.notes(
        fig,
        [
            "A and D use 2×2×2 patches. C and E overlap radial pairs. R adds a moment-realizability penalty to training only. Green marks the column minimum."
            if acde
            else "222 and 122 are native patch dimensions. O222 overlaps radial pairs. R adds the moment-realizability penalty during training only. Green marks the column minimum.",
            "All fits: width 192, four history slots, batch eight, 400k updates, 3.2M targets. Draws: 85% ordinary, 10% first 100 and 5% first 20. GPU·h excludes evaluation and staging.",
            "Train / Valid: 173,963 / 12,144 reset origins. Mean 1–4 and +8 µs: 12,096 origins. +200 µs: last frame of one warm replay per simulation. All use terminal weights.",
        ],
    )
    return fig


def sites(fits, matched):
    fig = report.sheet(
        2,
        "Six site errors   /   Coverage changes the comparison",
        "The upper table uses all measurable runs for each fit. The lower table compares identical runs within each column. Lower is better.",
    )
    for i, top in enumerate((0.747, 0.404)):

        def cells(r, shared=i):
            out = [r["label"], report.number(r["validation_mse"], 6)]
            for k in KEYS:
                if shared:
                    n, values = matched[k]
                    value = values[fits.index(r)] if n else ""
                else:
                    n, value = int(r[k + "_runs"]), r[k + "_site_error"]
                out.append(f"{report.number(value, 4)}  {n:>2}/16")
            return out

        def flag(r, j, shared=i):
            if j < 2:
                return ""
            key = KEYS[j - 2]
            if shared:
                n, values = matched[key]
                return "best" if n and values[fits.index(r)] == values.min() else ""
            return "partial" if r[key + "_runs"] != "16" else ""

        report.table(
            fig,
            fits,
            ["Fit", "Valid MSE", *(["Edge", "Separatrix", "SOL"] * 2)],
            [16, 12, 17, 17, 17, 17, 17, 17],
            cells,
            [
                (0, 2, "MATCHED RUNS" if i else "ALL USABLE RUNS"),
                (2, 5, "COLD    /    FINAL 100"),
                (5, 8, "WARM    /    FINAL 100"),
            ],
            flag,
            top=top,
            height=0.19,
        )
    fig.text(
        0.036,
        0.512,
        "Across the 14 shared cold SOL runs, D and A differ by only 0.0021. A leads at the cold separatrix."
        if len(fits) == 4
        else "Only seven cold SOL simulations support all five fits. On these seven, D has the lowest mean SOL error.",
        family=report.SERIF,
        size=14,
    )
    report.notes(
        fig,
        [
            "Each score averages six absolute differences (nₑ, Tₑ, Tᵢ, turbulent Γ, conductive Qₑ and Qᵢ), each divided by its mean absolute Gkeyll reference across all 16 cases.",
            "Equal weights for quantities and runs. Midplane cells 5 / 12 / 26. Any nonpositive density in the 100 × 24 samples invalidates that site. No zero substitution.",
            "Rust: fewer than 16 usable simulations. Green: lowest matched mean. Validation MSE always uses all 16 cases. The final window is identical for cold and warm starts.",
        ],
    )
    return fig


def physics(fits):
    fig = report.sheet(
        3,
        "Physical checks   /   Warm gains, cold failures",
        "D has complete profiles and 13 warm particle-flux matches. E passes the warm grid check most often. No fit passes the warm screen or any cold grid check.",
    )

    def cells(r):
        out = [r["label"]]
        for start in report.STARTS:
            out.extend(r[start + suffix] for suffix in ("_grid", "_profiles"))
            n = r[start + "_flux_n"]
            out.extend(
                r[start + suffix] + "/" + n if int(n) else "—"
                for suffix in ("_flux_within20", "_qi_sign")
            )
            if start == "cold":
                out.append(f"{float(r['cold_heating_eV']):+.2f}" if r["cold_heating_eV"] else "—")
        return out + [
            r["warm_stable"],
            r["warm_power_pass"] + "/21" if r["warm_power_resolved"] == "21" else "—",
        ]

    group = ["Grid", "Profiles", "Γ ±20%", "Qᵢ sign"]
    report.table(
        fig,
        fits,
        ["Fit", *group, "ΔTᵢ eV", *group, "Stable", "Power"],
        [16, 7, 9, 10, 9, 10, 7, 9, 10, 9, 9, 9],
        cells,
        [(0, 1, "MODEL"), (1, 6, "COLD START"), (6, 12, "WARM START")],
        height=0.175,
    )
    violations = read("physics/validity.csv")
    for j, (step, title) in enumerate(
        (("1", "a   First warm prediction"), ("51", "b   Warm steps 51–100"))
    ):
        ax = chart(fig, [0.077 + j * 0.473, 0.25, 0.403, 0.215], title, grid="x")
        for y, r in enumerate(fits):
            part = [v for v in violations if v["model"] == r["model"] and v["first_step"] == step]
            if len(part) != 16 or any(v["complete"] != "1" for v in part):
                raise ValueError("Incomplete warm measurements")
            value = np.mean([float(v["Tpar_e_bad_per_frame"]) for v in part])
            ax.barh(y, value, height=0.56, color=r["color"])
            ax.annotate(
                f"{value:.1f}",
                (value, y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                family=report.MONO,
            )
        ax.set_xlim(0, 205 if len(fits) == 4 else 395)
        ax.set_yticks(range(len(fits)), [r["label"][0] for r in fits])
        ax.invert_yaxis()
        ax.set_xlabel("Nonpositive T∥e cells per frame per run", labelpad=6)
    report.notes(
        fig,
        [
            "Grid and complete profiles are counts out of 16. Grid: whole trajectory. Profile: positive densities at all 34 interior midplane radii in the final window.",
            "Γ and Qᵢ: turbulent particle flux within 20% and conductive ion heat sign at the separatrix. ΔTᵢ: 1 minus 0.1 MW, four matched shapes, 800–998 µs. Gkeyll +59.35 eV.",
            "Stable adds midplane and density-ratio checks. Eligibility needs all 16 stable, all 21 power checks and reset below persistence. A dash means insufficient support.",
        ],
    )
    return fig


def association(fits):
    fig = report.sheet(
        4,
        "Does lower reset MSE predict lower site error?",
        "Each point is one fit. Spearman ρ compares the four ranks using all available measurements. A positive ρ means that the two errors tend to move together."
        if len(fits) == 4
        else "Each point is one fit. Spearman ρ compares the five ranks using all available measurements. A positive ρ means that the two errors tend to move together.",
    )
    x = np.array([float(r["validation_mse"]) * 1000 for r in fits])
    for j, k in enumerate(KEYS):
        row, col = divmod(j, 3)
        title = ["Edge", "Separatrix", "SOL"][col]
        ax = chart(
            fig,
            [0.079 + col * 0.309, 0.538 - row * 0.301, 0.256, 0.205],
            f"({chr(97 + j)})   {['Cold', 'Warm'][row]} · {title}",
        )
        y = np.array([float(r[k + "_site_error"]) for r in fits])
        ax.text(
            1,
            1.075,
            f"ρ {spearmanr(x, y).statistic:+.2f}",
            transform=ax.transAxes,
            ha="right",
            family=report.MONO,
            fontsize=12,
        )
        for r, u, v in zip(fits, x, y, strict=True):
            color = r["color"]
            left = r["model"] in ("m222", "m122", "mo-c")
            ax.scatter(
                u,
                v,
                s=61 if left else 35,
                facecolor=color if r[k + "_runs"] == "16" else report.BG,
                edgecolor=color if left or r[k + "_runs"] != "16" else report.BG,
                lw=1.5 if left or r[k + "_runs"] != "16" else 0.75,
            )
            ax.annotate(
                r["label"][0],
                (u, v),
                xytext=(-8 if left else 7, 0),
                ha="right" if left else "left",
                textcoords="offset points",
                color=color,
                va="center",
                family=report.MONO,
                weight="bold",
                size=11,
            )
        ax.set_xlim(4.23, 5.04)
        ax.set_xticks([4.3, 4.5, 4.7, 4.9])
        ax.set_ylim((0.12, 0.40) if row else (0.32, 1.09))
        if not col:
            ax.set_ylabel("Site error", labelpad=8)
        if row:
            ax.set_xlabel("Validation MSE (×10⁻³)", labelpad=6)
    report.notes(
        fig,
        [
            "Filled points: 16 usable runs. Hollow points: partial coverage. See page 2 for the matched comparison. Axes are shared within each row, not between cold and warm.",
            "On matched runs the penalty raises cold Separatrix Error on 222 (A → D) and overlap (C → E). Warm Separatrix Error falls on 222 but rises on overlap."
            if len(fits) == 4
            else "A and D use 222. C and E overlap radial pairs. B uses 122. The penalty raises cold Separatrix Error in both matched comparisons: A → D and C → E.",
            "Four related fits, one seed each. Ranks are descriptive only. No test cases were used. All results come from the same 400k endpoints."
            if len(fits) == 4
            else "Five related fits, one seed each. Ranks are descriptive only. No test cases were used. All results come from the same 400k endpoints.",
        ],
    )
    return fig


def pages(*, acde=False):
    fits, matched = collect(acde=acde)
    report.mpl.rcParams.update(
        {"pdf.fonttype": 42, "font.family": "DejaVu Sans", "text.color": report.INK}
    )
    yield forecasts(fits)
    yield sites(fits, matched)
    yield physics(fits)
    yield association(fits)


def render(dest, *, acde=False):
    title = "TCV · M fits A, C, D and E" if acde else "TCV · M fits A–E"
    with report.PdfPages(dest, metadata={"Title": title, "CreationDate": None, "ModDate": None}) as pdf:
        for fig in pages(acde=acde):
            pdf.savefig(fig)
            report.plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--acde", action="store_true", help="Use only the 2×2 architecture × penalty comparison"
    )
    args = parser.parse_args()
    render(args.dest, acde=args.acde)
