"""Offline e5-ensemble scorecard. No trained weights, inference, or trajectory files."""

import argparse
import csv
from pathlib import Path

import numpy as np

from results.E5 import scorecard_plots as style

CONTROL = {
    "m222": "A · MSE",
    "mf-f": "F · Relative L2",
    "mf-i": "I · Ion heat",
    "mo-d": "D · Realizability",
}
METHODS = {"weights": "Weights", "stepwise": "Stepwise", "trajectory": "Trajectory"}
GROUPS = ("AD", "FD", "AFID")
LABELS = CONTROL | {f"{k}-{g}": f"{name} · {g}" for k, name in METHODS.items() for g in GROUPS}
SITES = [f"{s}_{k}" for s in ("cold", "warm") for k in ("edge", "separatrix", "sol")]


def load(root, key):
    with (root / f"{key}.csv").open() as stream:
        return list(csv.DictReader(stream))


def read(root, key):
    data = load(root, key)
    rows = {r["model"]: r for r in data}
    if rows.keys() != LABELS.keys() or len(data) != len(LABELS):
        raise ValueError("Wrong comparison roster")
    for r in rows.values():
        for site in SITES:
            count, error = int(r[site + "_runs"]), r[site + "_site_error"]
            if not 0 <= count <= 16 or bool(count) != bool(error):
                raise ValueError("Missing or inconsistent site count")
        if r["model"].startswith("trajectory-") and any(
            r[k] for k in ("validation_mse", "future_mse_8us", "warm_stable", "warm_eligible")
        ):
            raise ValueError("No field diagnostics for averaged statistics")
    return [rows[k] for k in LABELS]


def sheet(n, title, caption):
    fig = style.sheet(n, title, caption)
    fig.texts[1].set_text(f"{n:02d}   /   03")
    return fig


def fmt(v, digits):
    if v == "":
        return "—"
    x = float(v)
    if not np.isfinite(x):
        raise ValueError("Nonfinite statistic")
    return f"{x:.{digits}f}" if abs(x) < 10 else f"{x:.4g}"


def ratio(row, key):
    n = row[key + "_flux_n"]
    return f"{row[key + '_flux_within20']}/{n}" if int(n) else "—"


def overview(rows, amplitude):
    fig = sheet(
        1,
        "M222   /   Does averaging improve stability?",
        "A, F, I and D are frozen 400k fits. Equal weights in each group. All single-state forecasts start from the same validation inputs.",
    )
    end = {}
    for name in LABELS:
        values = [r["mse"] for r in amplitude if r["model"] == name and r["lead_us"] == "200"]
        end[name] = np.mean(np.array(values, float)) if len(values) == 16 and all(values) else ""
    metrics = ("validation_mse", "four_step_mse", "future_mse_8us")

    def entries(r):
        name = r["model"]
        gate = {"True": "Pass", "False": "Fail", "": "—"}[r["warm_eligible"]]
        state = [r[k] or "—" for k in ("cold_grid", "warm_grid", "warm_stable")]
        power = r["warm_power_pass"] + "/21" if r["warm_power_resolved"] == "21" else "—"
        return [
            LABELS[name],
            *(fmt(r[k], 6) for k in metrics),
            fmt(end[name], 4),
            *state,
            power,
            gate,
        ]

    def highlight(r, col):
        if 1 <= col <= 4:
            vals = end if col == 4 else {x["model"]: x[metrics[col - 1]] for x in rows}
            valid = [float(v) for v in vals.values() if v != ""]
            if vals[r["model"]] != "" and float(vals[r["model"]]) == min(valid):
                return "best"
        return ""

    style.table(
        fig,
        rows,
        [
            "Estimator",
            "Reset",
            "1–4 mean",
            "+8 µs",
            "+200 µs",
            "Cold",
            "Warm",
            "Stable",
            "Power",
            "Gate",
        ],
        [22, 10, 10, 10, 10, 7, 7, 8, 8, 7],
        entries,
        [
            (0, 1, "a   METHODS"),
            (1, 5, "STANDARDIZED MSE"),
            (5, 7, "GRID /16"),
            (7, 10, "WARM PHYSICS"),
        ],
        highlight,
        top=0.754,
        height=0.257,
    )

    def transport(r):
        counts = [r[k + "_profiles"] for k in ("cold", "warm")]
        errors = [fmt(r[k + "_qi_mae_kW_m2"], 3) for k in ("cold", "warm")]
        return [
            LABELS[r["model"]],
            *counts,
            ratio(r, "cold"),
            ratio(r, "warm"),
            *errors,
            r["cold_heating_pairs"] + "/4",
            fmt(r["cold_heating_eV"], 2),
        ]

    style.table(
        fig,
        rows,
        ["Estimator", "Cold", "Warm", "Cold", "Warm", "Cold", "Warm", "Pairs", "ΔTᵢ  /  eV"],
        [22, 9, 9, 9, 9, 10, 10, 8, 13],
        transport,
        [
            (0, 1, "b   TRANSPORT"),
            (1, 3, "PROFILES /16"),
            (3, 5, "Γ WITHIN 20%"),
            (5, 7, "Qᵢ MAE   /   kW m⁻²"),
            (7, 9, "HEATING"),
        ],
        top=0.404,
        height=0.257,
    )
    style.notes(
        fig,
        [
            "Green: lowest MSE. Warm gate: beat persistence, 16 stable runs and 21 power checks. A trajectory average predicts statistics only, so no field MSE or gate.",
            "Profiles require all 34 radii. Separatrix Γ and Qᵢ use supported runs only. Heating: 1 minus 0.1 MW at 800–998 µs. Gkeyll: +59.35 eV. Dashes are not zeros.",
            "Weights: average parameters once. Stepwise: average member outputs and feed back the mean. Trajectory: average signed diagnostics after independent rollouts.",
        ],
    )
    return fig


def sites(rows, matched):
    fig = sheet(
        2,
        "M222   /   Site errors and measurement gaps",
        "Final 100 frames. Cold: G₀ only. Warm: four observations before the window. Lower errors are better; counts are out of 16.",
    )
    for shared, group in enumerate((rows, matched)):
        widths = [22] + [13] * 6
        heads = ["Estimator", *(["Edge", "Separatrix", "SOL"] * 2)]
        if shared:
            for i, site in enumerate(SITES, 1):
                counts = {r[site + "_runs"] for r in group}
                if len(counts) != 1:
                    raise ValueError("Non-shared support")
                heads[i] += " · " + counts.pop()

        def entries(r, shared=shared):
            def measurement(k):
                n = r[k + "_runs"]
                return fmt(r[k + "_site_error"], 4) + (f" ({n})" if not shared and n != "16" else "")

            return [LABELS[r["model"]], *(measurement(k) for k in SITES)]

        def highlight(r, col, shared=shared, group=group):
            if col:
                k = SITES[col - 1]
                if not shared and r[k + "_runs"] != "16":
                    return "partial"
                if shared and r[k + "_site_error"]:
                    v = float(r[k + "_site_error"])
                    if v == min(float(x[k + "_site_error"]) for x in group):
                        return "best"
            return ""

        style.table(
            fig,
            group,
            heads,
            widths,
            entries,
            [
                (0, 1, "b   SAME CASES" if shared else "a   ALL USABLE"),
                (1, 4, "COLD ERRORS"),
                (4, 7, "WARM ERRORS"),
            ],
            highlight,
            top=0.404 if shared else 0.754,
            height=0.257,
        )
    style.notes(
        fig,
        [
            "a   Parentheses: fewer than 16 cases. A nonpositive density blocks a radius-window. Trajectory averages require every member. No missing-value replacement.",
            "b   Match all 13 estimators independently per site and window. Header counts give shared support. Green: lowest shared error. For two-model support use pairs.csv.",
            "Normalize absolute errors by the 16-run mean absolute Gkeyll value at that site. Average nₑ, Tₑ, Tᵢ, turbulent Γ and conductive Qₑ and Qᵢ equally, then runs.",
        ],
    )
    return fig


def dynamics(amplitude, validity):
    fig = sheet(
        3,
        "M222   /   Fluctuations during warm prediction",
        "Does averaging remove invalid cells at the cost of turbulent power? Compare only estimators that produce fields.",
    )
    xt = [2, 8, 64, 100, 200]
    models = [n for n in LABELS if not n.startswith("trajectory-")]
    fields = ["phi_retained_rms", "ne_retained_rms", "Tpar_e_bad_per_frame", "ne_bad_per_frame"]
    names = [
        "a    Potential RMS / Gkeyll",
        "b    Electron density RMS / Gkeyll",
        "c    Nonpositive T∥e cells / frame",
        "d    Nonpositive nₑ cells / frame",
    ]
    for i, (metric, title) in enumerate(zip(fields, names, strict=True)):
        ax = fig.add_axes([0.219 + 0.375 * (i % 2), 0.52 if i < 2 else 0.17, 0.322, 0.264])
        ax.set_title(title, fontsize=14, fontfamily=style.SERIF, color=style.INK, loc="left", pad=9)
        ax.set_facecolor(style.BG)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=10, colors=style.SLATE)
        if i < 2:
            ax.axvline(1, color=style.RUST, lw=1.2, ls="--", zorder=1)
        step = "lead_us" if i < 2 else "first_step"
        anchors = [xt[0], xt[-1]] if i < 2 else [1, 51]
        for j, model in enumerate(models):
            data = [v for v in (amplitude if i < 2 else validity) if v["model"] == model]
            pair = []
            for lead in anchors:
                vals = [float(v[metric]) for v in data if int(v[step]) == lead and v[metric]]
                pair.append(
                    (float(np.median(vals)) if i < 2 else float(np.mean(vals)))
                    if len(vals) == 16
                    else np.nan
                )
            ax.plot(pair, [j, j], lw=1.1, color=style.RULE)
            for a, x in enumerate(pair):
                ax.plot(
                    x,
                    j,
                    marker="o" if not a else "D",
                    ms=5,
                    mfc=style.BG if not a else style.TEAL,
                    mec=style.SLATE if not a else style.TEAL,
                    clip_on=False,
                )
            if any(not np.isfinite(x) for x in pair):
                ax.text(
                    1.015,
                    j,
                    "gap",
                    transform=ax.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    fontsize=9,
                    color=style.RUST,
                )
        ax.set_ylim(len(models) - 0.4, -0.6)
        ax.set_yticks(
            range(len(models)),
            [LABELS[m] for m in models] if not i % 2 else [""] * len(models),
            family=style.MONO,
        )
        ax.grid(axis="x", color=style.RULE, alpha=0.7, lw=0.5)
        ax.set_xlim(left=0)
        if i >= 2:
            ax.set_xscale("asinh", linear_width=1)
            hi = ax.get_xlim()[1]
            ax.set_xticks([x for x in (0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000) if x <= hi])
            ax.xaxis.set_major_formatter("{x:g}")
    style.notes(
        fig,
        [
            "Open circle: first prediction (+2 µs). Diamond: +200 µs for a–b; mean of steps 51–100 for c–d. A missing marker means incomplete coverage across 16 runs.",
            "a–b   Median ratio of binormal fluctuation RMS to Gkeyll at the same time. Dashed line = 1. Amplitude agreement does not imply phase or transport agreement.",
            "c–d   Mean cells per frame per run. Inverse hyperbolic sine scale retains zeros. Density and temperature failures count separately.",
        ],
    )
    return fig


def render(root):
    available, matched = read(root, "available"), read(root, "matched")
    amplitude, validity = load(root, "amplitude"), load(root, "validity")
    pages = {
        "forecasts": overview(available, amplitude),
        "sites": sites(available, matched),
        "dynamics": dynamics(amplitude, validity),
    }
    with style.PdfPages(
        root / "TCV-ensemble.pdf",
        metadata={"CreationDate": None, "ModDate": None, "Title": "E5 · e5-ensemble"},
    ) as pdf:
        for name, fig in pages.items():
            pdf.savefig(fig)
            fig.savefig(root / f"{name}.png", dpi=145)
            style.plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    render(cli.parse_args().root)
