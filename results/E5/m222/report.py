"""Render the M222 scorecard from the two public, eight-fit tables only."""

import argparse
import csv
from pathlib import Path

from results.E5 import scorecard_plots as style

LABELS = {
    "m222": "A   MSE",
    "mf-f": "F   Relative L2",
    "mf-g": "G   Radial MSE",
    "mf-h": "H   MSE + Var(T)",
    "mf-i": "I   MSE + ion heat",
    "mr-010": "λ 0.1   MSE + R",
    "mr-030": "λ 0.3   MSE + R",
    "mo-d": "D   λ 1   MSE + R",
}
SITES = [f"{s}_{k}" for s in ("cold", "warm") for k in ("edge", "separatrix", "sol")]


def read(root, kind):
    with (root / f"{kind}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [r["model"] for r in rows] != list(LABELS) or not all(
        int(r["step"]) == 400_000 and int(r["warm_mse_runs"]) == 16 for r in rows
    ):
        raise ValueError("Expected eight complete 400k validation panels")
    for key in SITES:
        counts = [int(r[key + "_runs"]) for r in rows]
        if min(counts) < 1 or max(counts) > 16 or kind == "matched" and len(set(counts)) > 1:
            raise ValueError("Wrong support")
    return rows


def sheet(n, title, caption):
    fig = style.sheet(n, title, caption)
    fig.texts[1].set_text(f"{n:02d}   /   02")
    return fig


def number(r, key, digits=6):
    value = style.number(r[key], digits)
    return value[1:] if value.startswith("0.") else value


def forecasts(rows):
    fig = sheet(
        1,
        "M222   /   Forecasts and physical checks",
        "Eight terminal fits   ·   identical initialization and draws   ·   400,000 one-step updates   ·   C4 B8   ·   3.2M targets each   ·   3,615,240 parameters",
    )
    metrics = [
        "validation_mse",
        "four_step_mse",
        "future_mse_8us",
        "warm_100step_mean_mse",
        "warm_200us_mse",
    ]
    minima = {key: min(float(r[key]) for r in rows) for key in metrics}

    def values(r):
        return [
            LABELS[r["model"]],
            r["ranks"],
            style.number(r["optimizer_h100h"], 2),
            number(r, "train_mse"),
            *(number(r, key) for key in metrics),
            "Yes" if r["beats_persistence"] == "True" else "No",
        ]

    def highlight(r, col):
        if 4 <= col <= 8 and float(r[metrics[col - 4]]) == minima[metrics[col - 4]]:
            return "best"
        return ""

    style.table(
        fig,
        rows,
        [
            "Fit",
            "GPUs",
            "H100·h",
            "Train",
            "Reset",
            "1–4 mean",
            "+8 µs",
            "1–100 mean",
            "+200 µs",
            "Beats copy",
        ],
        [22, 7, 9, 10, 10, 11, 10, 12, 10, 11],
        values,
        [(0, 4, "a   OPTIMIZATION"), (4, 7, "FULL VALIDATION MSE"), (7, 10, "WARM MSE   /   BASELINE")],
        highlight,
        height=0.234,
    )

    def physics(r):
        def frac(s):
            return f"{r[s + '_flux_within20']}/{r[s + '_flux_n']}"

        return [
            LABELS[r["model"]],
            r["cold_profiles"],
            r["cold_grid"],
            frac("cold"),
            r["cold_inward"],
            r["warm_profiles"],
            r["warm_grid"],
            frac("warm"),
            r["warm_stable"],
            r["warm_power_pass"] + "/21" if r["warm_power_resolved"] == "21" else "—",
            "Pass" if r["warm_eligible"] == "True" else "Fail",
        ]

    style.table(
        fig,
        rows,
        [
            "Fit",
            "Profiles",
            "Grid",
            "Γ ±20%",
            "Γ inward",
            "Profiles",
            "Grid",
            "Γ ±20%",
            "Stable",
            "Power",
            "Gate",
        ],
        [23, 9, 7, 9, 10, 9, 7, 9, 9, 9, 8],
        physics,
        [(0, 5, "b   COLD   /   FROM G₀"), (5, 11, "WARM   /   100 STEPS WITHOUT RESET")],
        top=0.411,
        height=0.234,
    )
    style.notes(
        fig,
        [
            "All 256 trajectories finished. Green = lowest validation MSE. Reset: +2 µs from observed history. Future: fourth prediction at +8 µs. Copy: persistence (0.160778).",
            "Profiles, grid and stable count runs out of 16. Γ: separatrix turbulent particle flux; fractions use measurable runs. Profile coverage is not physical validity.",
            "Warm gate: beat persistence, 16 stable and 21 power checks. Stable adds midplane checks to the grid limits. H lacks complete power data (—). No model qualifies.",
        ],
    )
    return fig


def sites(rows, shared):
    fig = sheet(
        2,
        "M222   /   Site errors",
        "Final 100 frames   ·   equal weight for electron density, electron and ion temperatures, turbulent particle flux and both conductive heat fluxes   ·   lower is better",
    )
    for index, data in enumerate((rows, shared)):
        fields = [s + "_site_error" for s in SITES]
        minima = [min(float(r[k]) for r in data) for k in fields]
        counts = [int(data[0][key + "_runs"]) for key in SITES]
        titles = ["Edge", "Separatrix", "SOL"] * 2
        if index:
            titles = [f"{k}  ·  {n}" for k, n in zip(titles, counts, strict=True)]

        def cells(r, index=index, fields=fields):
            result = [LABELS[r["model"]]]
            for k, key in zip(SITES, fields, strict=True):
                n = r[k + "_runs"]
                result.append(style.number(r[key], 4) + ("" if index or n == "16" else f" ({n})"))
            return result

        def highlight(r, col, index=index, fields=fields, minima=minima):
            if not col:
                return ""
            if not index and int(r[SITES[col - 1] + "_runs"]) != 16:
                return "partial"
            if index and float(r[fields[col - 1]]) == minima[col - 1]:
                return "best"
            return ""

        style.table(
            fig,
            data,
            ["Fit", *titles],
            [22, 12, 15, 12, 12, 15, 12],
            cells,
            [
                (0, 1, "b   SAME RUNS" if index else "a   ALL USABLE"),
                (1, 4, "COLD   /   G₀ ONLY"),
                (4, 7, "WARM   /   FOUR OBSERVED FRAMES"),
            ],
            highlight,
            top=0.411 if index else 0.747,
            height=0.234,
        )
    style.notes(
        fig,
        [
            "a   All usable simulations. Counts in parentheses if fewer than 16. A nonpositive density invalidates the radius-window, not the entire trajectory.",
            "b   All eight fits share the same simulations within each column. Headers give counts. Green = lowest matched error. No missing value is treated as zero.",
            "Divide each absolute error by that quantity’s mean absolute Gkeyll value over all 16 cases at that site and window. Average quantities, then runs. Errors are not percentages.",
        ],
    )
    return fig


def pages(root):
    rows = read(root, "available")
    yield forecasts(rows)
    yield sites(rows, read(root, "matched"))


def render(root):
    with style.PdfPages(
        root / "TCV-M222.pdf",
        metadata={"Title": "TCV · M222 objectives", "CreationDate": None, "ModDate": None},
    ) as pdf:
        for fig, name in zip(pages(root), ("forecasts", "sites"), strict=True):
            pdf.savefig(fig)
            fig.savefig(root / f"{name}.png", dpi=140)
            style.plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)
