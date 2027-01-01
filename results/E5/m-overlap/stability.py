"""Post-hoc A/C/D/E stability diagnostics. Reads verified replay summaries, never weights."""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
from forecast import exports
from freerun import startup_metrics

from results.E5 import site_errors
from results.E5.grid.curves import load, write

compare = import_module("results.E5.m-overlap.compare")
require = compare.require
MODELS = (compare.A, compare.C, compare.D, compare.E)


def warm_arrays(warm):
    require(warm["steps"] == 100 and not warm["failure"], "Incomplete warm trajectory")
    counts = np.asarray(warm["validity"]["by_lead_and_x"])
    lead = warm["horizon"]["leads"][0]
    errors = np.asarray(lead["radial_mse"])
    require(lead["lead_us"] == 2 and errors.shape == (9, 36), "Wrong first lead")
    require(counts.shape == (100, 6, 36) and ((0 <= counts) & (counts <= 384)).all(), "Counts")
    require(np.isfinite(errors).all() and (errors >= 0).all() and errors.sum() > 0, "MSE")
    np.testing.assert_allclose(errors.mean(axis=1), lead["mse"], rtol=1e-12)
    np.testing.assert_allclose(counts.mean(axis=(0, 2)) / 384, warm["validity"]["fraction"], rtol=1e-12)
    return counts, errors


def cold_bias(archive, reference, sid):
    require(tuple(archive["channels"]) == startup_metrics.TRACE, "Trace order")
    require(list(site_errors.SITES) == [5, 12, 26], "Site order")
    target = archive["truth_trace"]
    prediction = archive["cold_trace"]
    np.testing.assert_array_equal(reference.setdefault(sid, target), target)
    require(len(prediction) == len(target) - 1 >= 499, "Incomplete cold trajectory")
    # Model row zero predicts G1. Only compare complete 50-frame intervals.
    te = startup_metrics.TRACE.index("Te")
    residual = prediction[99:499, 1, te] - target[100:500, 1, te]
    return residual.reshape(8, 50).mean(axis=1)


def parity(by_x, first=13, last=27):
    """Pooled odd count versus adjacent even interpolation; also compare within runs."""
    odd = np.arange(first, last + 1, 2)
    a = by_x[:, odd].sum(axis=1)
    b = (by_x[:, odd - 1] + by_x[:, odd + 1]).sum(axis=1) / 2
    return a.sum(), b.sum(), int((a > b).sum())


def analyze(model, counts, errors, biases, group):
    # kappa=1.8, delta=+0.60, all four powers. This split is exploratory.
    ne, temp = counts[:, :, 0], counts[:, :, 2]
    by_x = temp.sum(axis=1)
    first = temp[:, 0]
    a, b, wins = parity(by_x)
    require(b > 0 and ne.sum() > 0 and first.sum() > 0, "Undefined share")
    row = {
        "model": model,
        "first_mse_outer6_share": errors[:, :, -6:].sum() / errors.sum(),
        "first_Tpar_e_outer6": first[:, -6:].sum(),
        "first_Tpar_e_total": first.sum(),
        "warm_Tpar_e_odd": a,
        "warm_Tpar_e_adjacent": b,
        "warm_odd_higher_runs": wins,
        "warm_ne_group": ne[group].sum(),
        "warm_ne_total": ne.sum(),
        "warm_ne_group_last50_per_frame": ne[group, 50:].sum(axis=2).mean(),
        "warm_Tpar_e_last50_per_frame": temp[:, 50:].sum(axis=2).mean(),
        "warm_Tpar_e_group_last50_per_frame": temp[group, 50:].sum(axis=2).mean(),
        "warm_Tpar_e_other_last50_per_frame": temp[~group, 50:].sum(axis=2).mean(),
    }
    rows = []

    def series(metric, starts, width, values, n):
        for start, v in zip(starts, values, strict=True):
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "runs": n,
                    "first": start,
                    "last": start + width - 1,
                    "mean": v,
                }
            )

    series(
        "warm_Tpar_e_per_frame",
        range(1, 101, 10),
        10,
        temp.sum(axis=2).reshape(16, 10, 10).mean(axis=(0, 2)),
        16,
    )
    series("warm_Tpar_e_per_radius_frame", range(36), 1, temp.mean(axis=(0, 1)), 16)
    series(
        "group_warm_ne_per_frame",
        range(1, 101, 10),
        10,
        ne[group].sum(axis=2).reshape(4, 10, 10).mean(axis=(0, 2)),
        4,
    )
    require(np.isfinite(biases[group]).all(), "Incomplete four-power temperature bin")
    series("group_cold_Te_bias_eV", range(100, 500, 50), 50, biases[group].mean(axis=0), 4)
    return row, rows


def reduce(roots):
    scores, _, _ = compare.reduce(*roots)
    sources = {m: src for src, runs in zip(roots, compare.ROSTERS, strict=True) for m in runs}
    return reduce_verified(scores, {model: sources[model] for model in MODELS})


def reduce_verified(scores, sources):
    """Use actual terminal scores and a common validation group for each verified model."""
    cases = exports.cohort("validation")
    group = np.array([c.kappa == 1.8 and c.delta == 0.6 for c in cases])
    require(
        len(cases) == 16
        and group.sum() == 4
        and {c.power for c in cases if c.kappa == 1.8 and c.delta == 0.6} == {0.1, 0.5, 1, 5},
        "Wrong validation geometry",
    )
    full = {r["run"]: r for r in scores if r["scope"] == "full"}
    clocks, references, summary, series = {}, {}, [], []
    for model, src in sources.items():
        # Validates hashes of each physics report and metric archive, replay checkpoint and clocks.
        site_errors.endpoint(src, model, cases, full[model], clocks)
        measurements = []
        for c in cases:
            record = load(src / model / "physics" / f"{c.sid}.json")
            require(not record["cold"]["failure"] and record["cold"]["first"] == 1, "Cold start")
            counts, errors = warm_arrays(record["windows"]["warm"])
            with np.load(src / model / "metrics" / f"{c.sid}.npz", allow_pickle=False) as archive:
                bias = cold_bias(archive, references, c.sid)
            measurements.append((counts, errors, bias))
        row, lines = analyze(model, *map(np.stack, zip(*measurements, strict=True)), group)
        summary.append(row)
        series.extend(lines)
    return summary, series


def plot(rows, path, *, models=MODELS, labels=compare.LABELS):
    import matplotlib.pyplot as plt

    axis = import_module("results.E5.m-overlap.replay_plots").axis
    ink = compare.INK
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), facecolor="#fdfdfa")
    fig.subplots_adjust(left=0.084, right=0.965, top=0.817, bottom=0.157, hspace=0.59, wspace=0.23)
    fig.text(0.048, 0.942, "Moment validity and thermal drift", family="serif", fontsize=22, color=ink)
    fig.text(
        0.048,
        0.896,
        "a–b   All 16 validation simulations.     c–d   κ 1.8, δ +0.60 only · four powers from 0.1 to 5 MW.",
        color=ink,
        fontsize=11,
    )
    panels = [
        (
            "warm_Tpar_e_per_frame",
            "a   Warm · nonpositive parallel electron temperature",
            "Cells / frame / run",
            "Forecast lead (µs)",
        ),
        (
            "warm_Tpar_e_per_radius_frame",
            "b   Warm · same violations by radial cell",
            "Cells / radius / frame / run",
            "Radial index · SOL before outer six cells",
        ),
        (
            "group_warm_ne_per_frame",
            "c   Warm · nonpositive electron density",
            "Cells / frame / run",
            "Forecast lead (µs)",
        ),
        (
            "group_cold_Te_bias_eV",
            "d   Cold · separatrix electron temperature",
            "Model − Gkeyll (eV)",
            "Simulation age (µs)",
        ),
    ]
    for j, (ax, (key, title, unit, xlabel)) in enumerate(zip(axes.flat, panels, strict=True)):
        axis(ax, title, unit)
        ax.set_xlabel(xlabel, color=ink, labelpad=6)
        if j == 1:
            ax.set_xticks(range(12, 30, 2))
            for i in range(13, 30, 2):
                ax.axvspan(i - 0.45, i + 0.45, color="#eef2f5", zorder=0)
        if j == 3:
            ax.axhline(0, color="#8fa0ad", lw=1)
        for m, marker in zip(models, "os^Dv"[: len(models)], strict=True):
            label, color = labels[m]
            part = [r for r in rows if r["model"] == m and r["metric"] == key]
            x = np.array([r["first"] + r["last"] for r in part])
            y = np.array([r["mean"] for r in part])
            if j == 1:
                x, y = x[12:30] / 2, y[12:30]
            ax.plot(x, y, marker=marker, ms=4.5, color=color, lw=1.9, label=label)
        if j != 3:
            ax.set_ylim(bottom=0)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center right",
        bbox_to_anchor=(0.975, 0.95),
        frameon=False,
        ncol=4,
        labelcolor=ink,
    )
    fig.text(
        0.05,
        0.062,
        "Warm: 10-step means in a and c; full 100 steps in b. Gray bands mark odd cells, the second position in fixed radial pairs.",
        color=ink,
        fontsize=10,
    )
    fig.text(
        0.05,
        0.035,
        "Cold: 50-frame means from 200 to 998 µs. Points at bin centers. One seed per fit. Geometry and odd/even comparisons are exploratory.",
        color=ink,
        fontsize=10,
    )
    fig.savefig(path, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controls", "ce", "df", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    summary, series = reduce((args.controls, args.ce, args.df))
    args.out.mkdir(exist_ok=False)
    write(args.out / "stability.csv", summary)
    write(args.out / "stability-series.csv", series)
    plot(series, args.out / "stability.png")
