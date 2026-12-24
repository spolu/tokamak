"""Reduce authenticated, private XXL measurements to aggregate diagnostics only."""

import argparse
import json
from pathlib import Path

import numpy as np
import xxl_diagnostics as diag
from forecast.exports import cohort

from results.E5.grid.curves import N, admissibility, read, write

ROOT = Path(__file__).parent
FULL = ("Gkeyll_B", "Gkeyll_A", "XXL_1040k", "XXL_1600k")
MATCHED = ("truth_1MW", "reset_1MW", "free_1MW")


def losses(rows):
    p = np.array([v["log_power"] for v in rows])
    f = np.array([v["signed"] for v in rows])
    if (
        p.shape != (len(rows), 3, 3)
        or f.shape != (len(rows), 3)
        or not np.isfinite(p).all()
        or not np.isfinite(f).all()
    ):
        raise ValueError("Missing power or flux terms")
    power, flux = np.square(p).mean((1, 2)), np.square(f).mean(1)
    np.testing.assert_allclose(power, [v["power"] for v in rows], atol=0)
    np.testing.assert_allclose(flux, [v["flux"] for v in rows], atol=0)
    return {
        "power": power.mean(),
        "flux": flux.mean(),
        "power_median": np.median(power),
        "flux_median": np.median(flux),
        **{f"power_{k}": np.mean(p[:, i] ** 2) for i, k in enumerate(diag.SIGNALS)},
        **{f"flux_{k}": np.mean(f[:, i] ** 2) for i, k in enumerate(diag.SITES)},
        **{f"signed_{k}": np.mean(f[:, i]) for i, k in enumerate(diag.SITES)},
    }


def checkpoints(points, ids, limits):
    if set(points) != {str(i) for i in range(1, 41)} or len(set(ids)) != 16:
        raise ValueError("Expected the full warm sweep")
    results = []
    for i in range(1, 41):
        rows = points[str(i)]
        if [v["sid"] for v in rows] != ids:
            raise ValueError("Wrong checkpoint support")
        passed, mse, by_field = admissibility(rows, {"grid_fraction_limit": limits})
        fractions = np.mean([r["counts"] for r in rows], axis=0) / N
        results.append(
            {
                "step": i * 10_000,
                "targets": i * 40_000,
                "runs": len(rows),
                "rescored_native": sum(v["recalculated"] for v in rows),
                "grid_pass": passed,
                "correction": mse,
                "electron": sum(by_field[::2]),
                "ion": sum(by_field[1::2]),
                **dict(zip(diag.VIOLATIONS, fractions, strict=True)),
                **losses(rows),
            }
        )
    return results


def prefixes(name, rows):
    lead = np.array([v["lead"] for v in rows])
    for end, group in zip(diag.ENDS, zip(*(v["prefix"] for v in rows), strict=True), strict=True):
        if any(v["end"] != end for v in group):
            raise ValueError("Wrong prefix")
        sse = np.mean([v["sse"] for v in group], axis=0) / (9 * (N // 100) * end)
        ratios = np.median([v["band_ratios"] for v in group], axis=0)
        yield {
            "group": name,
            "runs": len(rows),
            "frames": end,
            "us": 2 * end,
            "correction": sse.sum(),
            "electron": sse[::2].sum(),
            "Tpar_e": lead[:, :end, 2].mean() / (N // 100),
            "Tperp_e": lead[:, :end, 4].mean() / (N // 100),
            **losses(group),
            **{
                f"sep_{key}": np.median([v[key][1] for v in group])
                for key in ("rho", "ref_rho", "flux_values", "ref_flux", "vr_power_ratio")
            },
            **{
                f"sep_{channel}_{band}": ratios[j, i, 1]
                for i, channel in enumerate(("ne", "vr"))
                for j, band in enumerate(("modes1_3", "modes4_12"))
            },
        }


def detail(name, rows, limits, tails):
    def stack(k):
        return np.array([v[k] for v in rows])

    lead, radius = stack("lead"), stack("radius")
    counts = lead.sum(axis=1)
    np.testing.assert_array_equal(counts, radius.sum(axis=2))
    np.testing.assert_array_equal(counts.sum(0)[2:], [v["count"] for v in tails])
    np.testing.assert_array_equal(stack("epar_negative_ev").sum(0), tails[0]["at_least"])
    failures = counts / N > limits
    yield (
        "overview",
        {
            "group": name,
            "runs": len(rows),
            "samples": len(rows) * N,
            "grid_pass": int((~failures.any(axis=1)).sum()),
            **{f"fail_{key}": failures[:, i].sum() for i, key in enumerate(diag.VIOLATIONS)},
            **dict(zip(diag.VIOLATIONS, counts.sum(0), strict=True)),
            "epar_outside_30": radius[:, 2, 30:].sum(),
            "epar_cell35": radius[:, 2, 35].sum(),
            "epar_same_cell": stack("same_cell")[:, 2].sum(),
            "epar_same_position": stack("same_position")[:, 2].sum(),
            "epar_m2_nonpositive": stack("epar_m2_nonpositive").sum(),
            "epar_n_below_1pct": stack("epar_n_below_1pct").sum(),
            "first_epar_above_rate": (lead[:, 0, 2] / (N // 100) > limits[2]).sum(),
            **{
                f"snapshot_{key}": np.mean([v["instantaneous"][key] for v in rows])
                for key in ("power", "flux")
            },
        },
    )
    for key, group in zip(diag.VIOLATIONS[2:], tails, strict=True):
        yield (
            "severity",
            {
                "group": name,
                "field": key,
                "count": group["count"],
                **dict(zip(("p50_eV", "p90_eV", "p99_eV", "max_eV"), group["quantiles"], strict=True)),
                **{f"ge_{k}eV": v for k, v in zip(diag.THRESHOLDS, group["at_least"], strict=True)},
            },
        )
    for factor, values in zip(diag.AMPLITUDES, stack("amplitudes").mean(axis=0) / N, strict=True):
        yield (
            "amplitude",
            {"group": name, "factor": factor, **dict(zip(diag.VIOLATIONS[::2], values, strict=True))},
        )
    for ix, values in enumerate(radius.mean(0).T / (N // 36)):
        yield "radius", {"group": name, "cell": ix, **dict(zip(diag.VIOLATIONS, values, strict=True))}
    for t, values in enumerate(lead.mean(0) / (N // 100), 1):
        yield (
            "time",
            {"group": name, "frame": t, "us": 2 * t, **dict(zip(diag.VIOLATIONS, values, strict=True))},
        )
    for key in ("ne", "M2par_e", "M2perp_e"):
        obs = [v["outer"][key] for v in rows]
        yield (
            "boundary",
            {
                "group": name,
                "field": key,
                **{
                    field: np.mean([r[field] for r in obs])
                    for field in ("mean", "bias", "first_bias", "mse")
                },
                "runs_negative_bias": sum(r["bias"] < 0 for r in obs),
                "nonpositive_fraction": np.mean([r["below"] for r in obs]) / (N // 36),
            },
        )


def export(source, dest):
    q = json.loads(source.read_bytes())
    ids = [c.sid for c in cohort("validation")]
    paired = [c.sid for c in cohort("validation") if c.power == 1]
    limits = np.asarray(q["limits"])
    rows = checkpoints(q["points"], ids, limits)
    grid = {
        int(v["step"]): v
        for v in read(ROOT.parent / "grid/curves.csv")
        if v["model"] == "xxl-1.6m" and v["mode"] == "warm"
    }
    for v in rows:
        other = grid[v["step"]]
        np.testing.assert_allclose(v["correction"], float(other["correction_mse"]), rtol=1e-12)
        if v["grid_pass"] != int(other["grid_pass"]):
            raise ValueError("Grid screen changed")
    tables = {
        "checkpoints": rows,
        "scale": [
            {"cell": k, "training_median_abs_flux": s}
            for k, s in zip(diag.SITES, q["scale"], strict=True)
        ],
    }
    for name in (*FULL, *MATCHED):
        values = q["blocks"][name]
        cases = ids if name in FULL else paired
        if set(values) != set(cases):
            raise ValueError("Window support")
        records = [values[sid] for sid in cases]
        windows = list(prefixes(name, records))
        tables.setdefault("prefixes", []).extend(windows)
        if name.startswith("XXL_"):
            i = 26 if name == "XXL_1040k" else 40
            for key in ("power", "flux", "correction", "electron", "Tpar_e", "Tperp_e"):
                np.testing.assert_allclose(windows[-1][key], rows[i - 1][key], rtol=1e-11)
        for table, row in detail(name, records, limits, q["tails"][name]):
            tables.setdefault(table, []).append(row)
    dest.mkdir(exist_ok=True, parents=True)
    for name, vals in tables.items():
        write(dest / (name + ".csv"), vals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=ROOT)
    args = parser.parse_args()
    export(args.source, args.dest)
