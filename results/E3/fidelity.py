"""E3-3 full matched scorecards, then E3-4 screening using the frozen E3-1 rules."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from forecast.data import FIELDS, GRID
from forecast.exports import cohort, digest
from freerun import diagnostics, fidelity, inputs, rules, setup
from freerun.fidelity import read

from e0 import floor, reference

from .free_runs import groups, summarize

HERE = Path(__file__).parent
OUT = HERE / "fidelity"
LEADS = (*diagnostics.LEADS_US, 200)
SITES = reference.LOCATIONS
CHANNELS = reference.POSITIVE
GKEYLL = "gkeyll-A"
COMPACT = (GKEYLL, "axial-m-200k", "fno-200k", "local-200k", "afno-200k", "faft-zero-xl-1m")
METRICS = (
    ("Te", 1),
    ("Ti", 1),
    ("ne", 1e-19),
    ("Te_rms", 1),
    ("ne_rms", 1e-19),
    ("Qe", 1e-6),
    ("Qi", 1e-6),
    ("Gammae", 1e-22),
    ("E_y", 1),
    ("ne_tau_us", 1),
    ("ne_length_m", 1e3),
    ("ne_pdf", 1e-19),
    ("ne_extreme", 100),
)


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            if row.keys() != rows[0].keys():
                raise ValueError("Inconsistent output schema")
            if not all(np.isfinite(v) for v in row.values() if isinstance(v, float)):
                raise ValueError("Nonfinite aggregate")
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})


def check_validity(rec, limits):
    """Rebuild failure flags, including missing transport support, from cell counts."""
    v = rec["validity"]
    grid = np.asarray(v["by_lead_and_x"])
    plane = np.asarray(v["plane_by_lead_and_radius"])
    if grid.shape != (100, 6, 36) or plane.shape != (100, 6, 3):
        raise ValueError("Invalid count support")
    for arr, max_count in ((grid, GRID[1] * GRID[2]), (plane, GRID[1])):
        if arr.dtype.kind not in "iu" or arr.min() < 0 or arr.max() > max_count:
            raise ValueError("Invalid count")
    if (plane > grid[..., [5, 12, 26]]).any():
        raise ValueError("Midplane outside grid")
    fraction = grid.sum(axis=(0, 2)) / (inputs.STEPS * np.prod(GRID))
    np.testing.assert_array_equal(fraction, v["fraction"])
    counts = plane.sum(axis=(0, 2))
    np.testing.assert_array_equal(counts, v["plane_counts"])
    first = np.flatnonzero(grid.any(axis=(1, 2)))
    if v["first_invalid_lead"] != (int(first[0]) + 1 if first.size else None):
        raise ValueError("Changed first invalid lead")
    flags = []
    if np.any(fraction > limits["grid_fraction_limit"]):
        flags.append("grid")
    if np.any(counts > limits["plane_count_limit"]):
        flags.append("midplane")
    if counts[:2].any():
        flags.append("undefined_density_ratio")
    elif rec["pair"] is None:
        flags.append("nonfinite_diagnostic")
    if rec["failures"] != flags or (counts[:2].any() and rec["pair"] is not None):
        raise ValueError("Inconsistent stability decision")


def load_panel(scores, evidence, limits):
    files, index, refs = fidelity.evidence(evidence)
    receipt = read(scores / "scores.json")
    if (
        receipt["setup"] != digest(setup.FREEZE)
        or receipt["receipt"] != fidelity.RECEIPT
        or receipt["files"].keys() != index.keys()
    ):
        raise ValueError("Incomplete score receipt")
    panel = {}
    for name in inputs.endpoints():
        panel[name] = {}
        for case in cohort("validation"):
            sid = case.sid
            k = f"{name}/{sid}.npz"
            path = scores / name / (sid + ".json")
            if digest(path) != receipt["files"][k]:
                raise ValueError("Changed private result")
            row = read(path)
            if (row["sid"], row["checkpoint"], row["source"]) != (sid, name, files[k]["sha256"]):
                raise ValueError("Wrong trajectory")
            # This receipt has 224 numerical completions. A physical failure is not a stop.
            f = row["forecast"]
            if (
                index[k]["failure"]
                or not f["complete"]
                or [r["lead_us"] for r in f["leads"]] != list(range(2, 201, 2))
            ):
                raise ValueError("Unexpected trajectory support")
            crossings = [
                diagnostics.first_crossing(c)
                for c in zip(*(x["correlation"] for x in f["leads"]), strict=True)
            ]
            if crossings != f["correlation_crossings"] or len(crossings) != 9:
                raise ValueError("Incorrect forecast horizon")
            check_validity(row, limits)
            panel[name][sid] = row
    summarize(refs)  # Verify all three E0 A/B tables, including flags and unresolved cells.
    return panel, refs


def quantiles(values):
    if not values or None in values:
        return None, None
    return tuple(np.quantile(values, [0.5, 0.9]).tolist())


def crossings(values):
    counts = {
        k: sum(x["status"] == k for x in values)
        for k in ("crossed", "not_reached", "undefined", "truncated")
    }
    if sum(counts.values()) != len(values) or any(
        (x["lead_us"] is None) != (x["status"] != "crossed") for x in values
    ):
        raise ValueError("Invalid crossing")
    med, p90 = quantiles([x["lead_us"] for x in values])
    return dict(counts, median_us=med, p90_us=p90)


def horizon(rows, key, out):
    forecasts = [r["forecast"] for r in rows]
    for j, field in enumerate(FIELDS):
        hits = [f["correlation_crossings"][j] for f in forecasts]
        ref = [f["gkeyll_crossings"][j] for f in forecasts]
        out["crossings"].append(
            dict(key, field=field, **crossings(hits), gkeyll_median_us=crossings(ref)["median_us"])
        )
    for us in LEADS:
        series = [f["leads"][us // 2 - 1] for f in forecasts]
        radial = np.asarray([r["radial_mse"] for r in series])
        mse = np.asarray([r["mse"] for r in series])
        if radial.shape != (len(rows), len(FIELDS), GRID[0]):
            raise ValueError("Incomplete radial coverage")
        np.testing.assert_allclose(radial.mean(axis=2), mse, rtol=2e-13, atol=0)
        for j, field in enumerate(FIELDS):
            corr = [r["correlation"][j] for r in series]
            rms = [r["retained_rms"][j] for r in series]
            med, high = quantiles(mse[:, j].tolist())
            out["horizon"].append(
                dict(
                    key,
                    lead_us=us,
                    field=field,
                    mse=mse[:, j].mean(),
                    median_mse=med,
                    p90_mse=high,
                    rho_n=len(rows) - corr.count(None),
                    median_rho=quantiles(corr)[0],
                    median_gkeyll_rho=quantiles([r["gkeyll"][j] for r in series])[0],
                    rms_n=len(rows) - rms.count(None),
                    median_rms_ratio=quantiles(rms)[0],
                )
            )
        for x, vector in enumerate(radial.mean(axis=0).T):
            out["radial"].append(
                dict(
                    key,
                    lead_us=us,
                    cell=x,
                    mean9=vector.mean(),
                    **dict(zip(FIELDS, vector, strict=True)),
                )
            )


def validity(name, rows, out, limits):
    for case in cohort("validation"):
        r = rows[case.sid]
        state = r["validity"]
        first = state["first_invalid_lead"]
        grid = np.array(state["by_lead_and_x"])
        plane = np.array(state["plane_by_lead_and_radius"])
        flags = r["failures"]
        row = {
            "checkpoint": name,
            "group": case.group,
            "run": case.sid,
            "first_invalid_us": 2 * first if first else None,
            "grid_fail": int("grid" in flags),
            "plane_fail": int("midplane" in flags),
            "physical_pair": int(r["pair"] is not None),
            "failures": ";".join(flags),
        }
        for j, label in enumerate(CHANNELS):
            row[f"grid_{label}"] = grid[:, j].sum()
            row[f"grid_fail_{label}"] = int(state["fraction"][j] > limits["grid_fraction_limit"][j])
            row[f"plane_fail_{label}"] = int(state["plane_counts"][j] > limits["plane_count_limit"][j])
            for k, site in enumerate(SITES):
                row[f"{site}_{label}"] = plane[:, j, k].sum()
        out["validity"].append(row)
    grid = np.array([r["validity"]["by_lead_and_x"] for r in rows.values()])
    out["invalid_support"].extend(support(grid, name))


def support(grid, name):
    """Sum samples over runs, retaining radial position or time in the window."""
    if grid.shape != (16, inputs.STEPS, len(CHANNELS), GRID[0]):
        raise ValueError("Incomplete invalid-state support")
    for axis, matrix in [("cell", grid.sum(axis=(0, 1)).T), ("lead_us", grid.sum(axis=(0, 3)))]:
        for i, vector in enumerate(matrix):
            yield {
                "checkpoint": name,
                "axis": axis,
                "index": i if axis == "cell" else 2 * i + 2,
                **dict(zip(CHANNELS, vector, strict=True)),
            }


def aggregates(pairs, ids, baseline):
    """No resolved-only medians. A blocked physical comparison stays in the denominator."""
    if set(pairs) != set(ids):
        raise ValueError("Missing outcomes")
    available = {sid: p for sid, p in pairs.items() if p is not None}
    if available:
        agg = floor.aggregate(available, ids=list(available))
    else:
        agg = {s: {k: {"n": 0} for k in values} for s, values in baseline.items()}
    if len(available) < len(ids):
        for metrics in agg.values():
            for cell in metrics.values():
                cell["median_p90"] = None
    return agg


def power(row, side, metric):
    value = row[side][metric]
    return float(np.sum(value)) if metric.startswith("E_") else value**2


def comparisons(pairs, key, base, limits, out):
    ids = list(pairs)
    agg = aggregates(pairs, ids, base)
    measures = rules.variability(agg, base, limits["reference"])
    for site, metrics in measures.items():
        for metric, stats in metrics.items():
            v = stats["model"]
            median, high = v["median_p90"] or (None, None)
            train = stats["training"]["median_p90"] or (None, None)
            ab = stats["baseline"]["median_p90"] or (None, None)
            out["physics"].append(
                dict(
                    key,
                    site=site,
                    metric=metric,
                    n=v["n"],
                    median=median,
                    p90=high,
                    ab_median=ab[0],
                    ab_p90=ab[1],
                    ratio=stats["ratio"],
                    train_median=train[0],
                    train_p90=train[1],
                    sampling=v.get("inconclusive_pairs"),
                    drift=v.get("drift_pairs"),
                    inconclusive=int(stats["inconclusive"]),
                )
            )
    for site in SITES:
        rows = [p[site] for p in pairs.values() if p is not None]
        complete = len(rows) == len(ids)
        for flux in rules.FLUX:
            a, b = (np.array([r[side][flux] for r in rows]) for side in "AB")
            scale = limits["flux_scale"][site][flux]
            out["transport"].append(
                dict(
                    key,
                    site=site,
                    flux=flux,
                    n=len(rows),
                    scale=scale,
                    signed_left_median=np.median(a) if complete else None,
                    signed_B_median=np.median(b) if complete else None,
                    median_bias=np.median(a - b) if complete else None,
                    below=int((a < b).sum()) if complete else None,
                    same_sign=int((np.sign(a) == np.sign(b)).sum()) if complete else None,
                    scaled_mae=np.mean(abs(a - b)) / scale if complete else None,
                )
            )
        for metric in (
            *rules.POWER,
            *(f"E_{axis}_{band}" for axis in "yt" for band in ("low", "mid", "high")),
        ):
            values = [(power(r, "A", metric), power(r, "B", metric)) for r in rows]
            ratios = [a / b for a, b in values if min(a, b) > 0 and np.isfinite([a, b]).all()]
            resolved = len(ratios) == len(ids)
            err = float(np.median(np.abs(np.log(ratios)))) if resolved else None
            tolerance = limits["power_log_tolerance"][site].get(metric)
            if resolved and tolerance is not None:
                np.testing.assert_allclose(
                    err, np.median([rules.power_error(r, metric) for r in rows]), rtol=1e-11, atol=1e-14
                )
            out["power"].append(
                dict(
                    key,
                    site=site,
                    metric=metric,
                    n=len(ratios),
                    median_power_ratio=float(np.median(ratios)) if resolved else None,
                    median_abs_log=err,
                    train_p90_abs_log=tolerance,
                    within_tolerance=int(err <= tolerance)
                    if resolved and tolerance is not None
                    else None,
                )
            )
    return agg


def reset_mse():
    scores = {}
    for budget, folder in [(200000, "E2"), (400000, "E2d/double"), (1000000, "E2d/big")]:
        with (HERE.parent / folder / "losses.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["scope"] == "full" and int(row["examples"]) == budget:
                    scores[budget, row["job"], int(row["step"])] = float(row["valid_loss"])
    return {k: scores[v["targets"], v["job"], v["step"]] for k, v in inputs.endpoints().items()}


def screen(panel, limits, out):
    decision = rules.screen(panel, limits)
    resets = reset_mse()
    persistence = read(HERE.parent / "E1/reference.json")["validation"]["persistence_mse"]
    for name, result in decision["results"].items():
        rows = [r for r in out["validity"] if r["checkpoint"] == name]
        power_rows = [
            r
            for r in out["power"]
            if r["checkpoint"] == name and r["group"] == "all" and r["metric"] in rules.POWER
        ]
        if len(rows) != 16 or len(power_rows) != 21:
            raise ValueError("Incomplete eligibility audit")
        stable = sum(not r["failures"] for r in rows)
        power_pass = sum(r["within_tolerance"] == 1 for r in power_rows)
        resolved = sum(r["within_tolerance"] is not None for r in power_rows)
        if result["eligible"] != (stable == 16 and resets[name] < persistence and power_pass == 21):
            raise ValueError("Eligibility disagreement")
        if result["eligible"]:
            terms = [
                r["scaled_mae"]
                for r in out["transport"]
                if r["group"] == "all" and r["checkpoint"] == name
            ]
            np.testing.assert_allclose(np.mean(terms), result["score"], rtol=1e-12)
        out["screen"].append(
            {
                "checkpoint": name,
                "targets": inputs.endpoints()[name]["targets"],
                "seed": 17,
                "reset": resets[name],
                "persistence": persistence,
                "stable": stable,
                "grid_fail": sum(r["grid_fail"] for r in rows),
                "plane_fail": sum(r["plane_fail"] for r in rows),
                "physical_pairs": sum(r["physical_pair"] for r in rows),
                "power_resolved": resolved,
                "power_within": power_pass,
                "eligible": int(result["eligible"]),
                "reasons": ";".join(result["reasons"]),
                "score": result["score"],
            }
        )
    return decision


def tables(panel, refs, limits):
    out = {
        k: []
        for k in (
            "validity",
            "invalid_support",
            "horizon",
            "crossings",
            "radial",
            "physics",
            "transport",
            "power",
            "screen",
        )
    }
    for name, rows in panel.items():
        validity(name, rows, out, limits)
    pooled = {}
    for group, ids in groups():
        ab = {sid: refs[sid]["pair"] for sid in ids}
        base = floor.aggregate(ab, ids=ids)
        for name in (GKEYLL, *panel):
            key = {"checkpoint": name, "group": group, "runs": len(ids)}
            if name == GKEYLL:
                pairs = ab
            else:
                rows = [panel[name][sid] for sid in ids]
                horizon(rows, key, out)
                pairs = {sid: panel[name][sid]["pair"] for sid in ids}
            agg = comparisons(pairs, key, base, limits, out)
            if group == "all":
                pooled[name] = agg
    decision = screen(panel, limits, out)
    return out, pooled, decision


def compact(pooled):
    def cell(name, key, factor):
        parts = []
        for site in SITES:
            row = pooled[name][site][key]
            if row["median_p90"] is None:
                parts.append(f"— ({row['n']}/16)")
            else:
                flag = ("†" if row["inconclusive_pairs"] else "") + ("‡" if row["drift_pairs"] else "")
                parts.append(" / ".join(f"{v * factor:.4g}" for v in row["median_p90"]) + flag)
        return "<br>".join(parts)

    return [" | ".join(cell(name, key, factor) for name in COMPACT) for key, factor in METRICS]


def export(scores, evidence, out):
    limits = setup.frozen()
    panel, refs = load_panel(scores, evidence, limits)
    data, pooled, decision = tables(panel, refs, limits)
    out.mkdir(parents=True, exist_ok=True)
    for key, rows in data.items():
        write(out / (key + ".csv"), rows)
    (out / "selection.json").write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    for row in compact(pooled):
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    export(**vars(parser.parse_args()))
