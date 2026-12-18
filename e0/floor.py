"""Same-run Gkeyll comparisons. The CLI remains train8 only; see scorecard for validation."""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from e0 import moment9
from e0.catalog import REVISIONS, capture_row
from e0.fetch import atomic
from e0.manifest import PILOT, PIN, digest
from e0.physics import CORE, EV, MASS
from e0.reference import LOCATIONS, POSITIVE, WINDOW, last_pair

SIGNALS = ("Te", "Ti", "ne", "ni", "phi")
SPECIES = ("e", "i")
DT_US = 2.0
BLOCK = 20


def load(path, *, extension=False, validation=False):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    run = capture_row(str(data["id"]), extension=extension, validation=validation)["id"]
    if (
        str(data["manifest"]) != PIN
        or len(data["frame"]) != 2 * WINDOW
        or str(data["reference_revision"]) not in REVISIONS
    ):
        raise ValueError("Wrong run reference")
    last_pair(data["frame"], data["time_s"])
    if data["ne"].shape != (2 * WINDOW, len(LOCATIONS), 24):
        raise ValueError("Unexpected cutout")
    if not all(np.isfinite(v).all() for v in data.values() if v.dtype.kind == "f"):
        raise ValueError("Invalid reference values")
    return run, data


def average(x, weight):
    return np.mean(np.sum(weight * x, axis=-1), axis=0)


def centered(x, weight):
    return x - average(x, weight)[..., None]


def conductive(temp, gamma, weight):
    """Hoffmann et al. Eq. 12; temperature in eV, signed output in W/m²."""
    return 1.5 * EV * average(centered(temp, weight) * centered(gamma, weight), weight)


def crossing(correlation, step):
    """First 0.5 crossing, with linear interpolation. Missing is not zero."""
    correlation = np.asarray(correlation)
    if not np.isfinite(correlation).all() or correlation[0] <= 0:
        return None
    where = np.flatnonzero(correlation <= 0.5)
    if not len(where):
        return None
    i = int(where[0])
    left = correlation[i - 1]
    return float((i - 1 + (left - 0.5) / (left - correlation[i])) * step)


def scales(x, dy):
    """Normalized time-lag overlap (no time wrapping); binormal grid is periodic."""
    var = np.mean(x * x)
    if var <= 0:
        return None, None
    space = [np.mean(x * np.roll(x, j, axis=1)) / var for j in range(x.shape[1] // 2 + 1)]
    time = [1.0]
    for i in range(1, len(x) // 2 + 1):
        u = x[:-i]
        v = x[i:]
        den = np.sqrt(np.sum(u * u) * np.sum(v * v))
        time.append(float(np.sum(u * v) / den) if den > 0 else 0.0)
    return crossing(time, DT_US), crossing(space, dy)


def spectrum(x, axis):
    """One-sided power per non-DC bin, summed over vector components; Parseval normalized."""
    n = x.shape[axis]
    x = np.moveaxis(x, axis, 0)
    power = np.abs(np.fft.rfft(x, axis=0, norm="forward")) ** 2
    power[1 : (n + 1) // 2] *= 2
    return power[1:].sum(axis=-1).mean(axis=-1)


def block_check(series):
    """Flag long memory / nonstationarity rather than treating 100 frames as iid."""
    s = np.asarray(series, dtype="f8")
    d = s - s.mean()
    v = np.dot(d, d)
    ac = np.correlate(d, d, "full")[len(d) :] / v if v > 0 else np.zeros(len(s) - 1)
    positive = ac[: next((j for j, x in enumerate(ac) if x <= 0), len(ac))]
    tau = 1 + 2 * positive.sum()
    blocks = s.reshape(-1, BLOCK).mean(axis=1)
    diff = blocks[-2:].mean() - blocks[:2].mean()
    se = float(blocks.std(ddof=1) / np.sqrt(len(blocks))) if tau < BLOCK else None
    drift = abs(diff) > 2.0 * np.sqrt((blocks[:2].var(ddof=1) + blocks[-2:].var(ddof=1)) / 2)
    return {
        "tau_frames": float(tau),
        "block_se": se,
        "late_minus_early": float(diff),
        "drift_flag": bool(drift),
        "under_sampled": bool(tau >= BLOCK),
    }


def thresholds(runs, *, train32=False):
    """Three times median RMS per field and radius. Only complete training A windows."""
    ids = PILOT
    if train32:
        from e0.train32 import increment

        ids = (*PILOT, *(r["id"] for r in increment()))
    if set(runs) != set(ids):
        raise ValueError("Need exactly the requested training IDs")
    out = {}
    for name in SIGNALS:
        rms = []
        for sid in ids:
            a = runs[sid]
            w = a["weight"]
            rms.append(np.sqrt(average(centered(a[name][:WINDOW], w) ** 2, w)))
        out[name] = 3 * np.median(rms, axis=0)
        if not np.all(np.isfinite(out[name]) & (out[name] > 0)):
            raise ValueError("Degenerate training scale: " + name)
    return out


def observe(data, location, sl, limits):
    """Compute one window at one radius. Do not mix fields, species, or radii."""

    def get(key):
        return data[key][sl, location]

    weight = data["weight"][location]
    metrics = {}
    pdf = {}
    checks = {}

    def add(key, signal):
        series = signal @ weight
        metrics[key] = float(series.mean())
        checks[key] = block_check(series)

    for key in SIGNALS:
        x = get(key)
        add(key, x)
        dx = centered(x, weight)
        pdf[key] = dx
        metrics[key + "_rms"] = float(np.sqrt(average(dx * dx, weight)))
        checks[key + "_variance"] = block_check((dx * dx) @ weight)
        metrics[key + "_tau_us"], metrics[key + "_length_m"] = scales(dx, float(data["dy_m"]))
        limit = limits[key][location]
        for tag, test in [("upper", dx > limit), ("lower", dx < -limit), ("extreme", abs(dx) > limit)]:
            add(key + "_" + tag, test.astype("f8"))
            checks[key + "_" + tag]["event_blocks"] = int(
                np.sum(test.reshape(-1, BLOCK, x.shape[-1]).any(axis=(1, 2)))
            )
    for s in SPECIES:
        temp = get("T" + s)
        gamma = get("Gamma" + s)
        add("Gamma" + s, gamma)
        add("Q" + s, 1.5 * EV * centered(temp, weight) * centered(gamma, weight))
        par = conductive(get("Tpar" + s), gamma, weight) / 3
        perp = conductive(get("Tperp" + s), gamma, weight) * 2 / 3
        metrics["Qpar" + s] = float(par)
        metrics["Qperp" + s] = float(perp)
        # Independent identity from instantaneous transported energy; retain error in W/m².
        residual = (
            average(get("thermal" + s), weight)
            - 1.5 * EV * metrics["T" + s] * metrics["Gamma" + s]
            - metrics["Q" + s]
        )
        checks["Q" + s].update(
            split_residual=float(par + perp - metrics["Q" + s]), thermal_residual=float(residual)
        )
    rho = MASS["elc"] * metrics["ne"] + MASS["ion"] * metrics["ni"]
    if rho <= 0:
        raise ValueError("Nonpositive window mass density")
    vel = get("velocity")
    dv = vel - vel.mean(axis=1, keepdims=True)
    checks["E_y"] = block_check(0.5 * rho * (dv**2).sum(axis=-1).mean(axis=-1))
    dv = vel - vel.mean(axis=0, keepdims=True)
    checks["E_t"] = block_check(0.5 * rho * (dv**2).sum(axis=-1).mean(axis=-1))
    for name, axis in [("E_y", 1), ("E_t", 0)]:
        energy = 0.5 * rho * spectrum(vel, axis)
        metrics[name] = energy.tolist()
        for tag, band in zip(("low", "mid", "high"), np.array_split(energy, 3), strict=True):
            metrics[name + "_" + tag] = band.tolist()
    return metrics, pdf, checks


def distance(left, right):
    if left is None or right is None:
        return None
    return float(np.mean(abs(np.asarray(left) - np.asarray(right))))


def pair(data, limits):
    result = {}
    for i, name in enumerate(LOCATIONS):
        a, pa, qa = observe(data, i, slice(None, WINDOW), limits)
        b, pb, qb = observe(data, i, slice(WINDOW, None), limits)
        delta = {k: distance(a[k], b[k]) for k in a}
        weight = np.tile(data["weight"][i], WINDOW)
        for key in SIGNALS:
            delta[key + "_pdf"] = float(
                wasserstein_distance(pa[key].ravel(), pb[key].ravel(), weight, weight)
            )
        result[name] = {"A": a, "B": b, "delta": delta, "quality_A": qa, "quality_B": qb}
    dx = float(data["x_m"][1] - data["x_m"][0])
    grad = {
        side: {
            key: (result["separatrix"][side][key] - result["edge"][side][key]) / dx for key in SIGNALS
        }
        for side in ("A", "B")
    }
    grad["delta"] = {key: distance(grad["A"][key], grad["B"][key]) for key in SIGNALS}
    result["edge_to_separatrix"] = grad
    return result


def flags(row, key):
    """Report support problems separately; never select a favorable subset of pairs."""
    if row["delta"][key] is None:
        return True, False
    if key.startswith("E_"):
        source = "E_y" if key.startswith("E_y") else "E_t"
    elif key.startswith(("Qpar", "Qperp")):
        source = "Q" + key[-1]
    elif key.endswith(("_rms", "_tau_us", "_length_m", "_pdf")):
        source = key.split("_")[0] + "_variance"
    else:
        source = key
    info = [row["quality_" + side][source] for side in ("A", "B")]
    return any(q["under_sampled"] or q.get("event_blocks", 5) < 3 for q in info), any(
        q["drift_flag"] for q in info
    )


def aggregate(pairs, *, ids=PILOT):
    if not ids or len(set(ids)) != len(ids) or set(pairs) != set(ids):
        raise ValueError("No substitutions or missing runs")
    out = {}
    for region in (*LOCATIONS, "edge_to_separatrix"):
        out[region] = {}
        for key in pairs[ids[0]][region]["delta"]:
            rows = [pairs[sid][region] for sid in ids]
            values = [a["delta"][key] for a in rows if a["delta"][key] is not None]
            qs = np.quantile(values, [0.5, 0.9]).tolist() if len(values) == len(ids) else None
            entry = {"n": len(values), "median_p90": qs}
            if region in LOCATIONS:
                status = [flags(row, key) for row in rows]
                entry["inconclusive_pairs"] = sum(int(x) for x, _ in status)
                entry["drift_pairs"] = sum(int(d) for _, d in status)
            out[region][key] = entry
    return out


def influence(row):
    """Report concentration on the original support. Do not mask the score."""
    total = np.asarray(row["forecast_delta_squared"])

    def share(key):
        part = np.asarray(row[key])
        if (
            part.shape != total.shape
            or not np.isfinite(part).all()
            or np.any(part < 0)
            or np.any(part > total * (1 + 1e-10))
        ):
            raise ValueError("Invalid persistence decomposition")
        return [float(p / t) if t else None for p, t in zip(part, total, strict=True)]

    count = np.asarray(row["nonpositive"])
    if (
        count.shape != (len(POSITIVE),)
        or count.dtype.kind not in "iu"
        or np.any(count < 0)
        or np.any(count > row["cell_count"])
        or not 0 <= int(row["flagged_cells"]) <= int(row["forecast_cells"])
    ):
        raise ValueError("Bad support counts")
    out = {
        "nonpositive": dict(zip(POSITIVE, count.tolist(), strict=True)),
        "cells": int(row["cell_count"]),
        "flagged_transitions": int(row["flagged_cells"]),
        "transitions": int(row["forecast_cells"]),
        "top10_share": share("forecast_top10_squared"),
        "flagged_share": share("flagged_delta_squared"),
    }
    # Plane uses Tpare etc., while CORE uses Tpar_e.
    if "plane_counts" in row:
        out["plane_nonpositive"] = dict(zip(POSITIVE, row["plane_counts"].tolist(), strict=True))
    else:
        out["plane_nonpositive"] = {
            key: int(np.sum(row[key.replace("_", "")] <= 0)) for key in POSITIVE
        }
    return out


def persistence(runs, fields=CORE):
    """Exploratory train8 normalization and one-step score, never a validation fit."""
    if set(runs) != set(PILOT):
        raise ValueError("Need exactly train8 for pilot persistence")
    rows = [runs[s] for s in PILOT]
    for row in rows:
        if not (
            0 < int(row["forecast_origins"]) <= int(row["forecast_cells"]) < int(row["cell_count"])
        ):
            raise ValueError("Missing eligible persistence targets")
        for name in ("total", "squares", "forecast_delta_squared"):
            values = np.asarray(row[name])
            if (
                values.shape != (len(CORE),)
                or not np.isfinite(values).all()
                or (name != "total" and np.any(values < 0))
            ):
                raise ValueError("Bad persistence summary")
    count = sum(int(x["cell_count"]) for x in rows)
    # Pooled training frames for normalization. Average scores over runs, not origins.
    mean = sum(x["total"] for x in rows) / count
    var = sum(x["squares"] for x in rows) / count - mean**2
    if not np.all(np.isfinite(var) & (var > 0)):
        raise ValueError("Degenerate training scale")
    mse = np.stack([x["forecast_delta_squared"] / int(x["forecast_cells"]) / var for x in rows])
    return {
        "fields": fields,
        "mean": mean.tolist(),
        "std": np.sqrt(var).tolist(),
        "origins": {s: int(runs[s]["forecast_origins"]) for s in PILOT},
        "influence": {s: influence(runs[s]) for s in PILOT},
        "mse_by_run": dict(zip(PILOT, mse.tolist(), strict=True)),
        "mse": mse.mean(axis=0).tolist(),
        "next_frame_loss": float(mse.mean()),
    }


def moment_run(row):
    """Use only the native moments, potential-derived drifts and geometry. No core ratios."""
    x = row["moment9"]
    if (
        tuple(row["moment9_fields"]) != moment9.FIELDS
        or x.shape != (2 * WINDOW, 9, len(LOCATIONS), 24)
        or not np.array_equal(x[:, 8], row["phi"])
    ):
        raise ValueError("Wrong moment cut")
    out = {k[3:]: v for k, v in row.items() if k.startswith("m9_")}
    for key in ("cell_count", "forecast_cells", "forecast_origins"):
        if int(out[key]) != int(row[key]):
            raise ValueError("Unmatched persistence support")
    out["plane_counts"] = moment9.nonpositive(x).sum(axis=(0, 2, 3))
    if not out["plane_counts"][:2].any():
        out.update(moment9.diagnostics(x, row["exb_x"], row["grad_b_x"]))
        for key in ("weight", "velocity", "dy_m", "x_m"):
            out[key] = row[key]
    return out


def assessment(runs, fields):
    scores = {"persistence": persistence(runs, fields)}
    invalid = [sid for sid, row in runs.items() if "Te" not in row]
    if invalid:
        return {**scores, "invalid_midplane_density": invalid}
    limits = thresholds(runs)
    details = {k: pair(v, limits) for k, v in runs.items()}
    return {
        **scores,
        "thresholds": {k: v.tolist() for k, v in limits.items()},
        "summary": aggregate(details),
        "runs": details,
    }


def floor(paths):
    if len(paths) != 8:
        raise ValueError("Expected eight pilot measurements")
    runs = {}
    checksums = {}
    for path in paths:
        sid, run = load(path)
        if sid in runs:
            raise ValueError("Duplicate pilot")
        runs[sid] = run
        checksums[sid] = {"file": digest(path), "export_report": str(run["report_hash"])}
    projected = {s: moment_run(row) for s, row in runs.items()}
    return {
        "cohort": "train8; exploratory, one shape block; not validation",
        "manifest_sha256": PIN,
        "source": checksums,
        **assessment(runs, CORE),
        "moment9": assessment(projected, moment9.FIELDS),
        "reference_revision": {k: str(v["reference_revision"]) for k, v in runs.items()},
        "windows": {
            k: [v["time_s"][[0, WINDOW - 1]].tolist(), v["time_s"][[WINDOW, -1]].tolist()]
            for k, v in runs.items()
        },
        "block_frames": BLOCK,
    }


def table(scores):
    """Descriptive pilot table. Keep the validation scorecard untouched."""
    lines = [
        "# Train8 · Gkeyll vs Gkeyll",
        "",
        "Exploratory only: eight training runs, one shape block. Not the validation scorecard.",
        "Each state uses its own training scales. Compare error concentration, not skill across different target fields.",
    ]
    for name, item in [
        ("moment9 · forecast state", scores["moment9"]),
        ("Original diagnostics · cross-check", scores),
    ]:
        lines.extend(["", f"## {name}", ""])
        if "invalid_midplane_density" in item:
            lines.append(
                "A vs B inconclusive: nonpositive moment density in "
                + ", ".join(item["invalid_midplane_density"])
                + ". No partial aggregation."
            )
        else:
            lines.extend(physics_table(item))
        lines.extend(persistence_table(item["persistence"]))
    return "\n".join(lines) + "\n"


def physics_table(scores):
    fields = [
        ("Te", "Mean electron temperature", "eV", 1),
        ("Ti", "Mean ion temperature", "eV", 1),
        ("ne", "Mean electron density", "10¹⁹ m⁻³", 1e-19),
        ("Te_rms", "Electron temperature RMS", "eV", 1),
        ("Ti_rms", "Ion temperature RMS", "eV", 1),
        ("ne_rms", "Electron density RMS", "10¹⁹ m⁻³", 1e-19),
        ("Qe", "Electron conductive heat flux", "MW/m²", 1e-6),
        ("Qi", "Ion conductive heat flux", "MW/m²", 1e-6),
        ("Gammae", "Electron particle flux", "10²² m⁻² s⁻¹", 1e-22),
        ("Gammai", "Ion particle flux", "10²² m⁻² s⁻¹", 1e-22),
        ("E_y", "Binormal E×B kinetic energy spectrum", "J/m³ per bin", 1),
        ("E_t", "Temporal E×B kinetic energy spectrum", "J/m³ per bin", 1),
        ("ne_tau_us", "Density temporal correlation", "µs", 1),
        ("ne_length_m", "Density binormal correlation", "mm", 1e3),
        ("ne_pdf", "Density fluctuation Wasserstein distance", "10¹⁹ m⁻³", 1e-19),
        ("ne_extreme", "Density extreme frequency", "percentage points", 100),
    ]
    lines = [
        "A vs B absolute discrepancy, median / P90. † at least one pair under-sampled (inconclusive); ‡ possible drift. No pair removed.",
        "",
        "| Metric | Unit | Edge | Separatrix | SOL |",
        "|---|---|---:|---:|---:|",
    ]

    def discrepancy(key, scale):
        cells = []
        for loc in LOCATIONS:
            item = scores["summary"][loc][key]
            qs = item["median_p90"]
            value = (
                " / ".join(f"{scale * x:.4g}" for x in qs)
                if qs is not None
                else f"unresolved ({item['n']}/{len(scores['runs'])})"
            )
            cells.append(
                value
                + ("†" if item["inconclusive_pairs"] else "")
                + ("‡" if item["drift_pairs"] else "")
            )
        return cells

    for key, label, unit, scale in fields:
        lines.append("| " + " | ".join([label, unit, *discrepancy(key, scale)]) + " |")

    lines += [
        "",
        "### Signed fluxes",
        "",
        "Median across runs for A / B separately; do not subtract these medians to obtain the discrepancy.",
        "",
        "| Quantity | Unit | Edge | Separatrix | SOL |",
        "|---|---|---:|---:|---:|",
    ]
    for key, label, unit, scale in fields:
        if key not in ("Qe", "Qi", "Gammae", "Gammai"):
            continue
        cells = []
        for loc in LOCATIONS:
            vals = [
                np.median([run[loc][side][key] for run in scores["runs"].values()])
                for side in ("A", "B")
            ]
            cells.append(" / ".join(f"{scale * x:+.4g}" for x in vals))
        lines.append("| " + " | ".join([label, unit, *cells]) + " |")

    lines += [
        "",
        "### Components and tails",
        "",
        "Absolute discrepancy, median / P90. Spectral bands divide the non-DC bins into thirds.",
        "",
        "| Metric | Unit | Edge | Separatrix | SOL |",
        "|---|---|---:|---:|---:|",
    ]
    extra = []
    for s in SPECIES:
        for component in ("par", "perp"):
            extra.append((f"Q{component}{s}", f"Q{s} · {component}", "MW/m²", 1e-6))
    for axis in ("y", "t"):
        for band in ("low", "mid", "high"):
            extra.append((f"E_{axis}_{band}", f"Energy · {axis} · {band}", "J/m³ per bin", 1))
    for key in SIGNALS:
        unit, scale = ("10¹⁹ m⁻³", 1e-19) if key.startswith("n") else ("V" if key == "phi" else "eV", 1)
        if key != "ne":
            extra.extend(
                [
                    (key + "_pdf", key + " · Wasserstein", unit, scale),
                    (key + "_tau_us", key + " · temporal", "µs", 1),
                    (key + "_length_m", key + " · binormal", "mm", 1e3),
                ]
            )
        for tail in ("lower", "upper"):
            extra.append((key + "_" + tail, key + " · " + tail, "percentage points", 100))
    for key, label, unit, scale in extra:
        lines.append("| " + " | ".join([label, unit, *discrepancy(key, scale)]) + " |")

    lines += [
        "",
        "### Edge-to-separatrix gradients",
        "",
        "| Field | Unit | Median / P90 absolute discrepancy |",
        "|---|---|---:|",
    ]
    for key, item in scores["summary"]["edge_to_separatrix"].items():
        unit = "m⁻⁴" if key.startswith("n") else "V/m" if key == "phi" else "eV/m"
        med, high = item["median_p90"]
        lines.append(f"| {key} | {unit} | {med:.4g} / {high:.4g} |")

    return lines


def persistence_table(p, *, validation=False):
    scope = (
        "Train32 scales, validation targets."
        if validation
        else "Pilot fit and evaluation on train8 only."
    )
    lines = [
        "",
        "### Persistence · +2 µs",
        "",
        scope + " Eight consecutive history frames required. Equal run weights.",
        "",
        "| Field | Standardized MSE |",
        "|---|---:|",
    ]
    for name, value in zip(p["fields"], p["mse"], strict=True):
        lines.append(f"| {name} | {value:.5g} |")
    lines.append(f"| **Next-frame loss** | **{p['next_frame_loss']:.5g}** |")
    lines += [
        "",
        "### Sensitivity to individual cells",
        "",
        "No masking. Shares of each field’s squared copy error within a run. Top ten = ten largest cell transitions. Flagged = nonpositive density or directional temperature in either species at either endpoint, same cell. A zero denominator has no share.",
        "",
        "| Field | Top ten · median / max | Flagged · median / max |",
        "|---|---:|---:|",
    ]
    info = list(p["influence"].values())
    for i, name in enumerate(p["fields"]):
        values = []
        for key in ("top10_share", "flagged_share"):
            shares = [row[key][i] for row in info]
            values.append(
                "unresolved"
                if None in shares
                else f"{100 * np.median(shares):.4g}% / {100 * max(shares):.4g}%"
            )
        lines.append("| " + " | ".join([name, *values]) + " |")
    lines += [
        "",
        "Nonpositive cell counts. Full grid includes all times; midplane counts only the three reference radii in A and B. Moment temperatures are defined only at positive density.",
        "",
        "| Field | Full grid | Midplane |",
        "|---|---:|---:|",
    ]
    for key in POSITIVE:
        lines.append(
            f"| {key} | {sum(r['nonpositive'][key] for r in info):,} | {sum(r['plane_nonpositive'][key] for r in info):,} |"
        )
    return lines


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs=8, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    scores = floor(args.paths)
    atomic(args.out, scores)
    print(table(scores), end="")
