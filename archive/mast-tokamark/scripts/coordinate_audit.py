"""Experiment 09: compare projection distortion on the frozen training-only energy cohort."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from energy_audit import check, describe, group
from energy_data import CACHE, PRIVATE, PUBLIC, cohort, load
from energy_geometry import Exclude, mapping

from tokop.cli.budget import atomic_json
from tokop.data.full import DATA, REPORT
from tokop.data.source import digest
from tokop.data.windows import PROFILES, normalization

LAGS = (0, 1, 2)


def round_trip(x, values):
    """Carry signal numerator and observation mass separately through both linear maps."""
    if not np.all(np.diff(x) > 0):
        raise Exclude("nonmonotone")
    nodes = np.linspace(x[0], x[-1], 60)
    valid = np.isfinite(values)

    def project(v):
        return np.interp(x, nodes, np.interp(nodes, x, v))

    weight = project(valid.astype(float))
    top = project(np.where(valid, values, 0.0))
    return np.divide(top, weight, out=np.full_like(top, np.nan), where=weight > 0)


def compare_grids(r, psi, values, scale):
    """Split at the minimum. The inner and outer branches never share observations."""
    inside = np.flatnonzero(np.isfinite(psi))
    if not len(inside) or np.any(np.diff(inside) != 1):
        raise Exclude("chord")
    if np.min(psi[inside]) < -0.02 or np.max(psi[inside]) > 1.02:
        raise Exclude("flux_bounds")
    turn = np.argmin(psi[inside])
    branches = (inside[: turn + 1][::-1], inside[turn + 1 :])
    rho = np.sqrt(np.maximum(psi, 0))
    native = np.full_like(values, np.nan, dtype=float)
    flux = native.copy()
    for side, ix in enumerate(branches):
        if (np.isfinite(values[ix]).sum(axis=0) < 12).any():
            raise Exclude("underobserved")
        for j in range(2):
            native[ix, j] = round_trip(r[ix] if side else -r[ix], values[ix, j])
            flux[ix, j] = round_trip(rho[ix], values[ix, j])
    valid = np.isfinite(values)
    both = valid & np.isfinite(native) & np.isfinite(flux)
    if not both.any(axis=0).all():
        raise Exclude("lost_all")

    def error(rebuilt):
        square = np.where(both, ((values - rebuilt) / scale) ** 2, 0.0)
        return np.sqrt(square.sum(axis=0) / both.sum(axis=0))

    nr, fr = error(native), error(flux)
    return {
        "r": nr.mean(),
        "rho": fr.mean(),
        "abs_gap": abs(fr.mean() - nr.mean()),
        "r_te": nr[0],
        "r_ne": nr[1],
        "rho_te": fr[0],
        "rho_ne": fr[1],
        "retained": both.sum() / valid.sum(),
        "inside": valid[inside].sum() / valid.sum(),
        "rho_min": rho[inside].min(),
        "axis_split_r": r[inside[turn]],
    }


def window(eq, t, r, z, x, scale, lag):
    if lag not in LAGS:
        raise ValueError("Only predeclared nonnegative lags")
    i = np.searchsorted(eq["time"], t - 1e-9) - lag
    if i < 0 or i >= len(eq["time"]) or abs(eq["time"][i] - (t - 0.005 * lag)) > 1e-9:
        raise Exclude("missing_snapshot")
    if not np.isfinite(x).any():
        raise Exclude("empty_input")
    g = mapping(eq, i)
    psi = g.chord(r, z)
    stats = compare_grids(r, psi, x, scale)
    return stats, np.where(np.isfinite(x).any(axis=1), np.sqrt(np.maximum(psi, 0)), np.nan)


def clock_fields(sid):
    path = CACHE / f"{sid}.partial/.zmetadata"
    with np.load(CACHE / f"{sid}.npz") as data:
        if str(data["metadata_sha256"]) != digest(path):
            raise ValueError("Changed equilibrium metadata")
    meta = json.loads(path.read_text())["metadata"]
    tokens = ("time", "avail", "revision", "version", "latency", "delay", "as_of", "issued", "publish")
    fields = set()
    for k, obj in meta.items():
        if not k.startswith("equilibrium/"):
            continue
        if k.endswith("/.zarray") and any(token in k for token in tokens):
            fields.add(k.split("/")[1])
        if k.endswith("/.zattrs"):
            fields.update("attribute:" + s for s in obj if any(token in s.lower() for token in tokens))
    return sorted(fields)


def summarize(rows):
    by_shot = {}
    for (sid, _), stats in rows.items():
        by_shot.setdefault(sid, []).append(stats)
    measures = {}
    for group_rows in by_shot.values():
        for key in group_rows[0]:
            measures.setdefault(key, []).append(np.median([r[key] for r in group_rows]))
    return {
        "windows": len(rows),
        "shots": len(by_shot),
        "metrics": {k: describe(v) for k, v in measures.items()},
    }


def audit(ids, hashes, inputs, scale):
    rows = {lag: {} for lag in LAGS}
    counts = {lag: Counter() for lag in LAGS}
    coordinates = {lag: {} for lag in LAGS}
    clocks = Counter()
    for sid in ids:
        if digest(CACHE / f"{sid}.npz") != hashes[str(sid)]:
            raise ValueError("Changed shot")
        clocks[",".join(clock_fields(sid))] += 1
        data, attrs = load(sid)
        system = check(data, attrs)
        eq, ts = group(data, "equilibrium"), group(data, "thomson_scattering")
        r = ts["major_radius"]
        z = {"ATM": 0.015, "AYC": 0.0145}[system]
        windows = np.flatnonzero(inputs["shot_id"] == sid)
        if len(windows) != 10:
            raise ValueError("Expected 10 training origins")
        for j in windows:
            t = inputs["profile_t"][j, 0]
            x = inputs["profile_x"][j]
            i = np.argmin(abs(ts["time"] - t))
            if (
                abs(ts["time"][i] - t) > 1e-9
                or not np.all(inputs["profile_t"][j] == t)
                or not t < inputs["t0"][j]
            ):
                raise ValueError("Origin alignment")
            np.testing.assert_array_equal(x, np.stack((ts["t_e"][:, i], ts["n_e"][:, i]), -1))
            np.testing.assert_array_equal(inputs["channel_coords"][j], r)
            for lag in LAGS:
                try:
                    rows[lag][sid, j], coordinates[lag][sid, j] = window(eq, t, r, z, x, scale, lag)
                except Exclude as exc:
                    counts[lag][str(exc)] += 1
    common = set.intersection(*(set(group_rows) for group_rows in rows.values()))
    out = {
        "shots": len(ids),
        "windows": 10 * len(ids),
        "equilibrium_clock_fields": clocks,
        # No independent record of as-of revisions or delivery. Never infer this from a time label.
        "as_of_verified": False,
        "lags_ms": {},
    }
    for lag in LAGS:
        result = summarize(rows[lag])
        if result["windows"] + sum(counts[lag].values()) != out["windows"]:
            raise ValueError("Unaccounted windows")
        result["excluded"] = counts[lag]
        paired = {}
        for k in sorted(common):
            change = abs(coordinates[lag][k] - coordinates[0][k])
            if not np.isfinite(change).any():
                raise ValueError("Disjoint measured chord support")
            paired[k] = {
                **rows[lag][k],
                "rho_median_shift": np.nanmedian(change),
                "rho_p90_shift": np.nanquantile(change, 0.9),
                "axis_split_shift_m": abs(rows[lag][k]["axis_split_r"] - rows[0][k]["axis_split_r"]),
            }
        result["common"] = summarize(paired)
        out["lags_ms"][str(lag * 5)] = result
    return out


def gate(result):
    main = result["lags_ms"]["5"]
    m = main["metrics"]
    if not m:
        return {"support": False}
    return {
        "support": main["windows"] >= 400 and main["shots"] >= 50,
        "retention": bool(m["retained"]["median"] >= 0.85),
        "r": bool(m["r"]["median"] <= 0.05),
        "rho": bool(m["rho"]["median"] <= 0.05),
        "gap": bool(m["abs_gap"]["p90"] <= 0.02),
    }


def run(development):
    ids, _ = cohort()
    index = json.loads((PRIVATE / "energy-index.json").read_text())
    reference = json.loads((REPORT / "audit.json").read_text())
    energy = json.loads((PUBLIC / "05-energy.json").read_text())
    if sha256(json.dumps(index["sha256"], sort_keys=True).encode()).hexdigest() != energy["data_sha256"]:
        raise ValueError("Changed energy inputs")
    for script, expected in energy["code"].items():
        if digest(Path(__file__).with_name(script + ".py")) != expected:
            raise ValueError("Changed energy analysis")
    path = DATA / "train.npz"
    if index["ids"] != ids or digest(path) != reference["sha256"][path.name]:
        raise ValueError("Changed training inputs")
    with np.load(path) as data:
        # Never materialize target profiles, target masks, or target times.
        inputs = {k: data[k] for k in ("shot_id", "profile_t", "t0", "profile_x", "channel_coords")}
    _, scale = normalization(reference["stats"], PROFILES)
    result = {
        "script_sha256": digest(Path(__file__)),
        "train_sha256": reference["sha256"][path.name],
        "energy_sha256": digest(PUBLIC / "05-energy.json"),
        "development": audit(ids[:20], index["sha256"], inputs, scale),
    }
    print("Development windows, 5 ms lag:", result["development"]["lags_ms"]["5"]["windows"])
    if not development:
        result["audit"] = audit(ids[20:], index["sha256"], inputs, scale)
        result["projection_checks"] = gate(result["audit"])
        result["admit_training"] = (
            all(result["projection_checks"].values()) and result["audit"]["as_of_verified"]
        )
        print("Audit", result["projection_checks"], "admit training", result["admit_training"])
        atomic_json(PUBLIC / "09-coordinate-checks.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    run(parser.parse_args().development)
