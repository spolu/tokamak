"""Experiment 5. Whole-shot summaries of conditional electron inventories and power proxies."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from energy_data import CACHE, CATALOG, KEYS, PRIVATE, PUBLIC, cohort, load
from energy_geometry import Exclude, inventory, mapping
from scipy.constants import elementary_charge

from tokop.cli.budget import atomic_json
from tokop.data.full import DATA
from tokop.data.source import digest

# These channels report quantities with different physical definitions.
POWER = {
    "summary/ip": ("A", "AMC_PLASMA CURRENT"),
    "summary/power_nbi": ("W", "ANB_TOT_SUM_POWER"),
    "summary/power_radiated": ("W", "ABM_PRAD_POL"),
    "equilibrium/whmd": ("J", "EFM_WPLASMD"),
    "equilibrium/vloop_static": ("V", "ESM_V_LOOP_STATIC"),
    "equilibrium/vloop_dynamic": ("V", "ESM_V_LOOP_DYNAMIC"),
}


def group(data, name):
    return {k.split("/")[1]: v for k, v in data.items() if k.startswith(name + "/")}


def check(data, attrs):
    if set(KEYS) - data.keys():
        raise Exclude("missing_signal")
    for key in ("equilibrium/time", "thomson_scattering/time", "summary/time", "charge_exchange/time"):
        x = data[key]
        step = 0.00025 if key.startswith("summary/") else 0.005
        if (
            attrs[key].get("units") != "s"
            or not np.isfinite(x).all()
            or not np.allclose(np.diff(x), step, rtol=0, atol=1e-9)
        ):
            raise Exclude("time_base")
    if len(data["thomson_scattering/time"]) != len(data["equilibrium/time"]) or not np.allclose(
        data["thomson_scattering/time"], data["equilibrium/time"], rtol=0, atol=1e-9
    ):
        raise Exclude("time_alignment")
    for k in ("equilibrium/major_radius", "equilibrium/z", "thomson_scattering/major_radius"):
        if not np.all(np.diff(data[k]) > 0):
            raise Exclude("grid_order")
    for k in KEYS:
        if (
            k.startswith("equilibrium/")
            and k.split("/")[1].startswith(("major", "z", "lcfs", "magnetic", "rpsi"))
            and attrs[k].get("units") != "m"
        ):
            raise Exclude("length_unit")
    if attrs["equilibrium/psi"].get("units") != "Wb / rad" or attrs["equilibrium/psi"][
        "_ARRAY_DIMENSIONS"
    ] != ["z", "major_radius", "time"]:
        raise Exclude("flux_metadata")
    ts = group(attrs, "thomson_scattering")
    if (
        ts["major_radius"].get("units") != "m"
        or ts["t_e"].get("units") != "eV"
        or ts["n_e"].get("units") != "1 / m ** 3"
    ):
        raise Exclude("profile_unit")
    for key in ("t_e", "n_e", "p_e"):
        if ts[key]["_ARRAY_DIMENSIONS"] != ["major_radius", "time"]:
            raise Exclude("profile_grid")
    system = ts["t_e"]["uda_name"].split("_")[0]
    if (
        system not in ("ATM", "AYC")
        or ts["n_e"]["uda_name"] != system + "_NE"
        or ts["t_e"]["uda_name"] != system + "_TE"
    ):
        raise Exclude("unknown_diagnostic")
    return system


def interval(eq, s, i):
    """Trapezoid rule over exactly 50 ms; no gaps, extrapolation or clipping."""
    j = i + 10
    t = eq["time"][i : j + 1]
    if len(t) != 11 or not np.isclose(t[-1] - t[0], 0.05, rtol=0, atol=1e-9):
        raise Exclude("span")
    start = np.searchsorted(s["time"], t[0] - 1e-9)
    ticks = slice(start, start + 201)
    times = s["time"][ticks]
    if len(times) != 201 or not np.allclose(times[::20], t, atol=1e-9, rtol=0):
        raise Exclude("clock")
    dia = eq["whmd"][[i, j]]
    beam = s["power_nbi"][ticks]
    rad = s["power_radiated"][ticks]
    ip = s["ip"][ticks]
    static = eq["vloop_static"][i : j + 1]
    dynamic = eq["vloop_dynamic"][i : j + 1]
    if not all(np.isfinite(v).all() for v in (dia, beam, rad, ip, static, dynamic)):
        raise Exclude("missing_power")
    if dia.min() <= 0:
        raise Exclude("diamagnetic_sign")

    def kj(signal):
        return np.trapezoid(signal, times) / 1000

    result = {
        "delta_dia_kj": (dia[1] - dia[0]) / 1000,
        "nbi_kj": kj(beam),
        "rad_kj": kj(rad),
        "negative_rad_fraction": np.mean(rad < 0),
        "negative_beam_fraction": np.mean(beam < 0),
    }
    for label, v in (("static", static), ("dynamic", dynamic)):
        product = kj(ip * np.interp(times, t, v))
        result[label + "_iv_kj"] = product
        # Arithmetic proxy only. Neither expression is a physical loss estimate.
        result[label + "_proxy_kj"] = (
            product + result["nbi_kj"] - result["rad_kj"] - result["delta_dia_kj"]
        )
    result["abs_iv_difference_kj"] = abs(result["dynamic_iv_kj"] - result["static_iv_kj"])
    return result


def summarize_shot(data, attrs):
    system = check(data, attrs)
    z = {"AYC": 0.0145, "ATM": 0.015}[system]
    eq = group(data, "equilibrium")
    ts = group(data, "thomson_scattering")
    s = group(data, "summary")
    power_ok = all(
        (attrs[k].get("units"), attrs[k].get("uda_name")) == spec for k, spec in POWER.items()
    )
    n = len(eq["time"])
    metrics = {}
    counts = Counter(frames=n, intervals=max(n - 10, 0), **{system: 1})

    def add(key, value):
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite {key}")
        metrics.setdefault(key, []).append(float(value))

    ti = data["charge_exchange/t_i"]
    if (
        attrs["charge_exchange/t_i"].get("uda_name") == "ACT_SS_TEMPERATURE"
        and attrs["charge_exchange/t_i"].get("units") == "eV"
    ):
        ti = ti[np.isfinite(ti)]
        if len(ti):
            add("carbon_outside_0_10000_eV", np.mean((ti <= 0) | (ti > 1e4)))
            counts["shots_carbon_outlier"] = int(np.any((ti <= 0) | (ti > 1e4)))
    ok = (ts["t_e"] > 0) & (ts["n_e"] > 0)
    p = np.where(ok, elementary_charge * ts["n_e"] * ts["t_e"], np.nan)
    match = (ts["p_e"] > 0) & (p > 1) & np.isfinite(p) & np.isfinite(ts["p_e"])
    if match.any():
        ratio = ts["p_e"][match] / p[match]
        add("pressure_ratio", np.median(ratio))
        add("pressure_absolute_relative", np.median(abs(ratio - 1)))
        add("pressure_p90_absolute_relative", np.quantile(abs(ratio - 1), 0.9))
        counts["pressure_pairs"] = int(match.sum())
    we = {}
    geom = None
    for i in range(n):
        previous, geom = geom, None
        try:
            geom = mapping(eq, i)
            counts["mapped"] += 1
            add("surface_check_max", geom.check_error)
            add("boundary_p95", geom.boundary_error)
            result = inventory(geom, ts["major_radius"], z, p[:, i])
        except Exclude as exc:
            counts["frame_drop_" + str(exc)] += 1
            continue
        if previous is not None:
            try:
                lag = inventory(previous, ts["major_radius"], z, p[:, i], sensitivity=False)
            except Exclude:
                pass
            else:
                result["lag_5ms_relative"] = abs(lag["we_kj"] / result["we_kj"] - 1)
        counts["inventories"] += 1
        we[i] = result["we_kj"]
        for k, v in result.items():
            add(k, v)
            counts["support_" + k] += 1
        if power_ok and np.isfinite(eq["whmd"][i]) and eq["whmd"][i] > 0:
            add("dia_kj", eq["whmd"][i] / 1000)
            add("we_over_dia", we[i] * 1000 / eq["whmd"][i])
            counts["with_dia"] += 1
    for i in range(n - 10):
        if i not in we or i + 10 not in we:
            counts["interval_drop_inventory"] += 1
            continue
        if not power_ok:
            counts["interval_drop_metadata"] += 1
            continue
        try:
            terms = interval(eq, s, i)
        except Exclude as exc:
            counts["interval_drop_" + str(exc)] += 1
            continue
        counts["paired_intervals"] += 1
        counts["negative_beam_intervals"] += int(terms["negative_beam_fraction"] > 0)
        counts["negative_rad_intervals"] += int(terms["negative_rad_fraction"] > 0)
        add("delta_we_kj", we[i + 10] - we[i])
        for k, v in terms.items():
            add(k, v)
    for k in ("mapped", "inventories", "paired_intervals"):
        if counts[k]:
            counts["shots_" + k] = 1
    return counts, {k: float(np.median(v)) for k, v in metrics.items()}


def describe(values):
    """One value per supported shot. No frame-level confidence intervals."""
    v = np.asarray(values)
    q = np.quantile(v, [0.1, 0.5, 0.9])
    rng = np.random.default_rng(17)
    medians = np.median(rng.choice(v, size=(10000, len(v))), axis=1)
    return {
        "shots": len(v),
        "p10": q[0],
        "median": q[1],
        "p90": q[2],
        "median_ci": np.quantile(medians, [0.025, 0.975]).tolist() if len(v) >= 10 else None,
    }


def audit(ids, hashes):
    records = {}
    counts = Counter(shots=len(ids))
    metadata = {k: Counter() for k in KEYS}
    for sid in ids:
        if digest(CACHE / f"{sid}.npz") != hashes[str(sid)]:
            raise RuntimeError("Changed energy data")
        data, attrs = load(sid)
        for k, c in metadata.items():
            a = attrs.get(k, {})
            c[" | ".join(str(a.get(field, "")) for field in ("uda_name", "units", "label"))] += 1
        try:
            tally, metrics = summarize_shot(data, attrs)
        except Exclude as exc:
            counts["shot_drop_" + str(exc)] += 1
        else:
            counts.update(tally)
            records[str(sid)] = {"counts": tally, "metrics": metrics}
    metrics = [r["metrics"] for r in records.values()]
    summary = {k: describe([m[k] for m in metrics if k in m]) for k in sorted(set().union(*metrics))}
    for kind, success in [("frame", "inventories"), ("interval", "paired_intervals")]:
        excluded = sum(v for k, v in counts.items() if k.startswith(kind + "_drop_"))
        if counts[kind + "s"] != excluded + counts[success]:
            raise RuntimeError("Unaccounted exclusions")
    return {"counts": counts, "shot_medians": summary, "metadata": metadata}, records


def run(development):
    ids, _ = cohort()
    index = json.loads((PRIVATE / "energy-index.json").read_text())
    if (
        index["ids"] != ids
        or index["failures"]
        or index["catalog_sha256"] != digest(CATALOG)
        or index["source_manifest"] != digest(DATA / "manifest.json")
        or not index["train_only"]
    ):
        raise RuntimeError("Invalid cohort")
    hashes = index["sha256"]
    result = {
        "catalog_sha256": digest(CATALOG),
        "manifest_sha256": index["source_manifest"],
        "data_sha256": sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "code": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("energy_data", "energy_geometry", "energy_audit")
        },
    }
    for name, subset in [("development", ids[:20]), ("audit", ids[20:])]:
        if name == "audit" and development:
            break
        result[name], records = audit(subset, hashes)
        atomic_json(PRIVATE / f"energy-{name}.json", records)
        print(name, result[name]["counts"], flush=True)
    if not development:
        atomic_json(PUBLIC / "05-energy.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    run(parser.parse_args().development)
