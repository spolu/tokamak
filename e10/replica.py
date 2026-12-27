"""E10: score radial mode contrasts from verified compact core exports, without a model."""

import argparse
import fcntl
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from forecast import exports

from e9.dataset import ROSTER
from e9.score import write

from . import channels as prior
from .replica_inputs import cohort, guard, marker, restore, verify_cut
from .surface import drift, geometry, modal
from .surface_check import BANDS, SHELLS, comparison, load_csv, project_fields, projected
from .surface_panel import ROOT, header, rate_terms

PILOT = ROOT / "results/E10/surface"
CONTROLS = ("turn", "open")


def windows(a, b, clocks, ends, spans):
    n, p = (len(clocks[c][0]) for c in (a, b))
    stop = ends[a.group]
    result = {
        "common": ((stop - 200, stop),) * 2,
        "early": ((stop - 200, stop - 100),) * 2,
        "late": ((stop - 100, stop),) * 2,
        "terminal": ((n - 200, n), (p - 200, p)),
        "shared": ((spans[a.kappa].start, spans[a.kappa].stop),) * 2,
    }
    overlap = (max(n, p) - 200, min(n, p))
    if overlap[1] - overlap[0] >= 60:
        result["overlap"] = (overlap, overlap)
    for key, (first, second) in result.items():
        if key != "terminal" and first != second:
            raise ValueError("Unmatched ages")
        for c, (lo, hi) in zip((a, b), (first, second), strict=True):
            frame, _, revision = clocks[c]
            if (
                lo < 0
                or hi > len(frame)
                or hi <= lo
                or not np.all(revision[lo:hi] == "6362e2a19fa5")
            ):
                raise ValueError("Window crosses a solver change or missing frame")
    return result


def totals(levels, measure):
    return {k: (levels[k] * measure).sum(-1) for k in ("G", "low", "mid")}


def sum_bands(rate):
    return {k: rate[..., block].sum((-2, -1)) for k, block in BANDS.items() if k != "rest"}


def axisymmetric(geo):
    """Collapse only rounding-level y variation in axisymmetric metric factors."""
    averaged = geo.copy()
    worst = 0.0
    for key in ("jacobgeo", "bmag", "b_i"):
        a = geo[key]
        if a.dtype != np.dtype("<f4") or not np.isfinite(a).all():
            raise ValueError("Invalid metric array")
        scale = np.spacing(abs(a).max(axis=-2))
        ulps = float(np.max(np.ptp(a, axis=-2) / scale))
        worst = max(ulps, worst)
        if ulps > 2:
            raise ValueError("Metric not axisymmetric to export precision: " + key)
        if ulps:
            averaged[key] = np.broadcast_to(a.mean(axis=-2, keepdims=True, dtype=float), a.shape)
    return averaged, worst


def raw_metric(geo, g):
    def cells(a):
        return a[..., 1:-1, :, :].astype(float).swapaxes(-1, -2)

    _, by, bz = cells(geo["b_i"])
    return {**g, "j": cells(geo["jacobgeo"]), "b": cells(geo["bmag"]), "by": by, "bz": bz}


def reduce_case(fields, geo, c, periods, source, start):
    averaged, ulps = axisymmetric(geo)
    g = geometry(averaged, SHELLS)
    raw = raw_metric(geo, g) if ulps else g
    measure = g["measure"]
    product = project_fields(c, fields[:, 0], fields[:, 1], averaged)
    n, phi = [fields[periods["common"], k, 1:-1].astype(float).swapaxes(-1, -2) for k in (0, 1)]
    n /= 1e20  # modal() uses 10^20 m^-3; project_fields() takes the original SI density.
    if n.shape != (200, 34, 16, 24):
        raise ValueError("Incorrect primary support")
    # Hold the historical outboard value fixed, including one-sided y endpoints.
    legacy = drift(phi, raw, "archive")[0][:, np.array(prior.SITES) - 1, 8]
    np.testing.assert_allclose(
        legacy, source["exb_x"][start:][periods["common"]], rtol=2e-7, atol=2e-6
    )
    v = drift(phi, g)[0]
    levels, factors = modal(n, v)
    direct = totals(levels, measure)
    metric_error = 0.0
    if ulps:
        w = raw["j"] / raw["j"].sum(-1, keepdims=True)
        reference = totals(modal(n, drift(phi, raw)[0], w)[0], measure)
        metric_error = float(max(abs(direct[k] - reference[k]).max() for k in direct))
        if metric_error > 1e-4:
            raise ValueError("Significant metric roundoff")
    bad = n <= 0
    contribution = (n - n.mean(-1, keepdims=True)) * (v - v.mean(-1, keepdims=True))
    flagged = ((bad * contribution).mean((0, 3)) * measure).sum(-1)
    results = {}
    worst = 0.0
    for key, sl in periods.items():
        bands = projected(product, sl)
        results[key] = sum_bands(bands["rate"])
        if key == "common":
            base = bands
            results["spectral"] = sum_bands(bands["spectral"])
            for k, value in direct.items():
                diff = abs(value - results[key][k])
                worst = max(worst, float(diff.max()))
                np.testing.assert_allclose(value, results[key][k], atol=1e-8, rtol=1e-10)
    for mode in CONTROLS:
        results[mode] = totals(modal(n, drift(phi, g, mode)[0])[0], measure)
    return {
        "levels": levels,
        "factors": factors,
        "measure": measure,
        "primary": base,
        "rates": results,
        "bad": bad.sum((0, 2, 3)),
        "flagged": flagged,
        "difference": worst,
        "metric_ulp": ulps,
        "metric_error": metric_error,
        "area_error": product["error"],
    }


def one_case(panel, src, c, index, clocks, starts, ranges):
    entry = index[c.sid]
    start = starts[c]
    f, g = restore(src, c, entry, marker(index, c), start, len(clocks[c][0]))
    fields = np.load(f, mmap_mode="r", allow_pickle=False)
    source = prior.read_case(c, entry, clocks[c])
    verify_cut(c, source, start, fields)
    with np.load(g, allow_pickle=False) as rec:
        geo = {k: rec[k] for k in ("x", "y", "z", "jacobgeo", "bmag", "b_i")}
    if min(lo for lo, _ in ranges.values()) < start:
        raise ValueError("Insufficient cut")
    spans = {w: slice(lo - start, hi - start) for w, (lo, hi) in ranges.items()}
    return reduce_case(fields, geo, c, spans, source, start)


def block(a, b, nt, pt, ranges):
    panel = "pilot" if a in ROSTER else "old_extra" if a in prior.ORIGINAL else "expansion"
    tag = {**header(a, b), "panel": panel}
    profiles, mechanism = [], []
    for key in nt["rates"]:
        lo, hi = ranges.get(key, ranges["common"])[0]
        for j, x in enumerate(SHELLS):
            row = {**tag, "window": key, "frames": hi - lo, "x": int(x)}
            for label, obs in [("nt", nt), ("pt", pt)]:
                row["measure_" + label] = float(obs["measure"][j].sum())
                for name, val in obs["rates"][key].items():
                    row[name + "_" + label] = float(val[j])
            profiles.append(row)
    changes = comparison(nt["primary"], pt["primary"])
    for i, x in enumerate(SHELLS):
        row = {**tag, "x": int(x)}
        for label, sample in [("nt", nt), ("pt", pt)]:
            row["nonpositive_" + label] = int(sample["bad"][i])
            row["flagged_G_" + label] = float(sample["flagged"][i])
        for name, band in BANDS.items():
            for term in ("geom", "fields", "parallel"):
                row[name + "_" + term] = float(changes[term][i, :, band].sum())
        details, _ = rate_terms(nt, pt, i)
        row.update({k: float(v) for k, v in details.items() if k not in ("M_nt", "M_pt")})
        np.testing.assert_allclose(
            row["G"], sum(row["G_" + k] for k in ("geom", "fields", "parallel")), atol=1e-8
        )
        mechanism.append(row)
    audit = {
        **tag,
        "area_error": max(nt["area_error"], pt["area_error"]),
        "direct_error": max(nt["difference"], pt["difference"]),
        "metric_ulp": max(nt["metric_ulp"], pt["metric_ulp"]),
        "metric_error": max(nt["metric_error"], pt["metric_error"]),
        "common_frames": 200,
        "overlap_frames": next((r[0][1] - r[0][0] for k, r in ranges.items() if k == "overlap"), 0),
    }
    return {"profiles": profiles, "mechanism": mechanism, "audit": [audit]}


def pilot_check(rows):
    """The primary windows change. Only compare like-for-like overlap and terminal profiles."""
    previous = {
        (r["nt"], r["window"], int(r["x"])): r
        for r in load_csv(PILOT / "radial.csv")
        if r["window"] in ("overlap", "terminal")
    }
    seen = set()
    error = 0.0
    for r in rows:
        if r["panel"] != "pilot" or r["window"] not in ("overlap", "terminal"):
            continue
        key = (r["nt"], r["window"], r["x"])
        old = previous[key]
        for k in ("G", "low", "mid"):
            for label in ("nt", "pt"):
                name = k + "_" + label
                err = abs(float(old[name]) - r[name])
                error = max(error, err)
                if err > 1e-6:
                    raise ValueError("Pilot rate changed")
        if key in seen:
            raise ValueError("Duplicate pilot row")
        seen.add(key)
    if seen != previous.keys():
        raise ValueError("Missing pilot comparisons")
    return error


def save(path, data):
    with NamedTemporaryFile(dir=path.parent, mode="w") as f:
        json.dump(data, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def wait_for(path, panel, src, dest, deadline):
    while True:
        guard(panel, src)
        guard(panel, dest)
        if path.is_file() and not path.is_symlink() and path.stat().st_size > 0:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("Incomplete acquisition")
        time.sleep(3)


def main(panel, src, dest, wait=0, pilot_only=False):
    if not 0 <= wait <= 14400:
        raise ValueError("Unbounded wait")
    os.umask(0o077)
    deadline = time.monotonic() + wait
    guard(panel, src)
    guard(panel, dest)
    index, clocks, ends, spans, starts = cohort(panel)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    scratch = dest / "pairs"
    scratch.mkdir(mode=0o700, exist_ok=True)
    pairs = sorted(prior.pairs(), key=lambda ab: ab[0] not in ROSTER)
    with (dest / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (dest / "complete.json").exists():
            raise FileExistsError("Closed analysis")
        pins = {}
        collected = {k: [] for k in ("profiles", "mechanism", "audit")}
        for number, (a, b) in enumerate(pairs, 1):
            if pilot_only and a not in ROSTER:
                break
            ranges = windows(a, b, clocks, ends, spans)
            path = scratch / (a.sid + ".json")
            for c in (a, b):
                receipt = src / "receipts" / (c.sid + ".json")
                wait_for(receipt, panel, src, dest, deadline)
                pins[c.sid] = exports.digest(receipt)
            pair_pins = {c.sid: pins[c.sid] for c in (a, b)}
            if path.exists():
                obj = json.loads(path.read_bytes())
                if obj["pins"] != pair_pins:
                    raise ValueError("Changed inputs")
            else:
                samples = [
                    one_case(
                        panel, src, c, index, clocks, starts, {k: v[j] for k, v in ranges.items()}
                    )
                    for j, c in enumerate((a, b))
                ]
                obj = {"pins": pair_pins, "rows": block(a, b, *samples, ranges)}
                save(path, obj)
            for key, rows in obj["rows"].items():
                collected[key].extend(rows)
            print(time.strftime("%F %T %Z"), f"{number}/116", a.sid, b.sid, "paired", flush=True)
            if number == 12:
                print(
                    "Pilot reference max absolute rate error",
                    pilot_check(collected["profiles"]),
                    flush=True,
                )
        if pilot_only:
            return
        wait_for(src / "complete.json", panel, src, dest, deadline)
        proof = json.loads((src / "complete.json").read_bytes())
        if proof["cases"] != 232 or proof["receipts"] != pins:
            raise ValueError("Incomplete or inconsistent results")
        pilot_check(collected["profiles"])
        for name, rows in collected.items():
            write(dest / (name + ".csv"), rows)
        save(
            dest / "complete.json",
            {
                "pairs": len(pairs),
                "files": {k: exports.digest(dest / (k + ".csv")) for k in collected},
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "src", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--wait", type=int, default=0)
    cli.add_argument("--pilot-only", action="store_true")
    main(**vars(cli.parse_args()))
