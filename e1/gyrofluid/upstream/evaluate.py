"""Postprocess upstream releases. No TCV Miller data or neural inputs."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from .run import digest, inspect


def write(path, rows):
    with path.open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def rms(x, weights=None):
    if weights is None:
        return np.sqrt(np.mean(x**2))
    return np.sqrt(np.average(x**2, weights=np.broadcast_to(weights, x.shape)))


def ratio(x, scale):
    return x / scale if scale else None


def split_steps(log, dt, period=1e-5, outputs=2):
    """SplitRK v5.2.0 nonadaptive branch advances full steps even on a short remainder."""
    found = re.findall(r"Using a timestep ([\d.eE+\-]+)", log)
    if len(found) != 1 or float(found[0]) != dt:
        raise ValueError("Unexpected internal step")
    calls = re.findall(r"(?:^|[\r\n])\s*\d\.\d+e[+-]\d+\s+(\d+)\s+(\d+)\s+", log)
    if len(calls) != outputs + 1 or calls[0] != ("1", "1"):
        raise ValueError("Missing SplitRK counters")
    counts = []
    for first, second in calls[1:]:
        steps, rem = divmod(int(first) - 1, 3)
        if rem or steps <= 0 or int(second) != 1 + 20 * steps:
            raise ValueError("Inconsistent split RHS counters")
        counts.append(steps)
    actual = np.cumsum(counts) * dt
    matched = np.isclose(actual, period * np.arange(1, outputs + 1), rtol=0, atol=1e-17)
    return counts, actual, matched


def read(folder, mode):
    from netCDF4 import Dataset

    p = folder / mode
    receipt = json.loads((p / "receipt.json").read_bytes())
    gem = mode == "gem"
    path = p / ("BOUT.dmp.0.nc" if gem else "output.nc")
    if receipt["mode"] != mode or receipt["exit"] or "failure" in receipt:
        raise ValueError("Unsuccessful upstream output")
    check = inspect(path, mode, 2e-5 if gem else 20)
    if check["sha256"] != receipt["sha256"] or check["samples"] != receipt["samples"]:
        raise ValueError("Changed output")
    with Dataset(path) as f:
        keys = list(check["fields"])
        if mode in ("thermal", "isothermal"):
            keys += ["vol2d", "Wall", "Sheath"]
        arrays = {k: np.asarray(f[k][:], dtype=float) for k in keys}
    if not gem:
        np.testing.assert_array_equal(check["samples"], np.arange(0, 21, 5))
    return arrays, receipt


def pulse(folders, label):
    data, bins, configs = [], set(), []
    for folder, amplitude in zip(folders, (0.1, 0), strict=True):
        for mode in ("thermal", "isothermal"):
            a, receipt = read(folder, mode)
            cfg = json.loads((folder / mode / "input.json").read_bytes())
            flags = cfg.pop("flags")
            if flags != ([] if mode == "thermal" else ["isothermal"]):
                raise ValueError("Isothermal toggle")
            if cfg["init"]["density"]["ntilde"].pop("amplitude") != amplitude:
                raise ValueError("Wrong common amplitude")
            for s in cfg["species"]:
                for key in ("density", "ppara", "pperp"):
                    if s["init"][key]["ntilde"].pop("amplitude") != amplitude:
                        raise ValueError("Wrong pulse amplitude")
            configs.append(cfg)
            bins.add((receipt["binary"], digest(folder / mode / "tcv.json")))
            data.append(a)
    if len(bins) != 1 or any(cfg != configs[0] for cfg in configs):
        raise ValueError("Unmatched control")
    for a in data:
        for key in ("vol2d", "Wall", "Sheath"):
            np.testing.assert_array_equal(a[key], data[0][key])
    for a, b in ((data[0], data[1]), (data[2], data[3])):
        for key in ("e-n", "i-n", "e-u", "i-u", "phi"):
            np.testing.assert_array_equal(a[key][0], b[key][0])
    weights = data[0]["vol2d"]
    interior = (data[0]["Wall"] == 0) & (data[0]["Sheath"] == 0)
    if not (weights > 0).all() or interior.all() or not interior.any():
        raise ValueError("Bad domain weights")
    rows = []
    for key, fields in data[0].items():
        if fields.ndim != 4:
            continue
        for i in range(1, len(fields)):
            # Always subtract each run's own initial state before subtraction of the control.
            a, b, c, d = (item[key][i] - item[key][0] for item in data)
            for region, w in (("all", weights), ("interior", weights * interior)):
                s, t = a - c, b - d
                rows.append(
                    {
                        "grid": label,
                        "dt": configs[0]["timestepper"]["dt"],
                        "field": key,
                        "time": i * 5,
                        "region": region,
                        "thermal": rms(a, w),
                        "iso": rms(b, w),
                        "raw_gap": rms(a - b, w),
                        "background_thermal": rms(c, w),
                        "background_iso": rms(d, w),
                        "signal_thermal": rms(s, w),
                        "signal_iso": rms(t, w),
                        "gap": rms(s - t, w),
                        "gap_over_signal": ratio(rms(s - t, w), rms(s, w)),
                        "gap_over_raw": ratio(rms(s - t, w), rms(a - b, w)),
                        "toroidal_mean_gap": rms((s - t).mean(axis=0), w),
                        "toroidal_fluctuation_gap": rms(s - t - (s - t).mean(axis=0), w),
                    }
                )
    return rows


def step_test(base):
    rows = []
    for mode in ("thermal", "isothermal", "feltor"):
        (a, old), (b, new) = [read(base / sub, mode) for sub in ("coarse", "fine")]
        if old["binary"] != new["binary"]:
            raise ValueError("Changed binary")
        for key, x in a.items():
            if x.ndim != 4:
                continue
            y = b[key]
            np.testing.assert_array_equal(x[0], y[0])
            rows.append(
                {
                    "mode": mode,
                    "field": key,
                    "coarse_change": rms(x[-1] - x[0]),
                    "fine_change": rms(y[-1] - y[0]),
                    "error": rms(x[-1] - y[-1]),
                    "relative": ratio(rms(x[-1] - y[-1]), rms(y[-1] - y[0])),
                    "coarse_s": old["elapsed"],
                    "fine_s": new["elapsed"],
                }
            )
    return rows


def cyclone(paths):
    cases = []
    for base, dt in zip(paths, (2e-6, 1e-6, 5e-7), strict=True):
        arr, record = read(base, "gem")
        log = (base / "gem/stdout.log").read_text()
        steps, actual, good = split_steps(log, dt)
        np.testing.assert_allclose(record["samples"], [0, 1e-5, 2e-5], atol=1e-16, rtol=0)
        cases.append((arr, record, steps, actual, good))
    if len({c[1]["binary"] for c in cases}) != 1:
        raise ValueError("Changed GEM build")
    rows = []
    for j in (0, 1):
        a, b = cases[j], cases[j + 1]
        for k, x in a[0].items():
            # BOUT++ includes guard cells. Use only 64 x 32 x 32 physical cells.
            ix = np.s_[:, 2:-2, 2:-2, :]
            x, y = x[ix], b[0][k][ix]
            if x.shape != (3, 64, 32, 32) or y.shape != x.shape:
                raise ValueError("Wrong Cyclone grid")
            np.testing.assert_array_equal(x[0], y[0])
            for i in (1, 2):
                matched = a[-1][i - 1] and b[-1][i - 1]
                denom = rms(y[i] - y[0])
                rows.append(
                    {
                        "field": k,
                        "nominal_time": i * 1e-5,
                        "first_steps": a[2][i - 1],
                        "second_steps": b[2][i - 1],
                        "first_age": a[3][i - 1],
                        "second_age": b[3][i - 1],
                        "first_s": a[1]["elapsed"],
                        "second_s": b[1]["elapsed"],
                        "first_change": rms(x[i] - x[0]),
                        "second_change": denom,
                        "clock_ok": int(matched),
                        "relative": ratio(rms(x[i] - y[i]), denom) if matched else None,
                    }
                )
    return rows


def run(root, out, refined=False):
    out.mkdir(exist_ok=False, parents=True)

    def job(n):
        return root / f"pulse{n:02d}/fetched/out"

    rows = []
    for step in ("coarse", "fine"):
        rows.extend(pulse((job(4) / step, job(5) / step), "24x40x8"))
    if refined:
        rows.extend(pulse((job(7) / "pulse", job(7) / "control"), "48x80x16"))
    write(out / "feltor-pulse.csv", rows)
    write(out / "feltor-steps.csv", step_test(job(4)))
    write(out / "gem.csv", cyclone([job(6) / "step5", job(3) / "coarse", job(3) / "fine"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--refined", action="store_true")
    args = p.parse_args()
    run(args.root, args.out, args.refined)
