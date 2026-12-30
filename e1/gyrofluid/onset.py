"""Native onset diagnostic only. This module is not a dependency of any integration."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from forecast import data, exports

from . import inputs, start

STRIPS = {"inner": slice(0, 2), "shoulder": slice(8, 12), "open": slice(12, 16)}


def references(root):
    cases = (
        *exports.cohort("pilot"),
        *(c for c in exports.cohort("validation") if c.sid in start.VALID),
    )
    if len(cases) != 12 or len({c.sid for c in cases}) != 12:
        raise ValueError("Wrong pilot/validation roster")
    for case in cases:
        base = root / ("inputs" if case.role == "fit" else "eddies/inputs")
        path = base / case.prefix
        pin = root / "h1/receipts" / case.prefix / exports.MARKER
        inputs.guard(path / "core", path / "extended", pin, Path(__file__).parent)
        if exports.verify(base, case) != exports.digest(pin):
            raise ValueError("Changed marker")
        c, x = (json.loads((path / k / "index.json").read_bytes()) for k in ("core", "extended"))
        frame, clock, rev = data.clock(c, x)
        np.testing.assert_array_equal(frame[:101], np.arange(101))
        cols, p = data.columns(c, x)
        core, extra = (
            np.load(path / k / "fields.npy", mmap_mode="r", allow_pickle=False)
            for k in ("core", "extended")
        )
        fields = {
            "ne": extra[:101, cols[0]].astype(float) / start.N0,
            "ni": extra[:101, cols[1]].astype(float) / start.N0,
            "phi": core[:101, p].astype(float),
        }
        if not all(np.isfinite(v).all() for v in fields.values()):
            raise ValueError("Nonfinite native trajectory")
        g = inputs.geometry(path)
        j = g["jacobgeo"]
        np.testing.assert_array_equal(np.ptp(j, axis=1), 0)
        if not np.all(j > 0):
            raise ValueError("Bad weights")
        yield case, clock[:101] * 1e6, rev[:101], fields, j[:, 0, :]


def power(fields):
    # Subtract a common reference before centering; an identical ring is exactly zero.
    x = fields - fields[:, :, :1, :]
    d = x - x.mean(axis=2, keepdims=True)
    spec = np.abs(np.fft.rfft(d, axis=2, norm="forward")) ** 2
    spec[:, :, 1:-1] *= 2
    out = spec[:, :, 1:, :]
    np.testing.assert_allclose(out.sum(axis=2), (d * d).mean(axis=2), rtol=2e-13, atol=1e-32)
    return out


def first(x, threshold):
    ix = np.flatnonzero(x > threshold)
    return int(ix[0]) if len(ix) else None


def describe(p, j):
    radial = p.sum(axis=(1, 2))
    modes = p.sum(axis=(0, 2))
    weighted = (p * j[:, None, :]).sum(axis=(1, 2))
    total = radial.sum()
    if not total:
        return {
            key: None for key in ("peak_x", "mode", "mode_share", "one", "two", "one_J", "two_J")
        }
    return {
        "peak_x": radial.argmax(),
        "mode": 1 + modes.argmax(),
        "mode_share": modes.max() / total,
        "one": radial[0] / total,
        "two": radial[:2].sum() / total,
        "one_J": weighted[0] / weighted.sum(),
        "two_J": weighted[:2].sum() / weighted.sum(),
    }


def measure(case, clock, rev, fields, j):
    key = {"run": case.sid, "kappa": case.kappa, "delta": case.delta, "MW": case.power}
    spec = {name: power(f) for name, f in fields.items()}
    variance = spec["ne"].sum(axis=2)
    rms = np.sqrt(variance.mean(axis=(1, 2)))
    records = []
    for threshold in (1e-5, 1e-4, 1e-3):
        i = first(rms, threshold)
        for tag in ("ne", "ni", "phi") if threshold == 1e-4 else ("ne",):
            rec = {
                **key,
                "threshold": threshold,
                "field": tag,
                "frame": i,
                "us": None,
                "revision": None,
                "rms": None,
            }
            if i is not None:
                rec.update(
                    us=clock[i], revision=rev[i], rms=np.sqrt(spec[tag][i].sum(axis=1).mean())
                )
                rec.update(describe(spec[tag][i], j))
            else:
                rec.update(describe(np.zeros_like(spec[tag][0]), j))
            records.append(rec)
    times = key.copy()
    for name, sl in STRIPS.items():
        i = first(np.sqrt(variance[:, sl, :].mean(axis=(1, 2))), 0.01)
        times[name] = i
        times[name + "_us"] = None if i is None else clock[i]
    trace = []
    for i, v in enumerate(variance):
        trace.append(
            {
                "run": case.sid,
                "frame": i,
                "us": clock[i],
                "revision": rev[i],
                "rms": rms[i],
                **{f"x{k}": r for k, r in enumerate(np.sqrt(v.mean(axis=1)))},
            }
        )
    return records, times, trace


def run(root, out):
    inputs.guard(root, out)
    tables = {"crossing": [], "timing": [], "rings": []}
    for ref in references(root):
        records, times, trace = measure(*ref)
        tables["crossing"].extend(records)
        tables["timing"].append(times)
        tables["rings"].extend(trace)
    inputs.guard(out)
    out.mkdir(exist_ok=False, parents=True)
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
