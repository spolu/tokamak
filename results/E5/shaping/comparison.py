"""Join Gkeyll and model profiles by case AND native frame. No interpolation or substitution."""

import argparse
import os
from pathlib import Path

import numpy as np
from freerun import startup_metrics

from . import atlas
from . import profiles as p

CHECKPOINT = "5c9c2c0e885f4997e2472397460e2442609f8677624304043fa30e429bdfee5b"
LAST = 1000


def align(end):
    p.require(520 <= end <= 1047, "Unknown endpoint")
    stop = min(end, LAST)
    # The retained Gkeyll slab starts at G_(end-199), not G_(end-200).
    return stop, slice(stop - end + 100, stop - end + 200)


def native(plane, t, end, cells):
    stop, sl = align(end)
    p.require(
        len(t) == 200 and np.all(abs(t[sl] * 1e6 - 2 * np.arange(stop - 99, stop + 1)) < 0.05),
        "Native clock",
    )
    rows = p.reduce_window(plane, sl)
    times = [round(float(t[sl][j] * 1e6), 6) for j in (0, -1)]
    return {
        cell: [
            *times,
            [
                None if r[k] is None else [r[k], r[k + "_se"], r[k + "_short"], r[k + "_drift"]]
                for k in p.METRICS
            ],
        ]
        for cell, r in zip(cells, rows, strict=True)
    }


def reference(c, meta, rec, cuts, geometry):
    end = round(rec["B"][12][1] / 2)
    stop, _ = align(end)
    if end == stop:
        return rec["B"]
    # The final Gkeyll window extends beyond 2 ms: recompute, never shift the labels.
    ref, t, geo = p.reference_cut(c, meta)
    p.require(round(float(1e6 * t[-1]) / 2) == end, "Case clock")
    cells = tuple(rec["B"])
    if cells == p.RADII:
        ref = p.full_cut(c, meta, cuts, geometry, geo, ref, None)
    return native(ref, t, end, cells)


def prediction(z, key, stop):
    p.require(int(z[key + "_end"]) == stop, "Wrong model window")
    if int(z["valid"]) < stop:
        p.require(key + "_values" not in z, "Estimate past failed rollout")
        return {}
    values, se, flags, bad = (z[key + "_" + k] for k in ("values", "se", "flags", "invalid"))
    p.require(
        values.shape == se.shape == (15, 34) and flags.shape == (15, 34, 2) and bad.shape == (6, 34),
        "Profile dimensions",
    )
    window = {}
    for i, cell in enumerate(p.RADII):
        group = []
        for k, (_, _, unit) in p.METRICS.items():
            j = startup_metrics.METRICS.index(k)
            if bad[:2, i].any():
                p.require(np.isnan(values[j, i]), "Expected density gap")
                group.append(None)
                continue
            v, e = values[j, i] / unit, se[j, i] / unit
            short, drift = map(int, flags[j, i])
            p.require(
                np.isfinite(v) and ((np.isfinite(e) and e >= 0) or (np.isnan(e) and short)),
                "Invalid profile",
            )
            group.append([float(v), None if np.isnan(e) else float(e), short, drift])
        window[cell] = [(stop - 99) * 2, stop * 2, group]
    return window


def merge(rec, c, meta, stats, cuts, geometry):
    ref = reference(c, meta, rec, cuts, geometry)
    end = round(rec["B"][12][1] / 2)
    stop, _ = align(end)
    # G is nominally time-matched, M the corresponding neural window, F the fixed 2 ms window.
    rec.update(G=ref, M={}, F={}, stop=stop, reason="", valid=None)
    if stats is None:
        return
    p.guard(stats)
    with np.load(stats, allow_pickle=False) as z:
        p.require(
            str(z["sid"]) == c.sid
            and int(z["endpoint"]) == end
            and str(z["marker"]) == meta["pin"]
            and str(z["checkpoint"]) == CHECKPOINT
            and tuple(z["metrics"]) == startup_metrics.METRICS,
            "Prediction identity",
        )
        n, why = int(z["valid"]), str(z["reason"])
        p.require(
            (why in ("nonfinite", "runaway") and 0 <= n < LAST) or (why == "" and n == LAST),
            "Truncated prediction",
        )
        rec.update(
            M=prediction(z, "matched", stop), F=prediction(z, "fixed", LAST), valid=n, reason=why
        )
        if end >= LAST:
            p.require(rec["M"] == rec["F"], "Two predictions at one age")
        for key in ("M", "F"):
            for i, slot in rec[key].items():
                if i in ref and (key == "M" or end >= LAST):
                    p.require(
                        max(abs(slot[j] - ref[i][j]) for j in (0, 1)) < 0.05,
                        "Comparison clock mismatch",
                    )


def join(source, index, cuts, geometry, stats, partial=False):
    p.guard(source, index, cuts, geometry, stats)
    cases = atlas.load(source)
    cohort = p.panel(index)
    seen = 0
    for rec, (c, meta) in zip(cases, cohort.items(), strict=True):
        p.require(c.sid == rec["run"], "Case order")
        path = stats / (c.sid + ".npz")
        p.require(partial or path.is_file(), "Missing pilot outputs")
        seen += int(path.is_file())
        merge(rec, c, meta, path if path.is_file() else None, cuts, geometry)
    p.require(
        sum(r["stop"] == LAST for r in cases) == 10
        and (partial or all(tuple(r["B"]) == p.RADII for r in cases)),
        "Incomplete Gkeyll coverage",
    )
    print(
        "Gkeyll cuts",
        sum(tuple(r["B"]) == p.RADII for r in cases),
        "model reports",
        seen,
        "of",
        len(cases),
    )
    return cases


def export(dest, **kwargs):
    p.guard(dest)
    cases = join(**kwargs)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "index.html").open("x") as out:
        out.write(atlas.build_html(cases, pilot=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "index", "cuts", "geometry", "stats", "dest"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    export(**vars(parser.parse_args()))
