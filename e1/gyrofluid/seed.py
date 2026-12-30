"""Offline Gkeyll early-mode diagnostics. No solver or fit imports this module."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from forecast import exports
from gyrofluid import inputs, onset, start

MONITORS = (
    "adapt_sources_particle",
    "adapt_sources_temperature",
    "bflux_xlower_integrated_HamiltonianMoments",
    "source_integrated_moms",
)


def location(field):
    """Fixed seam between the last and first y cells; no fitted phase."""
    if field.ndim != 3 or not np.isfinite(field).all():
        raise ValueError("Invalid x,y,z field")
    d = field - field[:, :1]
    d -= d.mean(1, keepdims=True)
    p = (d * d).sum(axis=(0, 2))
    power = p.sum()
    dipole = ((d[:, 0] - d[:, -1]) ** 2).sum() / 2
    pairs = p + np.roll(p, 1)
    if not power:
        return {"rms": 0.0, "seam": None, "rank": None, "dipole": None, "ties": None}
    return {
        "rms": np.sqrt(power / d.size),
        "seam": pairs[0] / power,
        "rank": 1 + int(np.sum(pairs > pairs[0])),
        "dipole": dipole / power,
        "ties": int(np.sum(pairs == pairs[0])),
    }


def audit(folder, case, proof):
    """Separate nominal feedback request from the code's realized source diagnostic."""
    exports.manifest(proof, case)
    meta = json.loads(proof)["objects"]
    rows = []
    for species in ("elc", "ion"):
        clock = None
        monitors = []
        for name, nc in zip(MONITORS, (2, 2, 3, 3), strict=True):
            f = folder / case.sid / (species + "_" + name + ".npz")
            inputs.guard(f)
            exports.verify_file(f, meta["extended/series/" + f.name])
            with np.load(f, allow_pickle=False) as rec:
                t, y, keep = (rec[k] for k in ("time_s", "values", "latest_branch"))
                np.testing.assert_array_equal(
                    keep, np.r_[t[:-1] < np.minimum.accumulate(t[::-1])[::-1][1:], True]
                )
                if keep.dtype != np.bool_ or y.shape != (len(t), nc) or not np.isfinite(t).all():
                    raise ValueError("Bad monitor")
                if clock is None:
                    clock = t[keep]
                np.testing.assert_array_equal(t[keep], clock)
                monitors.append(y[keep].astype(float))
        ix = (clock > 0) & (clock < 16e-6)
        if ix.sum() < 790 or np.max(np.diff(clock[ix])) > 3e-8:
            raise ValueError("Incomplete diagnostic interval")
        n, temp, wall, source = [v[ix] for v in monitors]
        if not all(np.isfinite(v).all() for v in (n, temp, wall, source)):
            raise ValueError("Nonfinite source monitor")
        if (n[:, 0] <= 0).any() or not np.all(
            (temp[:, 0] > 10 * start.EV) & (temp[:, 0] < 5000 * start.EV)
        ):
            raise ValueError("Check source temperature limits before inferring target")
        gross = 1.5e-6 * n[:, 0] * temp[:, 0]
        loss = wall[:, 2] * 1.0e-6
        request = gross - loss
        rows.append(
            {
                "run": case.sid,
                "species": species,
                "samples": ix.sum(),
                "first_us": clock[ix][0] * 1.0e6,
                "last_us": clock[ix][-1] * 1.0e6,
                "median_MW": np.median(request),
                "min_MW": np.min(request),
                "max_MW": np.max(request),
                "mean_nominal_MW": gross.mean(),
                "mean_inner_MW": loss.mean(),
                "mean_H_source_MW": source[:, 2].mean() * 1e-6,
                "mean_H_net_inner_MW": (source[:, 2] * 1e-6 - loss).mean(),
                "temp_min_eV": temp[:, 0].min() / start.EV,
                "temp_max_eV": temp[:, 0].max() / start.EV,
            }
        )
    return rows


def run(root, folder, out):
    inputs.guard(root, folder, out)
    tables = {"power-audit": [], "seam": []}
    for case, clock, rev, fields, _ in onset.references(root):
        if case.sid in start.PILOT:
            proof = (root / "h1/receipts" / case.prefix / exports.MARKER).read_bytes()
            tables["power-audit"] += audit(folder, case, proof)
        for t in range(1, 6):
            for name, f in fields.items():
                for label, a in (("domain", f[t]), ("inner", f[t, :2])):
                    tables["seam"].append(
                        dict(
                            run=case.sid,
                            revision=rev[t],
                            frame=t,
                            us=clock[t],
                            field=name,
                            region=label,
                            **location(a),
                        )
                    )
    inputs.guard(out)
    out.mkdir(exist_ok=False, parents=True)
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("x", newline="") as out_file:
            writer = csv.DictWriter(out_file, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    run(args.root, args.folder, args.out)
