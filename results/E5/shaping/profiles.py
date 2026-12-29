"""Shaping data: reduce verified Gkeyll cuts, never validation, test, or neural fields."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from forecast import data, e5_panel, exports
from freerun import radial

from e0 import moment9, reference

PINS = "f03ff758063fde2fc5bef43ff75e6b7bb0385df4a68a3543c7363e0defae2747"
SITES = (5, 12, 26)
RADII = tuple(range(1, 35))
POWERS = (0.1, 0.5, 1.0, 5.0)
KAPPAS = tuple(i / 10 for i in range(11, 19))
DELTAS = (-0.60, -0.45, -0.30, -0.15, 0.15, 0.30, 0.45, 0.60)
METRICS = {
    "ne": ("Electron density", "10¹⁸ m⁻³", 1e18),
    "Te": ("Electron temperature", "eV", 1),
    "Ti": ("Ion temperature", "eV", 1),
    "exb_turb": ("Turbulent particle flux", "10²⁰ m⁻² s⁻¹", 1e20),
    "Qe": ("Electron heat flux", "kW m⁻²", 1e3),
    "Qi": ("Ion heat flux", "kW m⁻²", 1e3),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def guard(*paths):
    for path in (*paths, Path(__file__).parent, exports.SPLIT.parent / "e1"):
        for p in (path, *path.resolve().parents):
            if any(os.path.lexists(p / tag) for tag in ("STOP", "HOLD")):
                raise RuntimeError("Stopped")


def panel(path):
    guard(path)
    index = json.loads(path.read_bytes())
    cases = e5_panel.training()
    pins = "".join(f"{c.sid}:{index[c.sid]['pin']}\n" for c in cases)
    require(hashlib.sha256(pins.encode()).hexdigest() == PINS, "Wrong training panel")
    return {c: index[c.sid] for c in cases}


def reference_cut(case, row):
    require(case in e5_panel.training(), "Not train220")
    paths = [
        Path(row[k]) for k in ("marker", "core/index.json", "extended/index.json", "reference.npz")
    ]
    guard(*paths)
    require(not any(p.is_symlink() for p in paths), "Linked input")
    marker, core, ext = (p.read_bytes() for p in paths[:3])
    e5_panel.inspect(case, marker, row["pin"], core, ext)
    meta = json.loads(marker)["objects"]
    exports.verify_file(paths[-1], meta["reference.npz"])
    frames, t, rev = data.clock(json.loads(core), json.loads(ext))
    sl = reference.last_pair(frames, t)
    revision = reference.reference_revision(list(rev), frames)
    require(np.array_equal(frames, np.arange(len(t))), "Frame gap")
    with np.load(paths[-1], allow_pickle=False) as z:
        require(
            str(z["id"]) == case.sid
            and str(z["manifest"]) == exports.PIN
            and tuple(z["moment9_fields"]) == moment9.FIELDS
            and tuple(z["ix"]) == SITES
            and int(z["iz"]) == 8
            and str(z["reference_revision"]) == revision,
            "Reference identity",
        )
        np.testing.assert_array_equal(z["frame"], frames[sl])
        np.testing.assert_array_equal(z["time_s"], t[sl])
        cut = radial.Plane(z["moment9"], z["exb_x"], z["grad_b_x"], z["weight"])
    return cut, t[sl], meta["core/geometry.npz"]


def expand(m, phi, geometry, check):
    """Use exactly the archived midplane and the two neighbors for the z derivative."""
    require(m.shape == (200, 8, 36, 24) and phi.shape == (200, 36, 24, 3), "Midplane layout")
    require(m.dtype == phi.dtype == np.dtype("<f4"), "Expected native fields")
    require(np.isfinite(m).all() and np.isfinite(phi).all(), "Nonfinite input")
    # No other cells may enter the radial operator. Poison them to catch a changed stencil.
    fields = np.full((200, 9, *data.GRID), np.nan, dtype="<f4")
    fields[:, :8, :, :, 8] = m
    fields[:, 8, :, :, 7:10] = phi
    plane = radial.midplane(fields, geometry, RADII)
    for name in ("fields", "exb", "grad_b", "weight"):
        values = getattr(plane, name)
        axis = 2 if name == "fields" else values.ndim - 2
        require(np.isfinite(values).all(), "Unsupported midplane stencil")
        np.testing.assert_array_equal(
            np.take(values, np.array(SITES) - 1, axis=axis), getattr(check, name)
        )
    return plane


def full_cut(case, row, cuts, geometry, geo, check, proof_pin):
    proof, path = (cuts / (case.sid + suffix) for suffix in (".json", ".npz"))
    g = geometry / (geo["sha256"] + ".npz")
    guard(proof, path, g)
    require(not any(p.is_symlink() for p in (proof, path, g)), "Linked cut")
    raw = proof.read_bytes()
    if proof_pin is not None:
        require(hashlib.sha256(raw).hexdigest() == proof_pin, "Changed proof")
    obj = json.loads(raw)
    require(
        obj["case"] == case.sid and obj["pin"] == row["pin"] and obj["sha256"] == exports.digest(path),
        "Cut identity",
    )
    exports.verify_file(g, geo)
    with np.load(path, allow_pickle=False) as z, np.load(g, allow_pickle=False) as info:
        return expand(z["m"], z["phi"], info, check)


def reduce_window(plane, sl):
    """Exclude whole radius-windows with nonpositive density. Never mask cells within a statistic."""
    f, v = plane.fields[sl], plane.exb[sl]
    require(len(f) == 100 and np.isfinite(f).all() and np.isfinite(v).all(), "Bad window")
    invalid = moment9.nonpositive(f).sum(axis=(0, 3))
    good = ~invalid[:2].any(axis=0)
    rows = [{"ne_bad": int(a), "ni_bad": int(b)} for a, b in invalid[:2].T]
    for r in rows:
        for k in METRICS:
            r.update({k: None, k + "_se": None, k + "_short": None, k + "_drift": None})
    if good.any():
        p = radial.Plane(f[:, :, good], v[:, good], plane.grad_b[good], plane.weight[good])
        means, errors, flags, _ = radial.window(p)
        for k, (_, _, unit) in METRICS.items():
            for i, j in enumerate(np.flatnonzero(good)):
                rows[j][k] = float(means[k][i] / unit)
                rows[j][k + "_se"] = float(errors[k][i] / unit)
                rows[j][k + "_short"], rows[j][k + "_drift"] = map(int, flags[k][i])
    return rows


def records(case, ref, times, full=None):
    cells = SITES if full is None else RADII
    for window, sl in [("A", slice(0, 100)), ("B", slice(100, 200))]:
        local = reduce_window(ref, sl)
        stats = local if full is None else reduce_window(full, sl)
        if full is not None:
            for j, r in zip(SITES, local, strict=True):
                for key, val in r.items():
                    other = stats[j - 1][key]
                    if val is None:
                        require(other is None, "Density exclusion changed")
                    else:
                        np.testing.assert_allclose(other, val, rtol=1e-10, atol=1e-10)
        for cell, values in zip(cells, stats, strict=True):
            yield dict(
                run=case.sid,
                kappa=case.kappa,
                delta=case.delta,
                power_MW=case.power,
                window=window,
                first_us=round(times[sl][0] * 1e6, 6),
                last_us=round(times[sl][-1] * 1e6, 6),
                cell=cell,
                x_cm=round((cell + 0.5) / 3 - 4, 6),
                **values,
            )


def export(index, dest, cuts=None, geometry=None, partial=False):
    guard(index, dest)
    require((cuts is None) == (geometry is None), "Need both cuts and geometry")
    require(not partial or cuts is not None, "No partial data path")
    roster = panel(index)
    proofs = {}
    if cuts is not None:
        guard(cuts, geometry)
        if partial:
            proofs = {c.sid: None for c in roster if (cuts / (c.sid + ".json")).is_file()}
        else:
            proofs = json.loads((cuts / "complete.json").read_bytes())["receipts"]
            require(set(proofs) == {c.sid for c in roster}, "Incomplete full panel")
    rows = []
    for case, row in roster.items():
        ref, times, geo = reference_cut(case, row)
        full = None
        if case.sid in proofs:
            full = full_cut(case, row, cuts, geometry, geo, ref, proofs[case.sid])
        rows.extend(records(case, ref, times, full))
    require(len(rows) == 2 * (220 * len(SITES) + 31 * len(proofs)), "Unexpected output size")
    guard(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "shaping.csv").open("x") as out:
        table = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    print(f"{len(roster)} train cases; {len(proofs)} with all radii read; {len(rows)} radius-windows")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("index", "dest", "cuts", "geometry"):
        p.add_argument("--" + arg, type=Path, required=arg in ("index", "dest"))
    p.add_argument("--partial", action="store_true")
    export(**vars(p.parse_args()))
