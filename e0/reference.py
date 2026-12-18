"""Private E0 reference inputs from an exported run. No model or normalization fit."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from e0 import moment9
from e0.catalog import REVISIONS, STEP, capture_row
from e0.manifest import PIN, digest
from e0.physics import CORE, EV, UNITS

RHO = (0.9, 1.0, 1.2)
LOCATIONS = ("edge", "separatrix", "SOL")
WINDOW = 100
HISTORY = 8
POSITIVE = ("ne", "ni", "Tpar_e", "Tpar_i", "Tperp_e", "Tperp_i")
THERMODYNAMIC = [CORE.index(k) for k in POSITIVE]


def midplane(x, z):
    # gather_metadata.py: tcv_nt normalization, slice('scalar', [r/a,'avg',0.0]).
    # PyGkyl selects nearest edge index, capped to the last cell, not nearest center.
    # The simulation input and PyGkyl config give the same three indices on 36 cells.
    def indices(axis, lcfs, shift):
        a = (axis - np.sqrt(axis * (axis - 2 * shift * lcfs + 2 * shift * axis))) / shift
        rho = 1 + (x - 0.04) / a
        return np.argmin(abs(rho[:-1, None] - np.array(RHO)), axis=0)

    ix = indices(0.8868, 1.0875, 1.0)
    actual = indices(0.8727315068, 1.0968432365089495, 0.2)
    if not np.array_equal(ix, actual):
        raise ValueError("Input and analysis coordinates disagree; inspect before pooling")
    iz = int(np.argmin(abs(z[:-1])))
    if abs(z[iz]) > 1e-8 or len(set(ix)) != 3:
        raise ValueError("No unambiguous midplane")
    return ix, iz


def last_pair(frame, time_s):
    """Right-closed nominal A and B; preserve solver jitter, never bridge a gap."""
    frame = np.asarray(frame)
    time_s = np.asarray(time_s)
    if (
        frame.ndim != 1
        or frame.shape != time_s.shape
        or len(frame) < 2 * WINDOW
        or not np.isfinite(time_s).all()
        or np.any(np.diff(frame) <= 0)
        or np.any(np.diff(time_s) <= 0)
        or np.any(np.diff(frame[-2 * WINDOW :]) != 1)
        or np.max(abs(time_s - STEP * frame)) > 1e-7
    ):
        raise ValueError("Cannot form two complete 200 us windows")
    return slice(-2 * WINDOW, None)


def reference_revision(revisions, frame):
    """Do not attribute a solver switch to turbulence in the paired reference."""
    if len(revisions) != len(frame) or not set(revisions) <= set(REVISIONS):
        raise ValueError("Missing or unknown solver revision")
    if len(set(revisions[-2 * WINDOW :])) != 1:
        raise ValueError("Solver revision changes inside reference pair")
    return revisions[-1]


def forecast_targets(frame):
    """Mask over transitions: eight consecutive input frames plus the target."""
    frame = np.asarray(frame)
    if (
        frame.ndim != 1
        or frame.dtype.kind not in "iu"
        or len(frame) < 2
        or np.any(frame[1:] <= frame[:-1])
    ):
        raise ValueError("Invalid frame IDs")
    eligible = np.zeros(len(frame) - 1, dtype=bool)
    # Strictly increasing integer IDs: span of eight implies every intervening frame.
    eligible[HISTORY - 1 :] = frame[HISTORY:] - frame[:-HISTORY] == HISTORY
    return eligible


def moments_for_persistence(x, frame, batch=8, *, revisions=None):
    """Per-field training statistics and raw squared increments. Count transitions, not files."""
    native = isinstance(x, moment9.Moment9)
    if len(frame) != len(x) or x.ndim != 5 or x.shape[1] != 9:
        raise ValueError("Invalid core shape")
    total, squares, se = np.zeros((3, 9), dtype=np.float64)
    adjacent = np.diff(frame) == 1
    # Keep all adjacent increments for diagnostics, but E1 scores only origins
    # with a complete eight-frame input. The mask spans processing batches.
    eligible = forecast_targets(frame)
    forecast_se = np.zeros_like(se)
    # Influence diagnostics only. Never clip a state or omit a transition.
    largest = np.zeros((len(CORE), 10))
    nonpositive = np.zeros(len(POSITIVE), dtype=np.int64)
    flagged_se = np.zeros_like(se)
    flagged_cells = 0
    switch = np.zeros_like(adjacent)
    if revisions is not None:
        rev = np.asarray(revisions)
        if rev.shape != (len(frame),):
            raise ValueError("Wrong number of solver revisions")
        switch = adjacent & (rev[1:] != rev[:-1])
    switch_se = np.zeros_like(se)
    cells = int(np.prod(x.shape[2:]))
    for i in range(0, len(x), batch):
        j = min(i + batch, len(x))
        left = max(0, i - 1)
        block = np.asarray(x[left:j], dtype=np.float64)
        v = block[i - left :]
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite core")
        total += v.sum(axis=(0, 2, 3, 4))
        squares += (v * v).sum(axis=(0, 2, 3, 4))
        bad = moment9.nonpositive(block) if native else block[:, THERMODYNAMIC] <= 0
        nonpositive += bad[i - left :].sum(axis=(0, 2, 3, 4))
        flagged = bad.any(axis=1)
        sq = np.diff(block, axis=0) ** 2
        se += sq[adjacent[left : j - 1]].sum(axis=(0, 2, 3, 4))
        switch_se += sq[switch[left : j - 1]].sum(axis=(0, 2, 3, 4))
        selected = eligible[left : j - 1]
        if selected.any():
            q = sq[selected]
            forecast_se += q.sum(axis=(0, 2, 3, 4))
            endpoints = (flagged[:-1] | flagged[1:])[selected]
            flagged_cells += int(endpoints.sum())
            flagged_se += np.moveaxis(q, 1, -1)[endpoints].sum(axis=0)
            merged = np.concatenate([largest, np.moveaxis(q, 1, 0).reshape(len(CORE), -1)], axis=1)
            merged.partition(-10, axis=1)
            largest = merged[:, -10:].copy()
    return {
        "total": total,
        "squares": squares,
        "cell_count": cells * len(frame),
        "delta_squared": se,
        "transition_cells": int(adjacent.sum()) * cells,
        "forecast_cells": int(eligible.sum()) * cells,
        "forecast_origins": int(eligible.sum()),
        "forecast_delta_squared": forecast_se,
        "forecast_top10_squared": largest.sum(axis=1),
        "nonpositive": nonpositive,
        "flagged_cells": flagged_cells,
        "flagged_delta_squared": flagged_se,
        "revision_switch_cells": int(switch.sum()) * cells,
        "revision_switch_delta_squared": switch_se,
    }


def plane(core, extended, labels, geometry, ix, iz):
    """Rebuild velocities directly from exported geometry and adjacent potential cells."""
    x, y, z = [geometry[k] for k in "xyz"]
    dy = y[1] - y[0]

    def cut(arr):
        return cut_at(arr, ix, iz)

    def derivative(arr):
        # Avoid a copy of the full 3D time history. The three radii and z=0 are interior.
        dx = (cut_at(arr, ix + 1, iz) - cut_at(arr, ix - 1, iz)) / (x[ix + 1] - x[ix - 1])[:, None]
        dz = (cut_at(arr, ix, iz + 1) - cut_at(arr, ix, iz - 1)) / (z[iz + 1] - z[iz - 1])
        return np.stack((dx, np.gradient(cut(arr), dy, axis=-1), dz), axis=-1)

    def cut_at(arr, i, k):
        return np.take(arr[..., k], i, axis=-2).astype("f8")

    if ix.min() < 1 or ix.max() >= len(x) - 2 or not 1 <= iz < len(z) - 2:
        raise ValueError("Midplane requires interior x and z cells")
    b = cut(geometry["bmag"])
    jac = cut(geometry["jacobgeo"])
    cov = np.moveaxis(cut(geometry["b_i"]), 0, -1)
    if not (np.all(jac > 0) and np.all(b > 0)):
        raise ValueError("Invalid metric")
    exb = np.cross(cov, derivative(core[:, 8])) / (jac * b)[..., None]
    gb = np.cross(cov, derivative(geometry["bmag"]))[..., 0] / (jac * b**2)
    # gij is contravariant (xx,xy,xz,yy,yz,zz). v^T g_cov v = |v^T L|^2.
    packed = np.moveaxis(cut(geometry["gij"]), 0, -1)
    inverse = packed[..., [[0, 1, 2], [1, 3, 4], [2, 4, 5]]]
    transform = np.linalg.cholesky(np.linalg.inv(inverse))
    physical = np.einsum("tlyi,lyij->tlyj", exb, transform)
    weight = jac.copy()
    weight[:, [0, -1]] *= 0.5
    weight /= weight.sum(axis=-1, keepdims=True)
    values = {"velocity": physical, "weight": weight, "dy_m": dy, "x_m": x[ix], "phi": cut(core[:, 8])}
    values.update(exb_x=exb[..., 0], grad_b_x=gb, ue=cut(core[:, 2]), ui=cut(core[:, 3]))
    errors = {}
    for c, (s, tag, sign) in enumerate((("elc", "e", -1), ("ion", "i", 1))):
        n = cut(core[:, c])
        par = cut(core[:, 4 + c])
        perp = cut(core[:, 6 + c])
        temp = (par + 2 * perp) / 3
        vr = exb[..., 0] + sign * perp * gb
        gamma = n * vr
        ref = {}
        for quantity, pred in [("vr", vr), ("Gamma", gamma), ("thermal", 1.5 * EV * temp * gamma)]:
            name = s + "_" + quantity
            (idx,) = [j for j, (k, comp, _) in enumerate(labels) if k == name and comp == 0]
            true = cut(extended[:, idx])
            ref[quantity] = true
            scale = np.sqrt(np.mean(true**2))
            delta = pred - true
            errors[name] = [np.sqrt(np.mean(delta**2)), scale, np.max(np.abs(delta))]
        values.update(
            {
                "n" + tag: n,
                "T" + tag: temp,
                "Tpar" + tag: par,
                "Tperp" + tag: perp,
                "Gamma" + tag: ref["Gamma"],
                "thermal" + tag: ref["thermal"],
            }
        )
    if not all(np.isfinite(v).all() for v in [*values.values(), *errors.values()]):
        raise ValueError("Nonfinite midplane data")
    return {**values, "check_names": list(errors), "check_rmse_rms_max": list(errors.values())}


def prepare(root, dest, *, extension=False, validation=False):
    sid = capture_row(root.name, extension=extension, validation=validation)["id"]

    def read(name):
        return json.loads((root / name).read_text())

    report = read("report.json")
    a = read("core/index.json")
    b = read("extended/index.json")
    if (
        report["id"] != sid
        or report["capture"]["manifest_sha256"] != PIN
        or report["capture"]["id"] != sid
        or tuple(a["fields"]) != CORE
        or tuple(a["units"]) != UNITS
        or any(a[k] != b[k] for k in ("frame", "time_s", "revision"))
    ):
        raise ValueError("Mismatched identities, fields or clocks")
    for folder, names in [
        ("core", ("index.json", "geometry.npz", "fields.npy")),
        ("extended", ("index.json", "fields.npy")),
    ]:
        for name in names:
            if digest(root / folder / name) != report["exports"][folder]["files"][name]["sha256"]:
                raise ValueError("Export checksum mismatch")
    frame = np.array(a["frame"])
    time_s = np.array(a["time_s"])
    sel = last_pair(frame, time_s)
    rev = reference_revision(a["revision"], frame)
    core = np.load(root / "core/fields.npy", mmap_mode="r", allow_pickle=False)
    extended = np.load(root / "extended/fields.npy", mmap_mode="r", allow_pickle=False)
    if extended.shape != (len(core), len(b["fields_component_units"]), *core.shape[2:]):
        raise ValueError("Mismatched shapes")
    with np.load(root / "core/geometry.npz", allow_pickle=False) as g:
        ix, iz = midplane(g["x"], g["z"])
        data = plane(core[sel], extended[sel], b["fields_component_units"], g, ix, iz)
    stats = moments_for_persistence(core, frame, revisions=a["revision"])
    view = moment9.Moment9(core, extended, a, b)
    extra = moments_for_persistence(view, frame, revisions=a["revision"])
    stats.update({"m9_" + k: v for k, v in extra.items()})
    stats.update(
        moment9=view.cut(sel, ix, iz), moment9_fields=moment9.FIELDS, moment9_identity=view.checks()
    )
    tmp = dest.with_suffix(".partial")
    if dest.exists():
        raise FileExistsError(dest)
    with tmp.open("xb") as f:
        np.savez(
            f,
            id=sid,
            report_hash=digest(root / "report.json"),
            manifest=PIN,
            reference_revision=rev,
            ix=ix,
            iz=iz,
            frame=frame[sel],
            time_s=time_s[sel],
            **stats,
            **data,
        )
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(dest)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    prepare(args.root, args.dest)
