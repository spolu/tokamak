"""E0-only input adapter. The forecast worker never sees the archive, targets or potential."""

import json

import numpy as np
from e0 import moment9

from forecast import data, exports, moment13
from gyrofluid import inputs, start

MODES = {"00194": 11, "00222": 7}
ORIGINS = {"cold": (0, 0), "growth": (4, 6), "early": (8, 8), "late": (100, 100)}
ORDERS = (4, 6, 9, 12)
STEPS = (250, 500)


def verify(root, sid):
    if sid not in MODES:
        raise ValueError("outside the two training pilots")
    (case,) = [c for c in exports.cohort("pilot") if c.sid == sid and c.power == 1.0]
    base = root / "inputs"
    src = base / case.prefix
    marker = root / "h1/receipts" / case.prefix / exports.MARKER
    inputs.guard(src, src / "core", src / "extended", marker)
    if exports.verify(base, case) != exports.digest(marker):
        raise ValueError("E0 marker changed")
    a, b = (json.loads((src / k / "index.json").read_bytes()) for k in ("core", "extended"))
    clock = data.clock(a, b)
    if not np.array_equal(clock[0][:102], np.arange(102)) or clock[1][0] != 0:
        raise ValueError("broken clock")
    cols, phi = data.columns(a, b)
    m3 = moment13.columns(b)
    x, y = (np.load(src / k / "fields.npy", mmap_mode="r") for k in ("core", "extended"))
    with np.load(src / "core/geometry.npz", allow_pickle=False) as g:
        geom = dict(g)
    chart = start.chart(geom)

    def state(t):
        values = np.concatenate([y[t, cols], x[t, phi][None], y[t, m3]]).astype(float)
        if values.shape != (13, *start.GRID) or not np.isfinite(values).all():
            raise ValueError("unusable diagnostic")
        values[9:] *= 1.0e30
        return values

    return chart, clock, state, geom


def check(f):
    bad = moment9.nonpositive(f[None, :9])[0]
    labels = ("ne", "ni", "Tpar_e", "Tpar_i", "Tperp_e", "Tperp_i")
    return {
        "bad_cells": int(bad.any(axis=0).sum()),
        **{k: int(r.sum()) for k, r in zip(labels, bad, strict=True)},
    }


def packet(chart, f):
    if check(f)["bad_cells"]:
        raise ValueError("nonphysical input")
    first = start.normalize(f[:9])
    m3 = f[9:].reshape(2, 2, *start.GRID) / (start.N0 * start.SPEED[:, None, None, None, None] ** 3)
    # Gkeyll M3perp contains v_parallel v_perp^2; w here is half of v_perp^2.
    m3[:, 1] *= 0.5
    a = np.concatenate([first, m3], axis=1)
    if a.shape != (2, 6, *start.GRID) or chart.shape != (20, 36, 16) or not np.isfinite(a).all():
        raise ValueError("packet fields")
    return (
        chart.transpose(1, 2, 0).astype("<f8").tobytes()
        + a.transpose(0, 2, 4, 3, 1).astype("<f8").tobytes()
    )


def origin(sid, label):
    return ORIGINS[label][tuple(MODES).index(sid)]


def interval(clock, frame):
    if not frame:
        return 2e-6
    if clock[2][frame] != clock[2][frame + 1]:
        raise ValueError("revision change")
    return float(clock[1][frame + 1] - clock[1][frame])


def prepare(root, *, orders=ORDERS):
    """Only initial 3D moments and the duration. Never export future states as inputs."""
    if orders not in (ORDERS, (9, 12)):
        raise ValueError("unapproved moment panel")
    jobs, files = [], {}
    for sid in MODES:
        chart, clock, state, _ = verify(root, sid)
        for label in ORIGINS:
            fr = origin(sid, label)
            f = state(fr)
            if bool(check(f)["bad_cells"]) != (label == "late"):
                raise ValueError("admission change")
            if label == "late":
                continue
            name = sid + "_" + label
            files["input/" + name + ".bin"] = packet(chart, f)
            for k in orders:
                for sub in STEPS:
                    jobs.append([name, k, sub, 8 if not fr else 1, interval(clock, fr)])
    files["input/jobs.json"] = json.dumps(jobs, separators=(",", ":")).encode()
    return files
