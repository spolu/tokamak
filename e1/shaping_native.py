"""Frame-zero-only TCV initialization. Use the original deck and E0 native P1 reduction."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from e0 import native, physics
from e0.moment9 import FIELDS

from forecast import data, exports
from shaping_grid import POWERS, shapes

REV = "75c25360e3deae1c3209b9c8ba1b8a197560d170"
DECK = "b58c95e88161155d815a3de3e1538117fdb92b7b8b644cdabd8d505e35e659c8"
TARBALL = "a25b5dc2b8a6ea596a9b7785d9f1173a02050df80f3548eadb3400202194afb5"
SCALES = "e5c37cc93d185d24aba3165863673ccf484c268e413b39d6a5d65defccfb6f63"
RMS_LIMIT = 5e-5
PEAK_LIMIT = 2e-3
CONTROLS = ("s000", "s016", "s204", "s252")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def deck(path):
    check(exports.digest(path) == DECK, "Input deck")
    text = path.read_text()
    a = text.index("  // Initialize simulation.")
    b = text.index("  freeresources:", a)
    # No restart path, integration step, distribution write or solver evolution.
    out = (
        text[:a]
        + """  if (app_args.is_restart) return 2;
  gkyl_gyrokinetic_app_apply_ic(app, 0.0);
  gkyl_gyrokinetic_app_write_conf(app, 0.0, 0);
"""
        + text[b + len("  freeresources:") :]
    )
    check(
        out.count("gkyl_gyrokinetic_app_apply_ic(") == 1 and "gkyl_gyrokinetic_update(" not in out,
        "Initializer only",
    )
    return out


def modal(raw, n):
    h = native.header(raw)
    native.validate(raw, h)
    check(
        h.cells == data.GRID and h.dtype == "<f8" and h.components == n * 8 and h.kind in (1, 3),
        "Grid layout",
    )
    check(
        h.meta["frame"] == 0
        and h.meta["time"] == 0
        and h.meta["basisType"] == "serendipity"
        and h.meta["polyOrder"] == 1,
        "Expected G0 P1",
    )
    start = h.offset
    if h.kind == 3:
        check(
            np.frombuffer(raw, offset=start, dtype="<u8", count=8).tolist()
            == [1, 1, 1, 1, *data.GRID, 13824],
            "Non-serial array",
        )
        start += 64
    # Serial configuration-space Gkeyll output: component, z, y, x fastest first.
    array = np.frombuffer(raw, dtype=h.dtype, offset=start).reshape(*data.GRID, h.components)
    check(np.isfinite(array).all(), "Nonfinite DG coefficient")
    values = physics.average(array).astype("<f4")
    return h, values if n > 1 else values[0]


def validate(z, geo):
    check(
        z.shape == (9, *data.GRID)
        and z.dtype == np.dtype("<f4")
        and np.isfinite(z).all()
        and (z[:2] > 0).all(),
        "Bad G0",
    )
    check(
        np.all(z[6:8] > 0) and np.all(z[:2].astype(float) * z[4:6] > z[2:4].astype(float) ** 2),
        "Bad temperature",
    )
    for axis, n in zip("xyz", data.GRID, strict=True):
        check(geo[axis].shape == (n + 1,) and np.all(np.diff(geo[axis]) > 0), "Axes")
    for field, n in data.STATIC.items():
        v = geo[field]
        check(
            v.shape == (data.GRID if n == 1 else (n, *data.GRID))
            and v.dtype == np.dtype("<f4")
            and np.isfinite(v).all(),
            "Bad geometry field",
        )
    check(np.all(geo["bmag"] > 0) and np.all(geo["jacobgeo"] > 0), "Nonpositive geometry")
    xx, xy, xz, yy, yz, zz = geo["gij"].astype(float)
    check(
        np.all(xx > 0)
        and np.all(xx * yy - xy**2 > 0)
        and np.all(xx * yy * zz + 2 * xy * xz * yz - xx * yz**2 - yy * xz**2 - zz * xy**2 > 0),
        "Nonpositive metric",
    )


def reduce(folder):
    layout = None

    def load(name, n):
        nonlocal layout
        h, v = modal((folder / ("shape-" + name + ".gkyl")).read_bytes(), n)
        check(h.meta.get("Git_commit_hash", "")[:12] == REV[:12], "Solver revision")
        if layout is None:
            layout = h.lower, h.upper
        check(layout == (h.lower, h.upper), "Different geometry axes")
        return v

    geo = {k: load(k, n) for k, n in data.STATIC.items()}
    for axis, lower, upper, n in zip("xyz", *layout, data.GRID, strict=True):
        geo[axis] = np.linspace(lower, upper, n + 1)
    z = np.stack([load(("field" if k == "phi" else k) + "_0", 1) for k in FIELDS])
    validate(z, geo)
    return z, geo


def generate(binary, folder, point, power=1.0):
    check(point in shapes() and power in POWERS, "Unknown point")
    k, d, _ = point.controls
    args = f"kappa={k:.2f},delta={d:.3f},energy_srcCORE={power * 1e6:.0f},max_run_time=300,sim_name=shape"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        log = subprocess.run(
            [str(binary.resolve()), "-o", args],
            check=False,
            cwd=tmp,
            stdin=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            stdout=subprocess.PIPE,
            timeout=420,
        )
        if log.returncode:
            raise RuntimeError(
                f"Native initialization {point.shape} exit {log.returncode}: {log.stdout[-400:]!r}"
            )
        check(not any(Path(tmp).glob("*_1.gkyl")), "Unexpected evolution")
        return reduce(Path(tmp))


def compare(z, geo, expected, ref, scales):
    validate(z, geo)
    for k in "xyz":
        np.testing.assert_allclose(geo[k], ref[k], atol=1e-12, rtol=0)

    def static(g):
        return np.concatenate([g[k].reshape(n, *data.GRID) for k, n in data.STATIC.items()])

    diffs = []
    for a, b, key in [(z, expected, "fields"), (static(geo), static(ref), "geometry")]:
        unit = np.array(scales[key]["std"])[:, None, None, None]
        diffs.append((a.astype(float) - b) / unit)
    delta = np.concatenate(diffs)
    rms = np.sqrt(np.mean(delta**2, axis=(1, 2, 3)))
    peak = np.max(abs(delta), axis=(1, 2, 3))
    check(
        rms.max() <= RMS_LIMIT and peak.max() <= PEAK_LIMIT,
        f"Anchor mismatch {rms.max():.6g} {peak.max():.6g}",
    )
    return {"rms": rms.tolist(), "peak": peak.tolist()}


def verify_start(z, geo, refs, record):
    check(exports.digest(refs / "scales.json") == SCALES, "Scale drift")
    g = refs / (record["geometry"] + ".npz")
    x = refs / (record["sid"] + ".npy")
    check(
        exports.digest(g) == record["geometry"] and exports.digest(x) == record["file"],
        "Anchor digest",
    )
    with np.load(g, allow_pickle=False) as info:
        return compare(
            z,
            geo,
            np.load(x, allow_pickle=False),
            dict(info),
            json.loads((refs / "scales.json").read_bytes()),
        )
