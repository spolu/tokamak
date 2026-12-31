"""Project verified E0 noise starts onto the raw gyrotropic ladder. Emit aggregates only."""

import argparse
import csv
import hashlib
import json
import mmap
import os
import struct
from contextlib import contextmanager
from itertools import product
from pathlib import Path

import numpy as np
from e0.manifest import PIN, admission
from e0.native import header, validate
from e0.noise import GRID, ORIGINS, RUN, STEM, blocks, check_frame
from e0.physics import CORNERS, EV, MASS, multiply, weak_divide
from numpy.polynomial.legendre import leggauss, legvander

N0, T0 = 2e19, 100.0  # m^-3, eV
REPORT = Path("results/E10/gyrofluid/hierarchy").absolute()
POWERS = tuple((d - 2 * j, j) for d in range(6) for j in range(d // 2 + 1))
NATIVE = ("M0", "M1", "M2par", "M2perp", "M3par", "M3perp")
# eval_3x2v_gkhyb_p1: rows (v,mu) = 00,01,10,11,20,21; columns spatial P1.
MODES = np.array(
    [
        [0, 1, 2, 3, 6, 7, 8, 16],
        [5, 12, 13, 14, 20, 21, 22, 27],
        [4, 9, 10, 11, 17, 18, 19, 26],
        [15, 23, 24, 25, 28, 29, 30, 31],
        [32, 33, 34, 35, 37, 38, 39, 43],
        [36, 40, 41, 42, 44, 45, 46, 47],
    ]
)


def axis_weights(mapped, order, degree, nodes):
    """Integrals of each power of a mapped P1 coordinate against orthonormal Legendre modes."""
    x, w = leggauss(nodes)
    basis = legvander(x, order) * np.sqrt(np.arange(order + 1) + 0.5)
    coord = mapped @ basis[:, :2].T
    return np.stack([(coord**p * w) @ basis for p in range(degree + 1)])


def weights(vmap, dv, mass):
    speed = np.sqrt(T0 * EV / mass)
    v = axis_weights(vmap[..., :2] / speed, 2, 5, 4)
    mu = axis_weights(vmap[..., 2:] / (T0 * EV), 1, 2, 2)
    w = np.stack([v[p, ..., :, None] * mu[j, ..., None, :] for p, j in POWERS], axis=-1)
    return w.reshape(*vmap.shape[:2], 6, len(POWERS)) * (np.pi * np.prod(dv) / (2 * mass * N0))


def integrate(slab, w):
    """Return J-weighted coefficients before B powers, with/without velocity modes."""
    if slab.shape[-3:] != (*w.shape[:2], 48) or not np.isfinite(slab).all():
        raise ValueError("Invalid kinetic slab")
    f = slab[..., MODES].reshape(*slab.shape[:-3], -1, 6, 8)
    a = w.reshape(-1, 6, len(POWERS))
    full = np.einsum("...vks,vkd->...ds", f, a, optimize=True)
    means = np.einsum("...vs,vd->...ds", f[..., 0, :], a[:, 0], optimize=True)
    return full, means


def spatial_quadrature():
    # N * B**2 * test has degree four per axis; GL2 would alias the projected slopes.
    x, w = leggauss(3)
    a, b, c = np.sqrt(3) * np.array(list(product(x, repeat=3))).T
    basis = np.stack([np.ones_like(a), a, b, c, a * b, a * c, b * c, a * b * c]) / np.sqrt(8)
    return basis, (basis * np.prod(list(product(w, repeat=3)), axis=1)).T


EVAL, PROJECT = spatial_quadrature()


def physical(field, j, bmag, jac):
    if j == 1:
        field = multiply(field, bmag)
    elif j == 2:
        field = ((field @ EVAL) * (bmag @ EVAL) ** 2) @ PROJECT
    return weak_divide(field, jac)


def guard(*paths):
    for path in paths:
        for base in {path.absolute(), path.resolve()}:
            for folder in (base, *base.parents):
                if any(os.path.lexists(folder / marker) for marker in ("HOLD", "STOP")):
                    raise RuntimeError(f"Stopped: {folder}")


def receipts(root):
    guard(root / "stage/native", root / "inputs", REPORT, Path(__file__).resolve().parent)
    row = admission(RUN)
    source = json.loads((root / "stage/source.json").read_bytes())
    plan = json.loads((root / "inputs/plan.json").read_bytes())
    verified = json.loads((root / "stage/verified.json").read_bytes())
    if (
        any((r["id"], r["manifest"]) != (RUN, PIN) for r in (source, plan))
        or not 0 < source["bytes"] <= row["listed_bytes"]
        or row["geometry_role"] != "fit"
        or row["power_MW"] != 0.5
        or plan["controls"] != [row[k] for k in ("kappa", "delta", "power_MW")]
        or any(verified[k]["sha256"] != v for k, v in plan["sha256"].items())
    ):
        raise ValueError("Wrong E0 noise source or plan")
    times = {}
    for case in plan["cases"]:
        if case["branch"] == "A":
            frame = case["origin"]
            if frame in times or case["revision"] != ORIGINS[frame]:
                raise ValueError("Wrong E0 control revision")
            for s in MASS:
                name = f"{STEM}-{s}_{frame}.gkyl"
                if case["sources"][s]["sha256"] != plan["sha256"][name]:
                    raise ValueError("Wrong E0 control source")
            times[frame] = case["times_s"][0]
    if times.keys() != ORIGINS.keys():
        raise ValueError("Missing E0 controls")
    return verified, times


@contextmanager
def checked(native, verified, key):
    guard(native, REPORT)
    path = native / f"{STEM}-{key}.gkyl"
    proof = verified[path.name]
    if (
        path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size == proof["bytes"] <= 510_000_000
    ):
        raise ValueError("Missing or invalid native file")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != proof["sha256"]:
            raise ValueError("Native digest mismatch")
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw:
            h = header(raw)
            if h.dtype != "<f8":
                raise ValueError("Expected native float64")
            validate(raw, h)
            yield h, raw, f


def spatial(native, verified, key, time, frame, bounds=None):
    with checked(native, verified, key) as (h, raw, _):
        # Static geometry is stamped with the later revision, even for early starts.
        check_frame(h, frame, time, ORIGINS[550 if frame == 0 else frame], False)
        if h.kind != 3 or (bounds is not None and (h.lower, h.upper) != bounds):
            raise ValueError("Spatial grid mismatch")
        out = np.empty((*h.cells, 8))
        (count,) = struct.unpack_from("<Q", raw, h.offset)
        pos = h.offset + 8
        for _ in range(count):
            box = struct.unpack_from("<7Q", raw, pos)
            pos += 56
            dest = out[tuple(slice(i - 1, k) for i, k in zip(box[:3], box[3:6], strict=True))]
            dest[:] = np.frombuffer(raw, "<f8", dest.size, pos).reshape(dest.shape)
            pos += dest.nbytes
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite spatial data")
        return out, (h.lower, h.upper)


def snapshot(native, verified, key, time, frame, bounds, w):
    out = np.empty((2, *GRID[:3], len(POWERS), 8))
    with checked(native, verified, key) as (h, raw, f):
        check_frame(h, frame, time, ORIGINS[frame], True)
        if (h.lower, h.upper) != bounds:
            raise ValueError("Phase grid mismatch")
        # Only touch MPI metadata through mmap. Stream one x slab at a time.
        layout = [(pos, lo, box.shape) for pos, lo, box in blocks(raw)]
        for pos, (x, y, z, v, mu), shape in layout:
            nx, ny, nz, nv, nm, _ = shape
            if (v, mu, nv, nm) != (0, 0, *GRID[3:]):
                raise ValueError("Unexpected split velocity domain")
            f.seek(pos)
            for i in range(x, x + nx):
                slab = np.fromfile(f, "<f8", np.prod(shape[1:])).reshape(shape[1:])
                out[:, i, y : y + ny, z : z + nz] = integrate(slab, w)
    return out


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def compare(full, ref):
    dg = rms(full - ref) / rms(ref)
    cell = rms(full[..., 0] - ref[..., 0]) / rms(ref[..., 0])
    if not (dg < 1e-10 and cell < 1e-10):
        raise ValueError(f"Native validation failed: DG {dg:g}, cell {cell:g}")
    return dg, cell


def measure(root, *, observe=None):
    """Optionally pass simultaneous projected means to a diagnostic, never to a worker."""
    verified, times = receipts(root)
    native = root / "stage/native"
    bmag, bounds = spatial(native, verified, "bmag_corn", 0.0, 0)
    half_y, half_z = 0.09213463587281424, np.pi - 5e-11
    spatial_bounds = ((0, -half_y, -half_z), (0.12, half_y, half_z))
    np.testing.assert_allclose(bounds, spatial_bounds, rtol=0, atol=1e-12)
    cmag, _ = spatial(native, verified, "cmag", 0.0, 0, bounds)
    b3, _ = spatial(native, verified, "B3", 0.0, 0, bounds)
    # geo_int uses interior quadrature nodes: C = J B / sqrt(g_33) = J B^3.
    jac = weak_divide(cmag, b3)
    if any(np.any(a @ CORNERS <= 0) for a in (b3, jac, bmag)):
        raise ValueError("Nonpositive geometry")
    rows = []
    for s, m in MASS.items():
        speed = np.sqrt(T0 * EV / m)
        with checked(native, verified, s + "_mapc2p_vel") as (h, raw, _):
            if (h.kind, h.cells, h.components, h.meta) != (1, GRID[3:], 4, {}):
                raise ValueError("Unexpected velocity map")
            edge = 1 / np.sqrt(2)
            np.testing.assert_allclose(
                (h.lower, h.upper), ((-edge, 0), (edge, 1)), rtol=0, atol=1e-14
            )
            vmap = np.frombuffer(raw, "<f8", offset=h.offset).reshape(*h.cells, 4).copy()
            if not np.isfinite(vmap).all() or np.any(vmap[..., 1::2] <= 0):
                raise ValueError("Invalid velocity map")
            w = weights(vmap, np.subtract(h.upper, h.lower) / h.cells, m)
            phase = (bounds[0] + h.lower, bounds[1] + h.upper)
        for frame, time in times.items():
            full, means = snapshot(native, verified, f"{s}_{frame}", time, frame, phase, w)
            packet = []
            for k, (p, j) in enumerate(POWERS):
                d = p + 2 * j
                field = physical(full[..., k, :], j, bmag, jac)
                truth = ""
                dg = cell = None
                if k < len(NATIVE):
                    truth = NATIVE[k]
                    ref, _ = spatial(native, verified, f"{s}_{truth}_{frame}", time, frame, bounds)
                    dg, cell = compare(field, ref / (N0 * speed**d * 2**j))
                mean = field[..., 0] / np.sqrt(8)
                if observe is not None:
                    packet.append(mean)
                reduced = means[..., k, :].copy()
                vel = physical(reduced, j, bmag, jac)[..., 0] / np.sqrt(8)
                reduced[..., 1:] = 0
                flat = physical(reduced, j, bmag, jac)[..., 0] / np.sqrt(8)
                if not all(np.isfinite(a).all() for a in (field, vel, flat)):
                    raise ValueError("Nonfinite projection")
                rows.append(
                    {
                        "species": s,
                        "frame": frame,
                        "degree": d,
                        "p": p,
                        "j": j,
                        "native": truth,
                        "native_rel_dg": dg,
                        "native_rel_cell": cell,
                        "cell_rms": rms(mean),
                        "velocity_means_rel_cell": rms(vel - mean) / rms(mean),
                        "phase_means_rel_cell": rms(flat - mean) / rms(mean),
                    }
                )
            if observe is not None:
                observe(s, frame, np.stack(packet))
            del full, means
    guard(native, root / "inputs", REPORT)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("noise", type=Path, help="Local verified E0 noise directory")
    rows = measure(parser.parse_args().noise.absolute())
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "projection.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
