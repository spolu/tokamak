"""E10-SEP: Miller seam geometry and an independent DG face projection for pilot 00193."""

import argparse
import json
import os
from itertools import pairwise
from pathlib import Path

import numpy as np
from forecast import exports
from freerun.twins import decode
from numpy.polynomial.legendre import leggauss

from e0.physics import average
from e9.score import write

from . import channels as prior
from . import replica_inputs as cached
from .sep import LY, SHIFTS, guard

SID = "00193"
FRAMES = sorted([*range(0, 641, 5), 26, 126, 551])
REVISIONS = ("75c25360e3de", "6362e2a19fa5")
AXIS = 0.8727315068
A = (AXIS - np.sqrt(AXIS * (AXIS - 0.4 * (1.0968432365089495 - AXIS)))) / 0.2


def q(x):
    return 1.2 + 1.4 * ((A + x - 0.04) / A) ** 2


def deck_winding(kappa, delta, x, z):
    """Follow-up: evaluate the map using the deck's adaptive tanh-sinh stopping rule."""
    r = A + x[:, None, None] - 0.04
    half = np.r_[abs(z), 2 * np.pi] / 2
    eps = 1e-10
    width = np.where(half > 1e-12, np.minimum(half, 1), 1)
    extent = np.log(2 / np.pi * np.log(2 * width / eps))

    def density(t):
        u = t + np.arcsin(delta) * np.sin(t)
        rt = -r * np.sin(u) * (1 + np.arcsin(delta) * np.cos(t))
        det = kappa * (r * (np.cos(u) - 0.2 * r / AXIS) * np.cos(t) - rt * np.sin(t))
        return det / (AXIS - 0.1 * r**2 / AXIS + r * np.cos(u))

    # At each refinement evaluate the new odd nodes in parallel. Use the first
    # level passing the solver's relative test, not the most accurate estimate.
    total = density(half[:, None])[..., 0]
    result = np.zeros_like(total)
    pending = np.broadcast_to(half > 1e-12, total.shape).copy()
    for level in range(8):
        h = 2.0**-level
        u = np.arange(1, int(extent.max() / h) + 1, 2 if level else 1) * h
        v = (np.pi / 2) * np.sinh(u)
        a = half[:, None] * (1 + np.tanh(v))
        b = half[:, None] * (1 - np.tanh(v))
        terms = (density(a) + density(b)) * (np.cosh(u) / np.cosh(v) ** 2)
        stop = (abs(terms) <= eps * abs(terms.cumsum(-1))) | (u >= extent[:, None])
        keep = (stop.cumsum(-1) == stop) & (u <= extent[:, None])
        extra = (terms * keep).sum(-1)
        total += extra
        done = pending & (abs(2 * extra - total) < 10 * np.sqrt(eps) * total)
        result[done] = (total * (np.pi * h / 2) * half)[done]
        pending[done] = False
        if not pending.any():
            break
    if pending.any():
        raise ValueError("Unconverged deck winding")
    return (2 * np.pi * q(x)[:, None]) * np.sign(z) * result[:, :-1] / result[:, [-1]]


def cartesian(kappa, delta, x, y, z, *, deck=False):
    """Integrate the winding between successive corners, anchoring toroidal angle at z=0."""
    r = A + x[:, None, None] - 0.04
    nodes, weights = leggauss(16)
    t = (z[1:] + z[:-1])[:, None] / 2 + np.diff(z)[:, None] * nodes / 2
    u = t + np.arcsin(delta) * np.sin(t)
    R = AXIS - 0.1 * r**2 / AXIS + r * np.cos(u)
    det = (
        kappa
        * r
        * (
            (np.cos(u) - 0.2 * r / AXIS) * np.cos(t)
            + np.sin(u) * (1 + np.arcsin(delta) * np.cos(t)) * np.sin(t)
        )
    )
    arcs = (det / R @ weights) * np.diff(z) / 2
    wind = np.pad(arcs.cumsum(-1), ((0, 0), (1, 0)))
    turns = 2 * np.pi * q(x)
    wind = (wind - wind[:, [8]]) * turns[:, None] / wind[:, [-1]]
    # z stops 5e-11 rad short at each end. Normalizing over the sampled turn
    # instead of ±π changes the map far below the float32 export precision.
    R = AXIS - 0.1 * r**2 / AXIS + r * np.cos(z + np.arcsin(delta) * np.sin(z))
    if deck:
        wind = deck_winding(kappa, delta, x, z)
    phi = wind[:, None] - (2 * np.pi / 3) * y[:, None] / LY
    # The published C context initializer omits .Z_axis, so this member is zero.
    Z = np.broadcast_to(kappa * r * np.sin(z), phi.shape)
    corners = np.stack((R * np.cos(phi), R * np.sin(phi), Z))
    for ax in (1, 2, 3):
        corners = np.moveaxis(corners, ax, 0)
        corners = np.moveaxis((corners[:-1] + corners[1:]) / 2, 0, ax)
    return corners, (wind[:, -1] - wind[:, 0]) / (2 * np.pi / 3)


def face(coef, sign):
    """P1 trace, coefficients in an orthonormal basis for unit-square measure."""
    return (coef[..., [0, 1, 2, 4]] + sign * np.sqrt(3) * coef[..., [3, 5, 6, 7]]) / np.sqrt(8)


def basis(x, y):
    u, v = (np.sqrt(3) * (2 * a - 1) for a in (x, y))
    return np.stack((np.ones_like(v), np.broadcast_to(u, v.shape), v, u * v), axis=-1)


def projection(s0, s1, order=4):
    """L² projection of the donor evaluated at y + s(x), shifts in cells at the two x edges."""
    if order < 3:
        raise ValueError("Insufficient quadrature")
    nodes, weights = leggauss(order)
    sections = [0.0, 1.0]
    if s1 != s0:
        start, stop = sorted((s0, s1))
        for k in range(int(np.floor(start)) + 1, int(np.ceil(stop))):
            sections.append((k - s0) / (s1 - s0))
    sections.sort()
    matrices = {}
    for lo, hi in pairwise(sections):
        u = lo + (1 + nodes[:, None]) * (hi - lo) / 2
        s = s0 + u * (s1 - s0)
        d = int(np.floor(s.mean()))
        cut = 1 - (s - d)
        if np.any((cut < -1e-12) | (cut > 1 + 1e-12)):
            raise ValueError("Missing donor intersection")
        # For v below cut use donor cell j+d, above use j+d+1.
        for offset, base, span in ((d, 0, cut), (d + 1, cut, 1 - cut)):
            v = base + (1 + nodes) * span / 2
            w = (hi - lo) * span * weights[:, None] * weights / 4
            block = np.einsum("ijk,ijl,ij->kl", basis(u, v), basis(u, v + s - offset), w)
            matrices[offset] = matrices.get(offset, 0) + block
    return matrices


def project(trace, shifts, order=4):
    if trace.shape[1:] != (len(shifts) - 1, 24, 4):
        raise ValueError("Inconsistent face support")
    out = np.zeros_like(trace)
    for i, (s0, s1) in enumerate(pairwise(shifts)):
        for offset, matrix in projection(24 * s0, 24 * s1, order).items():
            out[:, i] += np.roll(trace[:, i], -offset, axis=1) @ matrix.T
    return out


def fluctuation(t):
    # Only the constant and x modes survive y integration. Keep within-cell y slopes.
    ans = t.copy()
    ans[..., :2] -= ans[..., :2].mean(axis=-2, keepdims=True)
    return ans


def comparisons(lo, hi, edges, frames, revisions, callback):
    regions = {
        "closed": slice(12),
        "open": slice(12, None),
        **{str(i): slice(i, i + 1) for i in range(36)},
    }
    sets = {"initial": frames == 0, **{rev: (revisions == rev) & (frames > 0) for rev in REVISIONS}}
    if not np.all(np.sum(list(sets.values()), axis=0) == 1) or not all(
        t.any() for t in sets.values()
    ):
        raise ValueError("Bad frame partition")
    shifts = {name: shift * q(edges) for name, shift in SHIFTS.items()}
    for name, shift in {**shifts, "callback": callback, "double_callback": 2 * callback}.items():
        pred = project(hi, shift)
        np.testing.assert_allclose(pred, project(hi, shift, 6), rtol=1e-12, atol=1e-10)
        for view, a, b in (("full", lo, pred), ("fluctuation", fluctuation(lo), fluctuation(pred))):
            sq = ((a - b) ** 2).sum((-1, -2))
            norm = (a**2).sum((-1, -2))
            for epoch, indices in sets.items():
                for region, sl in regions.items():
                    actual, residual = norm[indices, sl].sum(1), sq[indices, sl].sum(1)
                    valid = actual > 0
                    n = 24 * norm[indices, sl].size
                    yield {
                        "epoch": epoch,
                        "frames": len(actual),
                        "region": region,
                        "shift": name,
                        "view": view,
                        "rms_V": np.sqrt(actual.sum() / n),
                        "error_V": np.sqrt(residual.sum() / n),
                        "relative": np.sqrt(residual.sum() / actual.sum()) if actual.sum() else "",
                        "maximum_relative": np.sqrt((residual / actual).max())
                        if valid.all()
                        else "",
                        "passes": int((valid & (residual < 1e-12 * actual)).sum()),
                    }


def traces(stage, pin, c, entry, clock, geo, src, root, panel, dest):
    if any(os.path.lexists(p / "HOLD") for p in (stage, stage.parent, stage / "native")):
        raise RuntimeError("Hold")
    path = stage / "verified.json"
    if c.sid != SID or path.is_symlink() or exports.digest(path) != pin:
        raise ValueError("Unverified native potential manifest")
    manifest = json.loads(path.read_bytes())
    marker = cached.marker({c.sid: entry}, c)
    core = cached.local_file(root, c, cached.FIELDS)
    if core is None:
        raise FileNotFoundError("Require the verified pilot core locally")
    exports.verify_file(core, marker[cached.FIELDS])
    cut = np.load(core, mmap_mode="r", allow_pickle=False)
    previous = prior.read_case(c, entry, clock)["moment9"][:, 8]
    lower, upper = [], []
    for frame in FRAMES:
        guard(panel, src, dest)
        if any(os.path.lexists(p / "HOLD") for p in (stage, stage.parent, stage / "native")):
            raise RuntimeError("Hold")
        f = stage / "native" / f"gkeyll_tcv_miller_scan_{SID}-field_{frame}.gkyl"
        if f.is_symlink():
            raise ValueError("Linked potential")
        exports.verify_file(f, manifest[f.name])
        h, data = decode(f.read_bytes())
        if (
            h.cells != (36, 24, 16)
            or h.components != 8
            or h.meta
            != {
                "time": clock[1][frame],
                "frame": frame,
                "Git_commit_hash": clock[2][frame],
                "polyOrder": 1,
                "basisType": "serendipity",
            }
        ):
            raise ValueError("Native field identity")
        for k, bounds in enumerate("xyz"):
            np.testing.assert_allclose(
                [h.lower[k], h.upper[k]], geo[bounds][[0, -1]], atol=1e-12, rtol=0
            )
        phi = average(data)[0].astype("<f4")
        np.testing.assert_array_equal(phi[list(prior.SITES), :, 8], previous[frame])
        np.testing.assert_array_equal(phi, cut[frame, 8])
        lower.append(face(data[:, :, 0], -1))
        upper.append(face(data[:, :, -1], 1))
    callback = deck_winding(c.kappa, c.delta, geo["x"], geo["z"])[:, -1] / (2 * np.pi / 3)
    return list(
        comparisons(
            np.stack(lower), np.stack(upper), geo["x"], np.array(FRAMES), clock[2][FRAMES], callback
        )
    )


def main(panel, src, stage, pin, root, dest):
    os.umask(0o077)
    guard(panel, src, dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    index, clocks, _, _, starts = cached.cohort(panel)
    seen, audit = {}, []
    for c in starts:
        guard(panel, src, dest)
        objects = cached.marker(index, c)
        key = (c.kappa, c.delta)
        geometry = objects[cached.GEOMETRY]
        if key in seen and seen[key] != geometry["sha256"]:
            raise ValueError("Geometry changed with power")
        if key in seen and c.sid != SID:
            continue
        _, f, _ = cached.locations(src, c, objects)
        if f.is_symlink():
            raise ValueError("Linked geometry")
        exports.verify_file(f, geometry)
        with np.load(f, allow_pickle=False) as rec:
            geo = {k: rec[k] for k in ("x", "y", "z", "mapc2p")}
        if c.sid == SID:
            rows = traces(stage, pin, c, index[c.sid], clocks[c], geo, src, root, panel, dest)
            write(dest / "faces.csv", rows)
        if key not in seen:
            seen[key] = geometry["sha256"]
            ref, shift = cartesian(*key, geo["x"], geo["y"], geo["z"])
            err = abs(geo["mapc2p"] - ref)
            np.testing.assert_allclose(shift, 3 * q(geo["x"]), rtol=1e-12)
            alt, actual = cartesian(*key, geo["x"], geo["y"], geo["z"], deck=True)
            if abs(geo["mapc2p"] - alt).max() > 1e-7 or abs(shift - actual).max() > 5e-6:
                raise ValueError("Miller map inconsistent with verified geometry")
            audit.append(
                {
                    "kappa": c.kappa,
                    "delta": c.delta,
                    "max_m": err.max(),
                    "rms_m": np.sqrt((err**2).mean()),
                    "seam_max_m": err[..., [0, -1]].max(),
                    "interior_max_m": err[:, 1:-1].max(),
                    "deck_max_m": abs(geo["mapc2p"] - alt).max(),
                    "max_period_error": abs(shift - actual).max(),
                }
            )
    if len(seen) != 60 or not (dest / "faces.csv").is_file():
        raise ValueError("Incomplete geometry or face panel")
    write(dest / "geometry.csv", audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "src", "stage", "root", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--pin", required=True)
    main(**vars(cli.parse_args()))
