"""E10-SEP. Offline reductions of verified density/potential windows, no acquisition."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from forecast.exports import digest

from . import channels as prior
from . import replica_inputs as cached
from .replica import axisymmetric, save, windows
from .replica_report import ingest
from .surface import drift, geometry, translate
from .surface_check import SHELLS, K, project_fields
from .surface_panel import ROOT

WINDOWS = ("common", "early", "late", "spectral")
FIELDS = ("ni", "phi")
SHIFTS = {"deck": 1.5, "turn": 3.0, "reverse_deck": -1.5, "reverse_turn": -3.0, "zero": 0.0}
LINKS = (*SHIFTS, "lower_neighbor", "upper_neighbor")
LY = 0.18426927174562848
HERE = ROOT / "results/E10/sep"


def guard(panel, src, dest):
    cached.guard(panel, src)
    cached.guard(panel, dest)
    for folder in (
        HERE,
        HERE.parent,
        ROOT / "results",
        ROOT / ".cache/e10-surface",
        src.parent,
        dest.parent,
    ):
        if os.path.lexists(folder / "HOLD"):
            raise RuntimeError("Hold")


def miller(kappa, delta, x, z):
    """Length of a sector projected onto the surface perpendicular to the field, meters."""
    axis = 0.8727315068
    a = (axis - np.sqrt(axis * (axis - 0.4 * (1.0968432365089495 - axis)))) / 0.2
    r = (x + a - 0.04)[:, None]
    q = 1.2 + 1.4 * (r / a) ** 2

    def tangent(t):
        u = t + np.arcsin(delta) * np.sin(t)
        major = axis - 0.1 * r**2 / axis + r * np.cos(u)
        rt = -r * np.sin(u) * (1 + np.arcsin(delta) * np.cos(t))
        zt = kappa * r * np.cos(t)
        det = (np.cos(u) - 0.2 * r / axis) * zt - rt * kappa * np.sin(t)
        return major, np.hypot(rt, zt), det / major

    R, h, wind = tangent(z)
    integral = tangent(np.linspace(-np.pi, np.pi, 256, endpoint=False))[-1].mean(-1, keepdims=True)
    dphi = q * wind / integral
    return (2 * np.pi / 3) * R * h / np.hypot(h, R * dphi)


def projected_period(c, geo, g):
    # g^xx = |grad x|². The y,z surface element is J |grad x|; |e_z| = |b_z|.
    raw = geo["gij"][0, 1:-1]
    if np.any(raw <= 0) or not np.isfinite(raw).all():
        raise ValueError("Bad radial metric")
    ulps = np.max(np.ptp(raw, axis=1) / np.spacing(raw.max(axis=1)))
    if ulps > 2:
        raise ValueError("Nonaxisymmetric radial metric")
    length = LY * g["j"][..., 0] * np.sqrt(raw.mean(1, dtype=float)) / abs(g["bz"][..., 0])
    x, z = geo["x"], geo["z"]
    ref = miller(c.kappa, c.delta, (x[1:-2] + x[2:-1]) / 2, (z[1:] + z[:-1]) / 2)
    if not np.all((length > 0) & (abs(length / ref - 1) < 0.072)):
        raise ValueError("Check projected lengths against Miller map")
    return length, ref, float(ulps)


def corr(a, b, donor=None):
    """t,y inner product of fluctuations. Preserve original RMS even at Nyquist."""
    norm = np.sqrt((a**2).sum((0, -1)) * (b**2).sum((0, -1)))
    if np.any(norm <= 0):
        raise ValueError("Undefined connection")
    y = b if donor is None else translate(b, donor)
    result = (a * y).sum((0, -1)) / norm
    if not np.all(abs(result) <= 1 + 1e-12):
        raise ValueError("Bad correlation")
    return result


def connection(a, q):
    # Input t,x,z,y; translating upper data to the lower target.
    ends = a[:, :, [0, 1, -2, -1], :].astype(float)
    lo, near_lo, near_hi, hi = (ends - ends.mean(-1, keepdims=True)).transpose(2, 0, 1, 3)
    return np.stack(
        [
            *(corr(lo, hi, factor * q) for factor in SHIFTS.values()),
            corr(lo, near_lo),
            corr(near_hi, hi),
        ],
        axis=-1,
    )


def lag_weight(length):
    return np.cos(2 * np.pi * 0.020 * K / length[..., None])


def smooth(length, mm):
    return 2 * np.exp2(-((0.001 * mm * K / np.asarray(length)[..., None]) ** 2)) - 1


def interpolate(periods):
    """Independent real 24-point cardinal interpolant, evaluated at fractional shifts."""
    # W[...,i,j] multiplies input i for output j. Include the real Nyquist cosine once.
    j = np.arange(24)
    theta = 2 * np.pi * (periods[..., None, None] + (j - j[:, None]) / 24)
    return (1 + np.cos(12 * theta) + 2 * sum(np.cos(k * theta) for k in range(1, 12))) / 24


def real_check(n, v, measure, kernel, length, rates):
    dn, dv = (u - u.mean(-1, keepdims=True) for u in (n, v))
    shifted = np.moveaxis(dv, 0, -2) @ kernel
    lagged = (np.moveaxis(dn, 0, -2) * shifted).mean((-1, -2)) * measure
    direct = (dn * dv).mean((0, -1)) * measure
    err = max(
        abs(rates.sum(-1) - direct).max(), abs((rates * lag_weight(length)).sum(-1) - lagged).max()
    )
    if not np.isfinite(err) or err > 1e-8:
        raise ValueError("Real-space covariance check failed")
    return float(err)


def reduce_case(c, fields, geo):
    geo, _ = axisymmetric(geo)
    g = geometry(geo, SHELLS)
    length, center, ulps = projected_period(c, geo, g)
    w = interpolate(0.020 / length)
    kernel = (w + w.swapaxes(-1, -2)) / 2
    states = fields[:, :, 1:-1].swapaxes(-1, -2)
    if states.shape != (200, 2, 34, 16, 24):
        raise ValueError("Wrong support")
    links = np.stack([connection(states[:, i], g["q"]) for i in range(2)])
    regular, spectral, errors = [], [], []
    for sl in (slice(100), slice(100, 200)):
        parts = project_fields(c, fields[sl, 0], fields[sl, 1], geo)
        regular.append(parts["rate"].mean(0))
        spectral.append(parts["spectral"].mean(0))
        n, phi = states[sl].astype(float).transpose(1, 0, 2, 3, 4)
        errors.append(
            real_check(n / 1e20, drift(phi, g)[0], g["measure"], kernel, length, regular[-1])
        )
    modes = np.stack([np.mean(regular, axis=0), *regular, np.mean(spectral, axis=0)])
    if not np.isfinite(modes).all():
        raise ValueError("Nonfinite rate")
    return {
        "modes": modes,
        "length": length,
        "center": center,
        "links": links,
        "real_error": max(errors),
        "gxx_ulp": ulps,
    }


def reconcile(record, block, sid, sign):
    worst = 0.0
    for w, key in enumerate(WINDOWS):
        ref = block[key][sid]
        for band, subset in (("G", slice(None)), ("low", slice(2)), ("mid", slice(2, 5))):
            target = np.array([ref[x][band + "_" + sign] for x in SHELLS])
            observed = record["modes"][w, ..., subset].sum((-1, -2))
            np.testing.assert_allclose(observed, target, atol=1e-9, rtol=5.1e-9)
            worst = max(worst, float(abs(observed - target).max()))
    record["reference_error"] = worst


def main(panel, src, dest):
    os.umask(0o077)
    guard(panel, src, dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = json.loads((src / "complete.json").read_bytes())
    index, clocks, ends, spans, starts = cached.cohort(panel)
    if manifest["cases"] != 232 or set(manifest["receipts"]) != {c.sid for c in starts}:
        raise ValueError("Incomplete inputs")
    ref = ingest(HERE.parent / "replication")
    outputs = {}
    for i, (a, b) in enumerate(prior.pairs(), 1):
        lo, hi = windows(a, b, clocks, ends, spans)["common"][0]
        for sign, c in (("nt", a), ("pt", b)):
            guard(panel, src, dest)
            if digest(src / "receipts" / (c.sid + ".json")) != manifest["receipts"][c.sid]:
                raise ValueError("Cut receipt changed")
            start = starts[c]
            entry = index[c.sid]
            f, g = cached.restore(src, c, entry, cached.marker(index, c), start, len(clocks[c][0]))
            data = np.load(f, mmap_mode="r", allow_pickle=False)
            cached.verify_cut(c, prior.read_case(c, entry, clocks[c]), start, data)
            with np.load(g, allow_pickle=False) as rec:
                geo = {k: rec[k] for k in ("x", "y", "z", "jacobgeo", "bmag", "b_i", "gij")}
            output = reduce_case(c, data[lo - start : hi - start], geo)
            reconcile(output, ref, a.sid, sign)
            path = dest / (c.sid + ".npz")
            with path.open("xb") as stream:
                np.savez(stream, **output)
            outputs[c.sid] = digest(path)
        print(time.strftime("%F %T %Z"), f"{i}/116", a.sid, b.sid, "verified", flush=True)
    guard(panel, src, dest)
    save(dest / "complete.json", {"files": outputs, "source": digest(src / "complete.json")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "src", "dest"):
        cli.add_argument(name, type=Path)
    main(**vars(cli.parse_args()))
