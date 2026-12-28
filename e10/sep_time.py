"""E10-SEP-T. Reconstruct the frozen 400 µs panel offline, retaining time privately."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from forecast.exports import digest

from . import channels as prior
from . import replica_inputs as cached
from . import sep_parity as parity
from .replica import axisymmetric, save, windows
from .sep import HERE, guard, lag_weight, projected_period, smooth
from .sep_report import expected
from .surface import drift, geometry
from .surface_check import SHELLS, K, load_csv, project_fields

METRICS = ("D", "lag", "smooth")
SUPPORT = ("shell", "interior")
STAT = ("phi", "ni")
SPANS = {"common": slice(None), "early": slice(100), "late": slice(100, 200)}
T = 200
TARGET = ("00225", "00253")
OUT = HERE / "time"


def check(panel, src, dest):
    guard(panel, src, dest)
    paths = (
        panel.parent,
        src,
        dest,
        dest.parent,
        HERE,
        OUT,
        HERE / "phase",
        src.parent,
        HERE.parents[2] / ".cache/e10-sep",
    )
    for p in paths:
        if p.is_symlink() or any(os.path.lexists(p / k) for k in ("HOLD", "STOP")):
            raise RuntimeError("Hold or symlink")


def running(arr, n):
    """All starts; axis 0 is time, no partial windows or wraparound."""
    if n < 1 or n > len(arr):
        raise ValueError("Missing window support")
    v = np.empty((len(arr) + 1, *arr.shape[1:]), dtype=np.float64)
    v[0] = 0
    np.cumsum(arr, axis=0, dtype=np.float64, out=v[1:])
    return (v[n:] - v[:-n]) / n


def coherence(u):
    """Odd-k preference of a power fraction, not a moving mean of fractions."""
    top = abs(u.sum(axis=-2)) ** 2
    base = u.shape[-2] * (abs(u) ** 2).sum(axis=-2)

    def scores(a, b):
        if np.any(b <= 0) or not np.isfinite(a).all() or np.any(a > b * (1 + 1e-10)):
            raise ValueError("Missing coherence support")
        return parity.diagnostic(a / b, parity.SECTIONS["closed"])[..., :3]

    all_modes = scores(running(top, 8), running(base, 8))
    reference = np.stack([scores(top[sl].sum(0), base[sl].sum(0)) for sl in SPANS.values()])
    return (all_modes[:, 0] + all_modes[:, 2]) / 2, reference


def measure(case, fields, raw):
    if fields.shape != (T, 2, 36, 24, 16):
        raise ValueError("Wrong support")
    geo, _ = axisymmetric(raw)
    g = geometry(geo, SHELLS)
    length = projected_period(case, geo, g)[0]
    # Independent route 1: transform n and phi first, differentiate complex
    # coefficients and cancel J. Route 2: differentiate cell means, rFFT n and v.
    rate = project_fields(case, fields[:, 0], fields[:, 1], geo)["rate"]
    n, phi = fields[:, :, 1:-1].astype(float).transpose(1, 0, 2, 4, 3)
    n /= 1e20
    velocity = drift(phi, g)[0]

    def fft(a):
        return np.fft.rfft(a, norm="forward")[..., 1:]

    den, vel = fft(n), fft(velocity)
    alt = (den.conj() * vel).real * g["measure"][..., None]
    alt[..., :-1] *= 2
    exact = ((n - n.mean(-1, keepdims=True)) * velocity).mean(-1) * g["measure"]
    errors = [float(abs(alt - rate).max()), float(abs(rate.sum(-1) - exact).max())]
    weights = [np.where(K <= 2, 1, np.where(K <= 5, -1, 0)), lag_weight(length), smooth(length, 80)]

    def profiles(terms):
        y = np.stack([(terms * w).sum(-1) for w in weights], axis=1)
        return np.stack((y.sum(-1), y[..., 2:14].sum(-1)), axis=1)

    data = profiles(rate)
    errors.append(float(abs(profiles(alt) - data).max()))
    if not np.isfinite(errors).all() or max(errors) > 1e-8:
        raise ValueError("Direct DFT / real drift mismatch")
    odd, ref = zip(*(coherence(u[:, :, 2:14, 2:5]) for u in (fft(phi), den)), strict=True)
    return data, np.stack(odd, axis=-1), np.stack(ref, axis=1), errors


def references():
    rows = load_csv(HERE / "series.csv")
    part = load_csv(HERE / "parity-pairs.csv")
    known = expected()
    if any(known[r["nt"]][0] != r["pt"] for r in rows + part):
        raise ValueError("Reference identities")
    radial = {(r["nt"], r["window"], int(r["x"])): r for r in rows}
    pref = {(r["nt"], r["window"], r["field"]): r for r in part}
    if len(radial) != len(rows) or len(pref) != len(part):
        raise ValueError("Duplicate reference")
    return radial, pref


def reconcile(nt, profiles, ref, references):
    radial, pref = references
    worst, coh = 0.0, 0.0
    for i, (name, sl) in enumerate(SPANS.items()):
        known = np.empty((2, 3, 34))
        for x in SHELLS:
            r = radial[nt, name, x]
            d = sum(float(r["k" + str(k)]) * (1 if k <= 2 else -1) for k in range(1, 6))
            known[:, :, x - 1] = [
                [d, float(r["lag"]), float(r["smooth"])],
                [float(r[k]) for k in ("interior", "lag_interior", "smooth_interior")],
            ]
        worst = max(worst, float(abs(known - profiles[sl].mean(axis=0)).max()))
        for j, field in enumerate(STAT):
            row = pref[nt, name, field]
            a = np.array(
                [[float(row[f"closed_{side}_{k}"]) for k in (3, 4, 5)] for side in ("nt", "pt")]
            )
            coh = max(coh, float(abs(a - ref[:, i, j]).max()))
    if worst > 2e-6 or coh > 1e-8:
        raise ValueError(f"Prior discrepancy: {worst}, {coh}")
    return worst, coh


def reduce(panel, src, dest):
    os.umask(0o077)
    check(panel, src, dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = src / "complete.json"
    pin = digest(manifest)
    proof = json.loads(manifest.read_bytes())
    index, clocks, ends, spans, starts = cached.cohort(panel)
    if proof["cases"] != 232 or set(proof["receipts"]) != {c.sid for c in starts}:
        raise ValueError("Changed panel")
    lookup = references()
    outputs = {}
    for i, (a, b) in enumerate(sorted(prior.pairs(), key=lambda cases: cases[0].sid), 1):
        lo, hi = windows(a, b, clocks, ends, spans)["common"][0]
        if hi - lo != T or (
            a.sid == TARGET[0] and not (b.sid == TARGET[1] and lo <= 506 and hi > 521)
        ):
            raise ValueError("Unexpected slots")
        records = []
        for c in (a, b):
            check(panel, src, dest)
            if digest(src / "receipts" / (c.sid + ".json")) != proof["receipts"][c.sid]:
                raise ValueError("Changed receipt")
            start = starts[c]
            entry = index[c.sid]
            f, g = cached.restore(src, c, entry, cached.marker(index, c), start, len(clocks[c][0]))
            data = np.load(f, mmap_mode="r", allow_pickle=False)
            cached.verify_cut(c, prior.read_case(c, entry, clocks[c]), start, data)
            with np.load(g, allow_pickle=False) as rec:
                geo = {k: rec[k] for k in ("x", "y", "z", "jacobgeo", "bmag", "b_i", "gij")}
            records.append(measure(c, data[lo - start : hi - start], geo))
        profiles, odd, ref, errors = map(np.stack, zip(*records, strict=True))
        delta = profiles[0] - profiles[1]
        ref_err = reconcile(a.sid, delta, ref, lookup)
        skew = float(abs(clocks[a][1][lo:hi] - clocks[b][1][lo:hi]).max() * 1e6)
        if skew >= 0.05 or not np.isfinite(delta).all() or not np.isfinite(odd).all():
            raise ValueError("Clock or nonfinite data")
        path = dest / (a.sid + ".npz")
        with path.open("xb") as f:
            np.savez(
                f,
                nt=a.sid,
                pt=b.sid,
                first=lo,
                profiles=delta,
                odd=odd,
                skew=skew,
                errors=errors.max(0),
                reference=ref_err,
            )
        outputs[a.sid] = digest(path)
        if i % 5 == 0 or i in (1, 116):
            print(time.strftime("%F %T %Z"), f"{i}/116 paired reductions verified", flush=True)
    check(panel, src, dest)
    if pin != digest(manifest) or set(outputs) != set(expected()):
        raise ValueError("Changed inputs")
    save(dest / "complete.json", {"source": pin, "files": outputs})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "src", "dest"):
        cli.add_argument(name, type=Path)
    reduce(**vars(cli.parse_args()))
