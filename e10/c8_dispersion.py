"""E10-C8-T: no-fit density-gradient, polarization and warm-ion phase predictions."""

import argparse
from pathlib import Path

import numpy as np
from forecast import exports
from scipy.special import i0e, i1e

from e0.omega import POLARIZATION
from e0.physics import EV, MASS

from . import c8_drift as d
from . import c8_drift_fit as fit
from . import c8_heads as hd
from . import c8_phase as ph
from . import c8_scan_inputs as src
from . import c8_stencil as st
from . import probe
from .c8 import require

PINS = {
    "pilot": "fc9a6d71b5ae02203f026698b32930247e15a097ad53bec1febe9d093feae62c",
    "heads": "70d0adde68a47c3fc08f15b32d80281ae7adfc8af3033d832f4fcf7a8bc3a454",
    "fit": "aa33f5f4a3755d4f41f21f283b87bf74ce1838367bb29e29c6d2400686eab6c1",
}
LABELS = ("density", "pair", "potential")
FLUID = ("stationary", "E", "half", "full", "N", "H")
DISPERSIVE = ("HM", "fixed", "FLR", "FLR_Ti")
THEORY = (*FLUID, *DISPERSIVE)


def patch(a):
    """Last two axes are native x,z (not y)."""
    return d.coarse(d.coarse(a, -2), -1)


def fourier(a):
    # Fold the negative sign by conjugation, not combination. Cross-time products
    # must compare the same sign as well as the same mode number.
    f = np.fft.fft(a, axis=-2, norm="ortho").swapaxes(-2, -1)
    return np.stack((f[..., 1:6], f[..., -1:-6:-1].conj()), -2)


def cross(a, b):
    return fourier(b) * fourier(a).conj()


def mode_errors(c, displacement):
    """Shapes: t,field,x,z,sign,k and t,rule,x,z,k -> t,field,rule,x,z,k."""
    r = np.exp(1j * displacement * fit.WAVE)
    result = abs(c).sum(-2)[:, :, None] - (c.sum(-2)[:, :, None] * r[:, None]).real
    require(np.isfinite(result).all(), "Invalid mode error")
    return result


def warm(n, m, ratio, bi):
    """Helander, Proll & Plunk (9), ion temperature-gradient product without 1/n'."""
    g0, g1 = i0e(bi), i1e(bi)
    return (n * g0 - m * bi * (g0 - g1)) / (1 + (1 - g0) / ratio)


def terms(frame, grid, bmag, profile):
    """N and H on whole grid. Thermal dispersion approximations on closed sites only."""
    density = frame[:2].astype(float).mean(2)
    pressure = frame[6:8].astype(float).mean(2) * np.array(list(MASS.values()))[:, None, None] / 2
    require((density > 0).all(), "Nonpositive mean density")
    te, ti = pressure / density
    f = -grid.factor.mean(1) * probe.DT / (2 * grid.dy * EV)

    def dx(v):
        return np.gradient(v, grid.dx, axis=0)

    n = f * te * dx(density[0]) / density[0]
    h = f * (dx(pressure[0]) - te * dx(density[0])) / density[0]
    np.testing.assert_allclose(patch(n) + patch(h), profile[1], rtol=2e-12, atol=1e-12)
    require((te[:12] > 0).all() and (ti[:12] > 0).all(), "Invalid closed mean temperature")
    m = (f[:12] * te[:12] * dx(ti)[:12] / ti[:12])[None]
    ratio = ti[:12] / te[:12]
    wave = (fit.WAVE / (2 * grid.dy))[:, None, None]
    metric = grid.metric[2][:12]
    require((metric > 0).all() and (bmag > 0).all(), "Invalid metric")
    b = wave**2 * (metric / bmag[:12] ** 2).mean(1) * MASS["ion"] * te[:12] / EV**2
    fixed = wave**2 * metric.mean(1) * POLARIZATION * te[:12] / (density[0, :12] * EV**2)
    z = n[None, :12]
    bi = b * ratio
    corrections = np.stack(
        (z / (1 + b), z / (1 + fixed), warm(z, 0, ratio, bi), warm(z, m, ratio, bi))
    )
    return {
        "split": patch(np.stack((n, h))),
        "thermal": np.moveaxis(patch(corrections), 1, -1),
        "scale": np.moveaxis(patch(np.stack((b, fixed, bi))), 1, -1),
        "ratio": patch(ratio),
        "invalid": (pressure <= 0).sum(axis=(1, 2)),
        "ti_stencil": int(np.count_nonzero(ti[12] <= 0)),
    }


def observations(root, folder, group, check):
    """Use exactly the pinned D observations and recompute the native thermal terms."""
    for key in (group, "fit"):
        require(exports.digest(folder / key / "done.json") == PINS[key], "Changed D evidence")
    records = iter(fit.records(folder, group))
    _, scales, markers, files = hd.prepare(root, root / "inspect-c8/selected.pt", "cpu")
    items = (
        st.pilots(root, scales, check)
        if group == "pilot"
        else (x for x, _, _ in hd.histories(root, group, scales, markers, files, check))
    )
    for item in items:
        check()
        grid, _ = ph.geometry(root, item)
        with np.load(root / "h1/receipts" / item.case.prefix / "core/geometry.npz") as g:
            bmag = g["bmag"].astype(float)
        rows = []
        frames = item.fields[-200:]
        for p in ph.positions(group):
            c, t, r = next(records)
            require(item.case == c and p == t, "Wrong D history")
            origin = frames[p]
            v = d.profiles(origin, grid)[0]
            np.testing.assert_allclose(v, r["d"], atol=1e-12, rtol=1e-12)
            n0, n1 = (d.density24(d.native_density(frames[j])) for j in (p, p + 1))
            if group == "heads":
                np.testing.assert_array_equal(n0, r["n24"])
                np.testing.assert_array_equal(n1, r["density24_1"])
            cxy = np.stack([cross(n0, n1), *(cross(r["now"][i], r["label"][i]) for i in (0, 2))])
            rows.append(dict(cross=cxy, profiles=v, **terms(origin, grid, bmag, v)))
        yield item.case, {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    require(next(records, None) is None, "Unconsumed records")


def collect(root, folder, group):
    out = folder / group

    def check():
        src.guard(root, out, folder)

    check()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    files = {}
    for case, row in observations(root, folder.parent / "diamagnetic", group, check):
        check()
        name = f"{case.sid}.npz"
        files[name] = hd.persist(out, name, **row)
        print(case.sid, "collected", flush=True)
    hd.save(out, group, "cpu", files, source=PINS[group], labels=LABELS)


def records(folder, group):
    import json

    out = folder / group
    meta = json.loads((out / "done.json").read_bytes())
    cases = hd.cases(group)
    require(
        meta["source"] == PINS[group]
        and meta["group"] == group
        and tuple(meta["labels"]) == LABELS
        and set(meta["files"]) == {c.sid + ".npz" for c in cases},
        "Invalid T/I source",
    )
    for c in cases:
        p = out / (c.sid + ".npz")
        require(exports.digest(p) == meta["files"][p.name], "Source changed")
        with np.load(p, allow_pickle=False) as rec:
            yield c, dict(rec)


def displacements(row, area):
    e, s, _ = row["profiles"][:, :, area].transpose(1, 0, 2, 3)
    n, h = row["split"][:, :, area].transpose(1, 0, 2, 3)
    levels = np.stack((0 * e, e, e + s / 2, e + s, e + n, e + h), 1)
    rules = np.repeat(levels[..., None], 5, -1)
    if area == ph.REGIONS["closed"]:
        rules = np.concatenate((rules, e[:, None, ..., None] + row["thermal"]), axis=1)
    return rules


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--group", choices=("pilot", "heads"), required=True)
    collect(**vars(parser.parse_args()))
