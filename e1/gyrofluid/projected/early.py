"""Post hoc: separate the early power change and the initial electric drive."""

import csv
import hashlib
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response, start
from gyrofluid.flux import origin, pair
from gyrofluid.flux.score import rms
from gyrofluid.geometric import chart
from gyrofluid.limiter.panel import initial
from gyrofluid.projected import budget, exchange, penalty, reduce, reference, run, score, sign
from gyrofluid.slope import ledger
from gyrofluid.slope.effects import projection
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import ratio, require

R = np.sqrt(3)
DRIVE = {"volume": 0, "face01": 8, "face12": 16, "binormal": 24}
INDICES = [0, 8, 16, 24, 48]
US = start.CS * 1.0e-6


def actions(geo, n, phi):
    """K11 central terms of fluctuating perpendicular drift times mean density.

    Use only the three contributing rings. No velocities or sound speeds from
    a kinetic plasma restart. This is a linear action on the y-mean density.
    """
    q = np.cross(geo[:3, :, None, :, 3:6], origin.gradient(phi[:3]))
    flux = (q - q.mean(2, keepdims=True)) * n[:3].mean(2, keepdims=True)[..., None]
    dx, dy, _ = start.STEP
    x, y = flux[..., 0], flux[:2, ..., 1]
    terms = np.zeros((2, 16, 24, 8, 4))
    for k, (h, f) in enumerate(((dx, x[:2]), (dy, y))):
        sign = reference.BASIS[1 + k]
        flip = np.arange(8) ^ (1 << k)
        terms[..., 3 * k] = R / h * sign * (f + f[..., flip])
    # One central numerical flux per radial interface with opposite lifts.
    fx = (origin.trace(x[:-1], 0, 1) + origin.trace(x[1:], 0, -1)) / dx
    fy = (origin.trace(y, 1, 1) + np.roll(origin.trace(y, 1, -1), -1, axis=2)) / dy
    for bit, sg in enumerate((-1, 1)):
        left = -(1 + sg * R) / 2
        right = (1 - sg * R) / 2
        for i in range(2):
            terms[i, :, :, bit::2, 1 + i] += fx[i] * left
        terms[1, :, :, bit::2, 1] += fx[0] * right
        terms[..., 3][..., ledger.LOW + 2 * bit] += left * fy + right * np.roll(fy, 1, axis=2)
    terms /= geo[:2, :, None, :, 0, None]
    return pair.split(ledger.harmonic(reference.project(terms)))


def rates(seed, term):
    p = projection(seed, term)
    if p is None:
        return {"real": None, "imag": None, "size": None, "perp": None}
    return {
        "real": p.real,
        "imag": p.imag,
        "size": rms(term) / rms(seed),
        "perp": rms(term - p * seed) / rms(seed),
    }


def combined(v):
    s = v.sum(-1)
    den = sum(rms(v[..., i]) for i in range(v.shape[-1]))
    return s, ratio(rms(s), den)


def history(tag, start_coeff, bins, tables):
    seed = pair.split(start_coeff[:2])
    groups = budget.GROUPS | {"drive_xy": INDICES, "total": (59,)}
    now = seed.copy()
    for tick, b in enumerate(bins):
        step = pair.split(b)
        end = now + step[..., 59]
        for key, (a, m) in budget.TARGETS.items():
            v = step[a, :, m]
            base = now[a, :, m]
            after = end[a, :, m]
            head = tag | {"tick": tick, "mode": key}
            power = 0.0
            for k, indices in groups.items():
                change = v[:, indices].sum(-1)
                increment = (
                    np.vdot(base + after, change).real / np.vdot(base, base).real if tick else None
                )
                stats = rates(base, change if tick else change * US)
                tables["early"].append(head | {"group": k, "power": increment} | stats)
                if tick and k in budget.GROUPS:
                    power += increment
            if tick:
                np.testing.assert_allclose(
                    power, (rms(after) / rms(base)) ** 2 - 1, atol=2.0e-8, rtol=0.0
                )
            terms = np.stack([v[:, 0], v[:, 8], v[:, 16], v[:, 24] + v[:, 48]], axis=-1)
            net, cancel = combined(terms)
            tables["progress"].append(
                head
                | {
                    "amplitude_ratio": rms(after) / rms(base) if tick else None,
                    "power": power if tick else None,
                    "net_over_gross": cancel,
                    "net": rms(net) * (1 if tick else US) / rms(base),
                    "parallel": rates(base, v[:, 35] + v[:, 43])["real"] * (1 if tick else US),
                }
            )
        if tick:
            now = end
    return now


def instant(tag, geo, seed, n, phi, observed, potential, bin0, tables):
    for field, u in [("model", phi), ("native", potential)]:
        original = actions(geo, n, u)
        if field == "model":
            expected = pair.split(bin0[..., list(DRIVE.values())].copy())
            expected[..., 3] += pair.split(bin0[..., 48])
            np.testing.assert_allclose(original, expected, rtol=1.0e-10, atol=1.0e-10)
        total = actions(geo, observed, u)
        variants = {"model": original, "native": total}
        add = original.copy()
        for x in range(3):
            z = n.copy()
            z[x] = observed[x]
            action = actions(geo, z, u)
            add += action - original
            variants[f"x{x}"] = action
        np.testing.assert_allclose(add, total, rtol=1.0e-11, atol=2.0e-12)
        for density, item in variants.items():
            for key, (a, m) in budget.TARGETS.items():
                v = pair.split(seed[:2])[a, :, m]
                terms = item[a, :, m] * US
                net, cancel = combined(terms)
                for i, k in enumerate((*DRIVE, "net")):
                    term = terms[:, i] if k != "net" else net
                    tables["instant"].append(
                        tag
                        | {
                            "field": field,
                            "density": density,
                            "mode": key,
                            "term": k,
                            "net_over_gross": cancel if k == "net" else None,
                        }
                        | rates(v, term)
                    )


def measure(root, job, source, dest):
    inputs.guard(root, job, source, dest, Path(__file__).parent)
    plan, _, out = response.checked(job, {reduce.REV})
    files = plan["files"]
    program = "".join(
        v for k, v in sorted(files.items()) if not k.startswith(("input/", "geometry/"))
    )
    require(hashlib.sha256(program.encode()).hexdigest() == reduce.PIN, "wrong program")
    with (source / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {r for r in run.PANEL if r[:3] == run.RADIAL}
    require(
        len(rows) == 4
        and {(*run.RADIAL, r["scheme"], int(r["sub"])) for r in rows if r["eligible"] == "1"}
        == expected,
        "need full trajectories",
    )
    g, snaps = cases.load(root, run.RADIAL[0], 24)
    geo = chart.nodal(g)
    native = snaps[4][1]
    observed, potential = native[[0, 8]].swapaxes(2, 3) @ reference.BASIS
    seed = score.native(native)
    packet = cases.packet(g, initial(native, "radial"))
    require(
        hashlib.sha256(packet).hexdigest() == files[str(run.paths(run.RADIAL)[0])],
        "original packet",
    )
    initial_state = np.frombuffer(packet, "<f8", offset=36 * 16 * 20 * 8).reshape(
        2, 36, 16, 24, 8, 6
    )
    n = initial_state[0, ..., 0]
    tables = {
        key: []
        for key in (
            "early",
            "instant",
            "progress",
            "exchange",
            "joint",
            "crosses",
            "lift",
            "penalty",
            "speed",
            "dissipation",
        )
    }
    native_states = {}
    for f in (4, 5):
        plasma = snaps[f][1]
        density, field = plasma[[0, 8]].swapaxes(2, 3) @ reference.BASIS
        native_states[f] = (score.native(plasma), field)
        exchange.instantaneous(
            {"scheme": "kinetic", "sub": 0, "frame": f},
            geo,
            density,
            field,
            score.native(plasma),
            tables,
        )
    for req in run.PANEL:
        if req not in expected:
            continue
        arm, sub = req[3:]
        tag = {"scheme": arm, "sub": sub}
        d = out / run.name(req)
        inputs.guard(d)
        bins = np.fromfile(d / "polynomial.f64", "<c16").reshape(reference.POLYNOMIAL)
        end = history(tag, seed, bins, tables)
        final = np.fromfile(d / "final.f64", "<f8").reshape(2, 36, 16, 24, 8, 4)
        np.testing.assert_allclose(
            end, pair.split(score.polynomial(final[0, ..., 0])[:2]), atol=1.0e-12, rtol=1.0e-10
        )
        phi = np.fromfile(d / "origin.f64", "<f8").reshape(n.shape)
        instant(tag, geo, seed, n, phi, observed, potential, bins[0], tables)
        matrix = np.fromfile(d / "coupling.f64", "<c16").reshape(reference.COUPLING)
        exchange.allocate(tag, seed, bins, matrix, tables)
        exchange.instantaneous(tag | {"frame": 4}, geo, n, phi, seed, tables)
        last_phi = np.fromfile(d / "potential.f64", "<f8").reshape(n.shape)
        final_n = final[0, ..., 0]
        final_modes = score.polynomial(final_n)
        exchange.instantaneous(tag | {"frame": 5}, geo, final_n, last_phi, final_modes, tables)
        sign.integrated(tag, seed, geo, bins, tables)
        for f, coeff, plasma, pot, raw in (
            (4, seed, initial_state, phi, bins[0]),
            (5, final_modes, final, last_phi, None),
        ):
            sign.cross(tag | {"frame": f}, geo, (coeff, pot), native_states[f], tables)
            sign.snapshot(tag | {"frame": f}, coeff, geo, plasma, pot, raw, tables)
            penalty.measure(tag | {"frame": f}, geo, plasma, pot, coeff, tables)
    response.output(dest, tables)


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
