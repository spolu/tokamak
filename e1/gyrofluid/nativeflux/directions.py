"""Signed directional actions and endpoint patterns on separate, unaligned paths."""

import json
from pathlib import Path

import numpy as np

from forecast.exports import digest
from gyrofluid import inputs, start
from gyrofluid.flux.score import rms
from gyrofluid.inner.audit import SHAPE
from gyrofluid.kinetic.readout import read_checked
from gyrofluid.mixing import reference, run
from gyrofluid.nativeflux import account, stages
from gyrofluid.node import waves
from gyrofluid.projected import score
from gyrofluid.projected.reference import POLYNOMIAL
from gyrofluid.slope import resolve
from gyrofluid.spatial.score import ratio, require

# P only, both timesteps. No integration or other comparison arms.
RECEIPTS = {
    1000: "756991bbec8944b9e53dc3eb20de89669fdfaaa70594b05ee1cae17ead44ca5a",
    2000: "2eb60867246697aef98ce44824155df87c4cbf2f573583c519bbf8f8a4e889cd",
}
GROUPS = {
    "wall": (56,),
    "first": tuple(range(8, 16)),
    "second": tuple(range(16, 24)),
    "y_face": tuple(range(24, 32)),
    "z_face": tuple(range(40, 48)),
    "x_volume": tuple(range(8)),
    "y_volume": tuple(range(48, 56)),
    "z_volume": tuple(range(32, 40)),
    "other": (57, 58),
}
AXIS = {
    "x": ("wall", "first", "second", "x_volume"),
    "y": ("y_face", "y_volume"),
    "z": ("z_face", "z_volume"),
}


def route(values, fluid):
    """Sum disjoint components before forming any norm. First index enumerates terms."""
    if fluid:
        require(
            len(values) == 60 and sorted(sum(GROUPS.values(), ())) == list(range(59)),
            "fluid ledger",
        )
        data = {name: values[list(cols)].sum(0) for name, cols in GROUPS.items()}
        data["rhs"] = values[59]
        data["jump"] = values[13]
        data["central"] = data["first"] - data["jump"]
    else:
        data = dict(zip(account.NAMES, values, strict=True))
        data["other"] = data["other"] + data["collisionless_remainder"]
    for key, terms in AXIS.items():
        data[key] = sum(data[q] for q in terms)
    data["residual"] = data["rhs"] - data["x"] - data["y"] - data["z"] - data["other"]
    return data


def products(n, j, rates):
    a = account.joint(n)
    weighted = (
        2 * np.einsum("xzl,txzl->t", (j * (n @ stages.BASIS)).conj(), rates @ stages.BASIS).real
    )
    coupled = 2 * np.einsum("az,taz->t", a.conj(), account.joint(rates)).real
    return np.stack((weighted, coupled), axis=1)


def store(tag, j, before, after, rate, increment, powers, tables):
    """Report state power, joint power and endpoint projections; no coupling of paths."""
    fluid = tag["model"] == "P"

    def channels(wave):
        return np.array([account.vpower(wave, j), np.sum(abs(account.joint(wave)) ** 2)])

    unit = channels(before)
    change = channels(after) - unit
    actions = route(powers, fluid)
    instant = route(products(before, j, rate), fluid)
    vectors = route(increment, fluid)
    delta = after - before
    target = account.joint(delta)
    require(min(unit) > 0 and np.all(change != 0), "undefined action")
    for name in (*GROUPS, *AXIS, "central", "jump", "rhs", "residual"):
        v = vectors[name]
        pair = account.joint(v)
        a, b = actions[name] / change
        u, w = actions[name] / unit
        h, g = instant[name] * 1.0e-6 / unit
        tables["directions"].append(
            tag
            | {
                "term": name,
                "k11": a,
                "joint": b,
                "k11_units": u,
                "joint_units": w,
                "k11_start_us": h,
                "joint_start_us": g,
                "vector": np.vdot(delta, v).real / np.vdot(delta, delta).real,
                "joint_vector": np.vdot(target, pair).real / np.vdot(target, target).real,
                "size": np.linalg.norm(v) / np.linalg.norm(delta),
            }
        )
    return vectors


def track(tag, clock, states, tables):
    """Use actual native boundary states or the archived P integrated trajectory."""
    seed = states[0]
    for k, (time, u) in enumerate(zip(clock, states, strict=True)):
        power = abs(u[..., 0]) ** 2
        a, b = account.joint(u)
        cos, _, angle = waves.alignment(a, b)
        row = tag | {
            "tick": k,
            "time_us": time * 1.0e6,
            "x0_pair": ratio(power[0].sum(), power.sum()),
            "pair_gain": waves.gain(rms(u[..., 0]), rms(seed[..., 0])),
            "a_gain": waves.gain(rms(a), rms(account.joint(seed)[0])),
            "b_gain": waves.gain(rms(b), rms(account.joint(seed)[1])),
            "joint_gain": waves.gain(rms(account.joint(u)), rms(account.joint(seed))),
            "a_b_cos": cos,
            "a_b_deg": angle,
        }
        for key, v in resolve.radial({}, u, u):
            if key == "radial":
                row[v["parity"] + "_facing"] = v["facing_fraction"]
        tables["history"].append(row)


def kinetic(j, states, origin, scalar, coupled, linear, tables, clock, path):
    before, after = states
    rates = np.moveaxis(account.derivatives(account.multi(origin)), -2, 1)
    for i, name in enumerate(stages.SPECIES):
        tag = {"model": "observed", "sub": 0, "species": name}
        track(tag, clock, path[:, i], tables)
        power = np.stack((scalar[:, i].sum(0), coupled[:, i].sum((0, 2))), axis=1)
        store(tag, j, before[i], after[i], rates[i], linear[:, i].sum(0), power, tables)
        visible = route(products(before[i], j, rates[i]), False)
        for term in ("first", "central", "jump", "mean_speed", "background", "product"):
            tables["onset"].append(
                tag
                | {
                    "term": term,
                    "k11_start_us": visible[term][0] * 1.0e-6 / account.vpower(before[i], j),
                    "joint_start_us": visible[term][1]
                    * 1.0e-6
                    / np.sum(abs(account.joint(before[i])) ** 2),
                }
            )


def read_fluid(root, sub):
    """Read only the archived input and projected fluid outputs bound to the P receipt."""
    request = (*run.RADIAL, "P", sub)
    source = root / "check/inputs"
    folder = root / "queue/penalty01/fetched/out" / run.name(request)
    inputs.guard(folder, source, Path(__file__).parent)
    r = json.loads(read_checked(folder / "receipt.json", RECEIPTS[sub], 2**20))
    require(r["request"] == list(request) and not r["exit"], "wrong fluid archive")
    packet, geo, clock = [
        read_checked(source / f, h, 16 * 2**20)
        for f, h in zip(run.paths(run.RADIAL), r["inputs"], strict=True)
    ]
    charts = 36 * 16 * 20 * 8
    require(packet[:charts] == geo[:charts], "different fluid geometry")
    j = np.frombuffer(geo, "<f8", count=36 * 16 * 8 * 20, offset=charts).reshape(36, 16, 8, 20)[
        :2, ..., 0
    ]
    before = np.frombuffer(packet, "<f8", offset=charts).reshape(2, 36, 16, 24, 8, 6)

    def read(name, dtype, shape):
        raw = read_checked(folder / name, r["outputs"][name], 10 * 2**20)
        a = np.frombuffer(raw, dtype).reshape(shape)
        require(np.isfinite(a).all(), "nonfinite fluid input")
        return a

    after = read("final.f64", "<f8", SHAPE)
    require(digest(folder / "handoff.f64") == r["outputs"]["final.f64"], "handoff mismatch")
    poly = read("polynomial.f64", "<c16", POLYNOMIAL)
    book = read("powers.f64", "<f8", reference.POWERS)[:, :180].reshape(11, 3, 60)
    states = [
        account.multi(np.stack([score.polynomial(v[..., 0]) for v in state]))
        for state in (before, after)
    ]
    np.testing.assert_allclose(
        poly[1:, ..., 59].sum(0), (states[1] - states[0])[0, :2], atol=2.0e-12, rtol=1.0e-9
    )
    return run.clocks(run.RADIAL, clock), states, j, np.moveaxis(poly, -1, 1), book


def projected(root, snaps, location, tables):
    references = {
        model: [account.multi(stages.harmonic(frame[k][1][:2], 2)) for k in (4, 5)]
        for model, frame in snaps.items()
    }
    for sub in RECEIPTS:
        times, states, j, poly, book = read_fluid(root, sub)
        require(times == [snaps["archive"][k][0] for k in (4, 5)], "wrong fluid endpoint times")
        np.testing.assert_allclose(states[0], references["archive"][0], atol=1.0e-14, rtol=0.0)
        start_e, end_e = [v[0, :2] for v in states]
        tag = {"model": "P", "sub": sub, "species": "electron"}
        series = np.concatenate([start_e[None], start_e + poly[1:, 59].cumsum(0)])
        series[-1] = end_e
        track(tag, np.linspace(*times, 11), series, tables)
        powers = np.stack((book[:, 0], book[:, 1:].sum(1)), axis=2)
        np.testing.assert_allclose(
            products(start_e, j, poly[0]), powers[0], rtol=1.0e-9, atol=1.0e-16
        )
        store(
            tag, j, start_e, end_e, poly[0] * start.CS, poly[1:].sum(0), powers[1:].sum(0), tables
        )
        # Cross-check against the two published, separately normalized power sums.
        (jump,) = [r for r in tables["directions"] if r["sub"] == sub and r["term"] == "jump"]
        (expected,) = [r for r in tables["projection"] if r["sub"] == sub and not r["tick"]]
        np.testing.assert_allclose(jump["k11"], expected["jump"], atol=1.0e-10, rtol=1.0e-9)
        for i, species in enumerate(stages.SPECIES):
            info = {"sub": sub, "species": species}
            seed = score.vectors(states[0][i])
            for k, raw in enumerate(states):
                tag = info | {"frame": k + 4, "time_us": times[k] * 1.0e6}
                tables["fluid_location"].append(tag | location(raw[i]))
                modes = score.vectors(raw[i])
                for name, reference_modes in references.items():
                    truth = score.vectors(reference_modes[k][i])
                    for key in score.SELECT:
                        u, v = modes[key], truth[key]
                        c, h, d = waves.alignment(u, v)
                        tables["fluid_wave"].append(
                            tag
                            | {
                                "versus": name,
                                "mode": key,
                                "gain": waves.gain(rms(u), rms(seed[key])),
                                "rms": rms(u),
                                "relative": ratio(rms(u - v), rms(v)),
                                "cosine": c,
                                "coherence": h,
                                "phase_deg": d,
                            }
                        )
