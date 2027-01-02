"""Density power, not thermodynamic energy. Use the actual stage as the test function."""

import numpy as np

from gyrofluid import start
from gyrofluid.flux import origin, pair
from gyrofluid.flux.score import rms
from gyrofluid.mixing import reference
from gyrofluid.projected import budget, penalty, sign
from gyrofluid.projected.reference import BASIS
from gyrofluid.spatial.score import ratio, require

US = start.CS * 1e-6
GROUPS = {k: v for k, v in budget.GROUPS.items() if k != "penalty_x"} | {
    "first_jump": (13,),
    "second_jump": (21,),
}


def components(values):
    parts = dict(zip(reference.NAMES, values, strict=True))
    parts["product"] = parts["local"] - parts["uniform"] - parts["background"]
    parts["deleted"] = parts["local"] - parts["background"]
    return parts


def norm2(v):
    return np.vdot(v, v).real


def weights(geo, coeff):
    ab = pair.split(coeff[:2])
    return np.array(
        [
            (geo[:2, ..., 0] * abs(coeff[:2] @ BASIS) ** 2).sum(),
            norm2(ab[0, :, 1]),
            norm2(ab[1, :, 4]),
        ]
    )


def total(geo, state):
    return (geo[:2, :, None, :, 0] * state[0, :2, ..., 0] ** 2).sum() / 24


def report(tag, values, weight, all_power):
    for term, (k11, zonal, full, nonzero) in components(values).items():
        yield tag | {
            "term": term,
            "k11": k11 / weight,
            "zonal": zonal / all_power,
            "total": full / all_power,
            "nonzero": nonzero / all_power,
            "k11_all": k11 / all_power,
        }


def snapshot(tag, geo, state, phi, coeff, tables):
    arm = tag["scheme"]
    modes, act = reference.observe(arm, geo, state, phi)
    jpower = weights(geo, coeff)[0]
    full = total(geo, state)
    require(min(jpower, full) > 0, "undefined power")
    tables["instant"].extend(report(tag, act * US, jpower, full))
    jac = geo[:2, ..., 0]
    for i, name in enumerate(reference.NAMES):
        term = reference.lift(geo, modes[..., i]) * US
        power = sign.power(coeff[:2], coeff[:2], term, jac)
        np.testing.assert_allclose(
            power["weighted"], act[i, 0] * US / jpower, atol=1.0e-9, rtol=1.0e-9
        )
        tables["lifts"].append(tag | {"term": name} | power)
    speed = penalty.speeds(geo, state, phi)[0]
    radius = reference.radius(geo, state, phi).reshape(2, 16, 24, 4, 2).max((0, 4))
    require((radius <= speed + 1.0e-14).all(), "underestimated frozen speed")
    n = state[0, :2, ..., 0]
    jump = origin.trace(n[0], 0, 1) - origin.trace(n[1], 0, -1)
    derivative = reference.products(arm, speed, jump)[..., -1]
    scale = speed * jump**2
    # Do not divide by zero or mask a small jump. Compare products directly.
    tables["bounds"].append(
        tag
        | {
            "max_radius_over_local": np.max(
                np.divide(radius, speed, out=np.zeros_like(radius), where=speed > 0)
            ),
            "max_over_mean": ratio(rms(speed.max(1)), rms(speed.mean(1))),
            "weaker_than_local": int((derivative * jump < scale - 1.0e-14 * (1 + scale)).sum()),
            "below_radius": int(
                (derivative * jump < radius * jump**2 - 1.0e-14 * (1 + scale)).sum()
            ),
            "opposing": int((derivative * jump < 0).sum()),
            "sites": jump.size,
            "jump_ratio": ratio(rms(jump.mean(1)), rms(penalty.spectrum(jump)[:, 11])),
            "speed_fraction": ratio(rms(penalty.spectrum(speed)[:, 11]), rms(speed.mean(1))),
            "k11_share": jpower / full,
        }
    )


def intervals(tag, geo, seed, end, initial, poly, act, power, tables):
    seed_power = weights(geo, seed)
    joint = seed_power[1:].sum()
    full = total(geo, initial)
    path = np.concatenate((seed[None, :2], seed[None, :2] + np.cumsum(poly[1:, ..., 59], 0)))
    np.testing.assert_allclose(path[-1], end[:2], atol=1.0e-12, rtol=1.0e-9)
    path[-1] = end[:2]
    for tick in range(11):
        # Zero here is the complete interval, never the instantaneous raw bin.
        sl = slice(1, 11) if not tick else slice(tick, tick + 1)
        header = tag | {"tick": tick}
        signed = power[sl].sum(0)
        forces = signed[:180].reshape(3, 60)
        parts = act[sl].sum(0)
        tables["transfer"].extend(report(header, parts, seed_power[0], full))
        start_at = 0 if not tick else tick - 1
        end_at = tick or 10
        left = weights(geo, path[start_at])
        right = weights(geo, path[end_at])
        unit = np.array([seed_power[0], joint, joint])
        true = (right - left) / unit
        computed = forces[:, 59] / unit
        residual = true - computed
        np.testing.assert_allclose(
            forces[:, 59],
            sum(forces[:, indices].sum(1) for indices in GROUPS.values()),
            atol=1.0e-15,
            rtol=1.0e-9,
        )
        for name, indices in (GROUPS | {"total": (59,)}).items():
            v = forces[:, indices].sum(1) / unit
            tables["power"].append(
                header | {"group": name, "k11": v[0], "a": v[1], "b": v[2], "joint": v[1] + v[2]}
            )
        tables["changes"].append(
            header
            | {
                "observed_k11": true[0],
                "observed_a": true[1],
                "observed_b": true[2],
                "observed_joint": true[1:].sum(),
                "cross_to_b": signed[-1] / joint,
                "cross_to_b_local": signed[-1] / left[1:].sum(),
                "residual_k11": residual[0],
                "residual_a": residual[1],
                "residual_b": residual[2],
                "scaled_k11": abs(residual[0]) * unit[0] / max(left[0], right[0]),
                "scaled_joint": abs(residual[1:].sum())
                * joint
                / max(left[1:].sum(), right[1:].sum()),
            }
        )


def vectors(geo, v):
    q = pair.split(v)
    return {
        "joint": np.stack((q[0, :, 1], q[1, :, 4])),
        "pair": v[..., 0],
        "slope": v[..., [2, 4, 6, 7]],
        "weighted": (v @ BASIS) * np.sqrt(geo[:2, ..., 0]),
    }


def paths(tag, geo, baseline, end, base_book, book, truth, tables):
    """Two paths for the same endpoint displacement. Never add both direct terms."""

    def terms(data):
        poly, _, flux = data[:3]
        faces = components(np.moveaxis(flux[1:].sum(0), -1, 0))
        target = faces["deleted" if tag["scheme"] == "X" else "maximum"]
        direct = reference.lift(geo, target - faces["local"])
        own = poly[1:, ..., 13].sum(0)
        other = poly[1:, ..., 59].sum(0) - own
        return direct, own, other

    p, previous, rest = terms(base_book)
    r, current, other = terms(book)
    delta = (end - baseline)[:2]
    face = current - previous
    indirect = other - rest
    np.testing.assert_allclose(delta, face + indirect, atol=2.0e-12, rtol=1.0e-9)
    pieces = {
        "direct_at_P": p,
        "direct_at_arm": r,
        "face_response_from_P": face - p,
        "face_response_from_arm": face - r,
        "face_change": face,
        "other_change": indirect,
        "total": delta,
    }
    target = vectors(geo, truth[:2])
    movement = vectors(geo, delta)
    for term, h in pieces.items():
        for key, value in vectors(geo, h).items():
            d = movement[key]
            prod = np.vdot(d, value)
            tables["paths"].append(
                tag
                | {
                    "term": term,
                    "mode": key,
                    "size": ratio(rms(value), rms(target[key])),
                    "real": ratio(prod.real, norm2(d)),
                    "imag": ratio(prod.imag, norm2(d)),
                    "cos": ratio(prod.real, np.linalg.norm(d) * np.linalg.norm(value)),
                }
            )
