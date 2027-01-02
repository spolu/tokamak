"""How a nonnegative local penalty redistributes squared density across harmonics."""

import numpy as np

from gyrofluid import start
from gyrofluid.flux import origin
from gyrofluid.flux.score import rms
from gyrofluid.projected import reference, sign
from gyrofluid.spatial.score import ratio, require

US = 1.0e-6 * start.CS


def speeds(geo, state, phi):
    n, m, e, p = np.moveaxis(state[0, :2, ..., :4], -1, 0)
    u = m / n
    t = 2 * (e - p) / n - u**2
    require(t.min() > 0 and n.min() > 0, "bad electron states")
    g = geo[:2, :, None]
    ex = np.cross(g[..., 3:6], origin.gradient(phi[:2]))[..., 0]
    curve = abs(g[..., 6]) * (u**2 + 6 * t + 4 * abs(u) * np.sqrt(t))
    grad = 3.5 * abs(g[..., 9]) * p / n

    def candidates(v):
        return np.stack([v[x, ..., bit::2] for x in range(2) for bit in (0, 1)])

    magnetic = candidates(curve + grad)
    electric = abs(candidates(ex))
    total = magnetic + electric
    idx = total.argmax(0)[None]
    active = np.take_along_axis(electric, idx, axis=0)[0]
    thermal = np.take_along_axis(magnetic, idx, axis=0)[0]
    speed = total.max(0)
    np.testing.assert_allclose(active + thermal, speed, rtol=1.0e-14)
    uniform = abs(candidates(ex).mean(axis=2, keepdims=True)) + magnetic
    return speed, active, thermal, uniform.max(0), (idx != uniform.argmax(0)).mean()


def spectrum(v):
    a = np.fft.rfft(v, axis=1, norm="forward")
    a[:, 1:-1] *= np.sqrt(2)
    return a


def measure(tag, geo, state, phi, coeff, tables):
    n = state[0, :2, ..., 0]
    jac = geo[:2, ..., 0]
    speed, selected, other, fixed, switch = speeds(geo, state, phi)
    jump = origin.trace(n[0], 0, 1) - origin.trace(n[1], 0, -1)

    def zone(v):
        return v.mean(1, keepdims=True)

    d = jump - zone(jump)
    q = speed - zone(speed)
    # The constant times constant part contributes only to k=0.
    products = {
        "actual": speed * jump,
        "mean_speed": zone(speed) * d,
        "mean_jump": q * zone(jump),
        "product": q * d,
        "picked_electric": (selected - zone(selected)) * zone(jump),
        "picked_thermal": (other - zone(other)) * zone(jump),
        "uniform_electric": (fixed - zone(fixed)) * zone(jump),
    }
    norm = (jac[:, :, None, :] * n**2).sum() / 24
    change = -2 * US / start.STEP[0]
    all_power = change * (speed * jump**2).sum() / 24 / norm
    require(all_power <= 0, "non-dissipative jump")
    wave = spectrum(jump)
    actual = spectrum(products["actual"])
    transfers = change * (wave.conj() * actual).real.sum(axis=(0, 2)) / norm
    np.testing.assert_allclose(transfers.sum(), all_power, rtol=1.0e-12, atol=1.0e-15)
    power = (jac * abs(coeff[:2] @ reference.BASIS) ** 2).sum()
    require(power > 0.0, "unresolved mode")
    stats = {}
    for key, flux in products.items():
        f = spectrum(flux)[:, 11]
        face = change * np.vdot(wave[:, 11], f).real / power
        lift = np.zeros((2, 16, 8), complex)
        for bit, s in enumerate((-1, 1)):
            lift[0, :, bit::2] = -(1 + np.sqrt(3) * s) * f / 2
            lift[1, :, bit::2] = (1 - np.sqrt(3) * s) * f / 2
        term = (lift / jac @ reference.BASIS.T) * (US / start.STEP[0] / 8)
        test = sign.power(coeff[:2], coeff[:2], term, jac)
        np.testing.assert_allclose(test["weighted"], face, rtol=1.0e-9, atol=1.0e-9)
        stats[key] = face
        tables["speed"].append(
            tag
            | {
                "term": key,
                "weighted": face,
                "joint": test["joint"],
                "x": test["x"],
                "mean": test["opposite_mean"],
                "xy": test["opposite_xy"],
                "flux_rms": rms(f),
            }
        )
    np.testing.assert_allclose(
        stats["mean_speed"] + stats["mean_jump"] + stats["product"], stats["actual"], atol=1.0e-10
    )
    np.testing.assert_allclose(
        stats["picked_electric"] + stats["picked_thermal"], stats["mean_jump"], atol=1.0e-10
    )
    np.testing.assert_allclose(transfers[11] * norm / power, stats["actual"], atol=1.0e-10)
    tables["dissipation"].append(
        tag
        | {
            "all": all_power,
            "zonal": transfers[0],
            "k11": transfers[11],
            "others": np.delete(transfers, [0, 11]).sum(),
            "k11_share": power / norm,
            "switch_fraction": switch,
            "speed_fraction": ratio(rms(spectrum(speed)[:, 11]), rms(zone(speed))),
            "jump_ratio": ratio(rms(zone(jump)), rms(wave[:, 11])),
            "jump_median": np.median(abs(zone(jump))),
            "jump_rms": rms(zone(jump)),
            "mean_jump_to_all": ratio(
                rms(spectrum(products["mean_jump"])[:, 11]), rms(actual[:, 11])
            ),
        }
    )
