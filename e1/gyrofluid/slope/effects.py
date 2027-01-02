"""Closure, phase accounting, static y operator and net response on the edited path."""

import numpy as np

from gyrofluid import start
from gyrofluid.drift import operator
from gyrofluid.flux import origin, pair
from gyrofluid.flux.score import rms
from gyrofluid.node import waves
from gyrofluid.slope import ledger, run, score
from gyrofluid.spatial.score import ratio, require


def projection(a, b):
    p = np.vdot(a, a).real
    return np.vdot(a, b) / p if p else None


def pieces(v):
    return score.modal(v[..., 1:, :].swapaxes(-2, -1)).swapaxes(-2, -1)


def close(bins, initial, end):
    a, b = initial
    v, w = end
    raw = bins[1:].sum(0)
    results = {}
    for key, h, delta in [("mean", raw[:, :, 0], (v - a)[:2]), ("slope", pieces(raw), w - b)]:
        for x in range(2):
            total = h[x, ..., :59].sum(-1)
            sample = h[x, ..., 59]
            for k, err in [
                ("sum", total - delta[x]),
                ("rhs", sample - delta[x]),
                ("sum_rhs", total - sample),
            ]:
                results[f"{key}_x{x}_{k}_rel"] = ratio(rms(err), rms(delta[x]))
    results["closed"] = int(all(e is not None and e <= 1e-6 for e in results.values()))
    return results


def history(tag, bins, seed, end, times):
    mean, slopes = seed
    mean = mean[:2].copy()
    slopes = slopes.copy()
    for i, chunk in enumerate(bins):
        if i:
            mean += chunk[:, :, 0, 59]
            slopes += pieces(chunk)[..., 59]
        yield tag | {
            "tenth": i,
            "time_us": (times[0] + i * (times[1] - times[0]) / 10) * 1.0e6,
            "mean_rms": rms(mean),
            "slope_rms": rms(slopes),
            "x0_mean_share": pair.share(*pair.split(mean)),
            **{key + "_rms": rms(slopes[..., j]) for j, key in enumerate(score.ODD)},
        }
    np.testing.assert_allclose(
        mean, end[0][:2], rtol=0, atol=1.0e-6 * np.linalg.norm(end[0][:2] - seed[0][:2])
    )
    np.testing.assert_allclose(
        slopes, end[1], rtol=0, atol=1.0e-6 * np.linalg.norm(end[1] - seed[1])
    )


def term_rows(tag, bins, seed, final, kinetic):
    t0, t1 = kinetic
    target = t1 - t0
    error = final - t1
    blocks = pieces(bins)
    values = blocks[1:].sum(0)
    for i, (group, name) in enumerate(ledger.LABELS):
        v = values[..., i]
        r = tag | {
            "term": i,
            "group": group,
            "component": name,
            "size": ratio(rms(v), rms(t1)),
            "origin_rms_us": rms(blocks[0, ..., i]) * start.CS * 1.0e-6,
        }
        for key, direction in [("increment", target), ("error", error), ("final", final)]:
            p = projection(direction, v)
            r[key + "_re"] = p.real if p is not None else None
            r[key + "_im"] = p.imag if p is not None else None
        r["seed_error_re"] = projection(error, seed - t1).real if i == 59 and rms(error) else None
        yield r


def combine(tag, bins, final, ref):
    """Disjoint physical groups. Sum volume and face vectors before measuring."""
    v = pieces(bins[1:].sum(0))
    u = pieces(bins[0])
    keys = set()
    groups = {
        "mean_y": (25, 49),
        "drive_y": (24, 48),
        "drive_x01": (8,),
        "drive_x12": (16,),
        "parallel": (35, 43),
        "penalty_x": (13, 21),
        "penalty_y": (29,),
        "penalty_z": (45,),
        "other_electric": (0, 1, 2, 9, 10, 17, 18, 26, 32, 33, 34, 40, 41, 42, 50),
        "magnetic": (4, 12, 20, 28, 36, 44, 52),
        "loss_source": (56, 57),
        "edit": (58,),
    }
    for k, index in groups.items():
        require(keys.isdisjoint(index), "overlap")
        keys.update(index)
        q = np.take(v, index, axis=-1).sum(-1)
        initial = np.take(u, index, axis=-1).sum(-1)
        r = tag | {
            "group": k,
            "origin_rms_us": rms(initial) * start.CS * 1.0e-6,
            "rel": rms(q) / rms(ref),
        }
        for name, signal in [("all", q), ("y", q[..., 0])]:
            t = final if name == "all" else final[..., 0]
            p = projection(t, signal)
            r[name + "_re"] = p.real
            r[name + "_im"] = p.imag
        yield r
    require(not np.take(v, list(set(range(59)) - keys), axis=-1).any(), "unclassified transport")


def change(n, trial, target, bins, reference, arm):
    delta = trial - n
    error = n - target
    v = pieces(bins[1:].sum(0))
    u = pieces(reference[1:].sum(0))
    add = v[..., 58]
    feedback = (v[..., :58] - u[..., :58]).sum(-1)
    np.testing.assert_allclose(add + feedback, delta, atol=1e-9, rtol=1.0e-6)
    frozen = -0.1 * np.take(u, run.CUTS[arm], axis=-1).sum(-1)
    row = {"edit_net_cosine": waves.alignment(add, delta)[0]}
    for key, a in [("direct", add), ("net", delta), ("feedback", feedback), ("fixed", frozen)]:
        p = projection(error, a)
        row.update(
            {
                key + "_move": rms(a) / rms(target),
                key + "_projection": p.real if p is not None else None,
                key + "_quadrature": p.imag if p is not None else None,
            }
        )
    return row


def action(geo, n, phi):
    """Re-evaluate mean advection with no edit. Also test cancellation of the D rate."""
    v = operator.velocity(geo, phi)
    action = pair.split(operator.coefficients(v, n).sum(-1))[0]
    drift = np.cross(geo[:, :, None, :, 3:6], origin.gradient(phi))[..., 1] / geo[:, :, None, :, 0]
    drift -= drift.mean(2, keepdims=True)
    mean = n.mean(2, keepdims=True)
    flipped = mean[..., np.arange(8) ^ 2]
    parts = []
    result = {}
    for key, density in [
        ("even", (mean + flipped) / 2),
        ("odd", (mean - flipped) / 2),
        ("all", mean),
    ]:
        q = ledger.harmonic(drift * density)
        lo = q[..., ledger.LOW]
        hi = q[..., ledger.LOW + 2]
        volume = np.sqrt(3) * (lo + hi) / start.STEP[1]
        net = ledger.symbol((lo + hi) / 2, (hi - lo) / 2)
        parts.append(net)
        for name, rate in [("volume", volume), ("face", net - volume), ("net", net)]:
            result[key + "_" + name] = rms(rate) * start.CS * 1.0e-6
    np.testing.assert_allclose(parts[0] + parts[1], parts[2], atol=2.0e-12)
    result["mean_odd_rms"] = rms((mean - flipped) / 2)
    result["common_rms_us"] = rms(action) * start.CS * 1.0e-6
    result["net_to_volume"] = ratio(result["all_net"], result["all_volume"])
    return action, result
