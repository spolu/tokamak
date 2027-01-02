"""Frozen NT k11 location and wave tests. Never infer eligibility from file presence."""

import numpy as np

from gyrofluid.buffer.probes import RESOLVED
from gyrofluid.flux import run
from gyrofluid.node import waves
from gyrofluid.node.reduce import unanimous
from gyrofluid.spatial.score import ratio, require

STEPS = (1000, 2000)


def mode(a):
    """One-sided k11 RMS convention. Inputs are ordered [x,y,z]."""
    return waves.summary(a, 11)[1]


def rms(a):
    return np.sqrt(np.mean(abs(a) ** 2))


def norm_error(a, b):
    return ratio(np.linalg.norm(a - b), np.linalg.norm(b))


def location(v):
    p = abs(v) ** 2
    info = waves.site(p)
    out = {"rms": rms(v), "x_peak": info["x_peak"], "z_peak": info["z_peak"]}
    for i in range(2):
        out[f"x{i}_rms"] = rms(v[i])
        out[f"x{i}_share"] = ratio(p[i].sum(), p.sum())
    return out


def endpoint(u, v, k0, k1, archived):
    """u,v: start and forecast. k0,k1: measurements. archived: previous N endpoint."""
    gain = waves.gain(rms(v), rms(u))
    ref = waves.gain(rms(k1), rms(k0))
    prev = waves.gain(rms(archived), rms(u))
    cosine, coherence, deg = waves.alignment(v, k1)
    result = location(v) | {"kinetic_" + k: q for k, q in location(k1).items()}
    result.update(
        gain=gain,
        kinetic_gain=ref,
        gain_ratio=ratio(gain, ref) if gain is not None else None,
        old_gain=prev,
        gain_over_old=ratio(gain, prev) if gain is not None else None,
        old_cosine=waves.alignment(v, archived)[0],
        cosine=cosine,
        coherence=coherence,
        phase_deg=deg,
        persistence_cosine=waves.alignment(u, k1)[0],
        x01_rel_l2=norm_error(v[:2], k1[:2]),
        all_rel_l2=norm_error(v, k1),
    )
    result["share_error"] = (
        abs(result["x0_share"] - result["kinetic_x0_share"])
        if result["x0_share"] is not None
        else None
    )
    for x in range(2):
        c, h, a = waves.alignment(v[x], k1[x])
        prefix = f"x{x}_"
        result.update(
            {
                prefix + "ratio": waves.gain(rms(v[x]), rms(k1[x])),
                prefix + "cos": c,
                prefix + "coherence": h,
                prefix + "deg": a,
                prefix + "rel_l2": norm_error(v[x], k1[x]),
            }
        )
    return result


def eligible(r):
    return bool(r and r["full"] and not r["touched"] and r["rms"] > RESOLVED and r["closed"])


def replicate(r):
    return bool(
        eligible(r)
        and r["gain_over_old"] is not None
        and r["old_cosine"] is not None
        and abs(r["gain_over_old"] - 1) <= 0.01
        and r["old_cosine"] >= 0.999
    )


def wave(r):
    if not r or None in (r["gain_ratio"], r["cosine"], r["persistence_cosine"]):
        return None
    return int(
        0.5 <= r["gain_ratio"] <= 2
        and r["cosine"] >= 0.70
        and r["cosine"] > r["persistence_cosine"]
    )


def contrast(r, n):
    both = bool(r and n and None not in (r["share_error"], n["share_error"]))
    paired = eligible(r) and replicate(n)
    change = r["x0_share"] - n["x0_share"] if both else None
    halved = int(r["share_error"] <= 0.5 * n["share_error"]) if both else None
    lower = int(r["x01_rel_l2"] < n["x01_rel_l2"]) if both else None
    return {
        "paired": int(paired),
        "delta_share": change,
        "halved": halved,
        "lower_l2": lower,
        "delta_error": r["x01_rel_l2"] - n["x01_rel_l2"] if both else None,
        "recovery": int(halved and lower) if paired else None,
        "wave_numeric": wave(r),
    }


def compare(scores, vectors):
    lookup = {(r["scheme"], r["sub"]): r for r in scores}
    require(len(lookup) == len(scores), "duplicate endpoint")
    decisions = []
    interactions = []
    for sub in STEPS:
        control = lookup.get(("N", sub))
        for arm in run.ARMS:
            r = lookup.get((arm, sub))
            if r is not None:
                r.update(contrast(r, control))
        for label, signs in [("X-I-O+N", "XION"), ("M-X-Y+N", "MXYN")]:
            rows = [lookup.get((s, sub)) for s in signs]
            ok = all(r and r["paired"] for r in rows)
            delta = None
            if all(r and r["x0_share"] is not None for r in rows):
                delta = sum(t * r["x0_share"] for t, r in zip((1, -1, -1, 1), rows, strict=True))
            interactions.append(
                {"sub": sub, "contrast": label, "paired": int(ok), "delta_share": delta}
            )
    for arm in run.ARMS:
        pair = [lookup.get((arm, sub)) for sub in STEPS]
        both = all(pair)
        clean = all(eligible(r) for r in pair)
        valid = all(r and r["paired"] for r in pair)
        step = cos = material = recovery = wave_ok = None
        if both:
            a, b = pair
            cos = waves.alignment(*(vectors[arm, s] for s in STEPS))[0]
            if None not in (a["gain"], b["gain"]):
                step = abs(a["gain"] / b["gain"] - 1)
            if clean and step is not None:
                wave_ok = unanimous([a["wave_numeric"], b["wave_numeric"], int(step <= 0.1)])
            if valid:
                changes = [r["delta_share"] for r in pair]
                material = int(min(changes) >= 0.05 or max(changes) <= -0.05)
                recovery = unanimous(r["recovery"] for r in pair)
        decisions.append(
            {
                "scheme": arm,
                "complete": int(both),
                "eligible": int(clean),
                "paired": int(valid),
                "material": material if arm != "N" else None,
                "recovery": recovery if arm != "N" else None,
                "gain_step_error": step,
                "step_cosine": cos,
                "wave": wave_ok,
            }
        )
    return decisions, interactions
