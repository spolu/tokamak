"""Matched electron-density waves on the unmodified saved clocks. No alignment or fitting."""

import numpy as np

from gyrofluid.buffer.probes import RESOLVED
from gyrofluid.inner import dynamics
from gyrofluid.ladder.cases import MODES
from gyrofluid.spatial.score import ratio, require

COLD = {"00194": 7, "00222": 10}
STEPS = (1000, 2000)


def gain(a, b):
    return a / b if min(a, b) > RESOLVED else None


def alignment(a, b):
    """Use conjugate of the model. Arrays contain all spatial sites of one mode."""
    amp, ref = (np.sqrt(np.mean(abs(x) ** 2)) for x in (a, b))
    if min(amp, ref) <= RESOLVED:
        return None, None, None
    q = np.vdot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return q.real, abs(q), float(np.angle(q, deg=True)) if q else None


def fluctuations(a):
    q = a - a[:, :1]
    return q - q.mean(axis=1, keepdims=True)


def site(p):
    require(p.shape == (36, 16), "wrong site shape")
    x, z = p.sum(1), p.sum(0)
    t = p.sum()
    return {
        "x_peak": int(x.argmax()) if t else None,
        "z_peak": int(z.argmax()) if t else None,
        "x01": ratio(x[:2].sum(), t),
        "z0": ratio(z[0], t),
        "z15": ratio(z[-1], t),
    }


def summary(a, k):
    y, p, s = dynamics.spectrum(a)
    peak = s["peak"]
    w = abs(y) ** 2
    w[:, :-1] *= 2
    total = p.sum()
    out = {
        "rms": s["rms"],
        "peak": peak,
        "peak_share": s["peak_share"],
        "k4": np.sqrt(p[3]),
        "share4": ratio(p[3], total),
        "amp": np.sqrt(p[k - 1]),
        "share": ratio(p[k - 1], total),
    }
    for key, u in [("peak", w[:, (peak or 1) - 1]), ("k4", w[:, 3]), ("all", w.sum(1))]:
        out.update({f"{key}_{name}": v for name, v in site(u).items()})
    # RMS-normalize the non-Nyquist target for the resolution test.
    return out, y[:, k - 1] * np.sqrt(2)


def evaluate(lane, reference):
    sid, arm, origin, _, _ = lane.req
    tag = dynamics.label(lane.req)
    k = MODES[sid]
    rows = {}
    vectors = {}
    for i, plasma in enumerate(lane.density):
        f = origin + i
        t, kinetic = reference[f]
        require(t == lane.times[i] == lane.trace[i]["time_s"], "unpaired sample")
        a, u = summary(plasma, k)
        b, v = summary(kinetic, k)
        if not i:
            seed = u
            initial = fluctuations(plasma)
            amp = a["amp"]
            native = b["amp"]
            np.testing.assert_allclose(plasma, kinetic, rtol=5.0e-15, atol=2.0e-15)
        signed, coherence, phase = alignment(u, v)
        whole = fluctuations(kinetic)
        model_gain = gain(a["amp"], amp)
        ref_gain = gain(b["amp"], native)
        row = (
            tag
            | {
                "frame": f,
                "time_us": t * 1.0e6,
                "source": "replay" if i <= 1 else "archive",
                "full": int(lane.full[i]),
                "active": int(lane.active[i]),
                "k": k,
            }
            | a
            | {"ref_" + key: val for key, val in b.items()}
        )
        row.update(
            cos=signed,
            coherence=coherence,
            deg=phase,
            persistence=alignment(seed, v)[0],
            whole=alignment(fluctuations(plasma), whole)[0],
            whole_persistence=alignment(initial, whole)[0],
            gain=model_gain,
            ref_gain=ref_gain,
            gain_ratio=ratio(model_gain, ref_gain) if model_gain is not None else None,
            dominated=int(a["k4"] > RESOLVED and a["share4"] >= 0.5)
            if arm == "cold" and f >= 3
            else None,
        )
        rows[f] = row
        vectors[f] = u
    return rows, vectors


def checks(row):
    if row is None:
        return {"available": 0, "physical": None, "amplitude": None, "phase": None, "passes": None}
    g, c, b = row["gain_ratio"], row["cos"], row["persistence"]
    amp = int(0.5 <= g <= 2) if g is not None else None
    phase = int(c >= 0.70 and c > b) if c is not None and b is not None else None
    return {
        "available": 1,
        "physical": row["full"],
        "amplitude": amp,
        "phase": phase,
        "passes": int(bool(amp and phase)) if row["full"] and None not in (amp, phase) else None,
    }


def sensitivity(coarse, fine):
    if coarse is None or fine is None or None in (coarse["gain"], fine["gain"]):
        return None, None
    err = abs(coarse["gain"] / fine["gain"] - 1)
    valid = (
        int(0.9 * fine["gain"] <= coarse["gain"] <= 1.1 * fine["gain"])
        if coarse["full"] and fine["full"]
        else None
    )
    return err, valid


def growth(start, series, vectors):
    sid, arm, origin = start
    require(arm == "radial" and origin in (4, 6), "not measured")
    decisions = []
    controls = []
    for frame in range(origin + 1, origin + 4):

        def get(s, n, f=frame):
            return series[*start, s, n].get(f)

        for sub in STEPS:
            tag = {"run": sid, "frame": frame, "k": MODES[sid], "sub": sub}
            c, n, b = (get(s, sub) for s in "CNB")
            historical = gdiff = delta = delta_gain = paired = cos = raw = None
            if c is not None and b is not None:
                require(c["time_us"] == b["time_us"], "off-clock history")
                cos = alignment(vectors[*start, "C", sub][frame], vectors[*start, "B", sub][frame])[
                    0
                ]
                if None not in (c["gain"], b["gain"], cos):
                    gdiff = abs(c["gain"] / b["gain"] - 1)
                    raw = int(gdiff <= 0.01 and cos >= 0.999)
                    historical = raw if c["full"] and b["full"] else None
            if c is not None and n is not None:
                require(c["time_us"] == n["time_us"], "off-clock maps")
                paired = int(c["full"] and n["full"])
                if None not in (c["cos"], n["cos"]):
                    delta = n["cos"] - c["cos"]
                if None not in (n["gain"], c["gain"]):
                    delta_gain = n["gain"] - c["gain"]
            controls.append(
                tag
                | {
                    "C_B_cos": cos,
                    "C_B_rel": gdiff,
                    "replicated": raw,
                    "physical_replication": historical,
                    "paired_full": paired,
                    "delta_cos": delta,
                    "delta_gain": delta_gain,
                }
            )
            for s, r in [("C", c), ("N", n)]:
                err, ok = sensitivity(*(get(s, j) for j in STEPS))
                info = tag | {"scheme": s} | checks(r)
                for key in (
                    "time_us",
                    "gain",
                    "ref_gain",
                    "gain_ratio",
                    "cos",
                    "persistence",
                    "coherence",
                    "deg",
                    "whole",
                    "share",
                    "ref_share",
                ):
                    info[key] = r[key] if r else None
                info.update(step_error=err, step_ok=ok)
                decisions.append(info)
    return decisions, controls


def suppression(c, n):
    gate = bool(c and c["full"] and c["k4"] > RESOLVED and c["share4"] >= 0.90)
    value = n["k4"] / c["k4"] if n and c and c["k4"] > RESOLVED else None
    passed = None
    if gate and n and n["full"] and n["share4"] is not None:
        passed = int(n["k4"] <= 0.1 * c["k4"] and n["share4"] < 0.5)
    return {"control": int(gate), "ratio": value, "suppressed": passed}


def cold(sid, series):
    f = COLD[sid]
    rows = []
    for sub in STEPS:
        c, n = (series[sid, "cold", 0, s, sub].get(f) for s in "CN")
        if c and n:
            require(c["time_us"] == n["time_us"], "different cold clocks")
        row = {"run": sid, "sub": sub, "frame": f} | suppression(c, n)
        for s, q in [("C", c), ("N", n)]:
            row.update(
                {
                    s + "_" + k: q[k] if q else None
                    for k in ("full", "k4", "share4", "rms", "peak", "peak_share")
                }
            )
        rows.append(row)
    return rows


def returns(req, rows):
    window = [r for f, r in sorted(rows.items()) if f >= 3]
    freq = [r["frame"] for r in window if r["dominated"]]
    clean = [r["frame"] for r in window if r["dominated"] and r["full"]]
    return dynamics.label(req) | {
        "last_frame": max(rows),
        "last_full": max(f for f, r in rows.items() if r["full"]),
        "max4": max((r["k4"] for r in window), default=None),
        "max_share4": max((r["share4"] for r in window if r["share4"] is not None), default=None),
        "dominant_count": len(freq),
        "first_dominant": min(freq, default=None),
        "clean_dominant_count": len(clean),
        "first_clean": min(clean, default=None),
    }
