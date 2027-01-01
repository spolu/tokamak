"""Prespecified within-shape, clock- and setting-matched twist comparisons."""

import numpy as np

from gyrofluid.buffer import probes
from gyrofluid.spatial.score import ratio, require
from gyrofluid.twist import run

CONTRASTS = ("T/C", "F/C", "Z/C", "Z/T", "Z/F", "O/C", "R/C", "N/C", "Z*C/(T*F)")
SETTINGS = probes.SETTINGS


def keys(sid, arm, k, factor, sub):
    return (
        (sid, f"k{k}_{factor}_plus", 0, arm, sub),
        (sid, f"k{k}_{factor}_minus", 0, arm, sub),
        (sid, "cold", 0, arm, sub),
    )


def resolved(row):
    return (
        row["eligible"]
        and row["amp"] > probes.RESOLVED
        and row["share"] is not None
        and row["share"] >= 0.99
        and row["even_ratio"] is not None
        and row["even_ratio"] <= 0.1
    )


def relative(row, base, vector, other, tolerance=0.1, cosine=0.99):
    gain = ratio(row["gain"], base["gain"]) if row["gain"] is not None else None
    cos, coh = (None, None) if vector is None or other is None else probes.overlap(vector, other)
    good = (
        row["linear"]
        and base["linear"]
        and cos is not None
        and cos >= cosine
        and gain is not None
        and abs(gain - 1) <= tolerance
    )
    return gain, cos, coh, int(bool(good))


def classify(values, ok):
    require(len(values) == 3, "incomplete settings")
    if not ok or not all(v is not None and np.isfinite(v) for v in values):
        return "unresolved"
    if max(values) <= 0.1:
        return "large reduction"
    if min(values) >= 10:
        return "large increase"
    if min(values) >= 0.5 and max(values) <= 2:
        return "comparable"
    return "intermediate/mixed"


def response(trials, frame, k):
    flags = [probes.available(t, frame) for t in trials]
    seen = None not in flags[:2]
    row = {
        "available": int(seen),
        "cold_available": int(flags[2] is not None),
        "plus_clean": flags[0],
        "minus_clean": flags[1],
        "cold_clean": flags[2],
        "eligible": int(all(flags)),
    }
    if not seen:
        return None, row
    plus, minus, cold = trials
    control = cold.density[frame] if flags[2] is not None else None
    a, metrics = probes.response(plus.density[frame], minus.density[frame], control, k)
    z = (abs(a) ** 2).sum(0)
    row.update(metrics, z0=ratio(z[0], z.sum()), z15=ratio(z[-1], z.sum()))
    return a, row


def pairs(sid, lanes, archived):
    """Retain every setting, sensitivity, unavailable endpoint and prior C match."""
    previous = {}
    checks = []
    margins = []
    for k in (4, run.TARGET[sid]):
        for f, sub in SETTINGS:
            baseline, old = probes.matched(archived, sid, k, f, sub)
            # Keep the actual archived mode vectors, not reconstructed amplitudes.
            for i in range(3):
                require(baseline[i]["linear"], "invalid historical baseline")
                previous[k, f, sub, i] = baseline[i], old[i]
    rows = {}
    vectors = {}
    times = None
    for arm in run.ARMS:
        for k in (4, run.TARGET[sid]):
            for f, sub in SETTINGS:
                trials = tuple(lanes[r] for r in keys(sid, arm, k, f, sub))
                if times is None:
                    times = trials[0].times
                require(all(t.times == times for t in trials) and len(times) == 3, "mixed clocks")
                fields = ()
                for i, t in enumerate(times):
                    label = {
                        "run": sid,
                        "scheme": arm,
                        "k": k,
                        "factor": f,
                        "sub": sub,
                        "frame": i,
                        "time_us": t * 1.0e6,
                    }
                    a, r = response(trials, i, k)
                    if not i:
                        require(
                            a is not None and resolved(r) and r["share"] > 0.99999, "invalid origin"
                        )
                        seed = r["amp"]
                        require(
                            abs(seed / (1.0e-10 / f * np.sqrt(11 / 36)) - 1.0) < 1.0e-5, "seed RMS"
                        )
                    if a is not None:
                        r.update(gain=r["amp"] / seed, linear=int(resolved(r)))
                        p = abs(a) ** 2
                        if i:
                            for axis, name in enumerate(("x", "z")):
                                for idx, value in enumerate(p.sum(axis=1 - axis)):
                                    margins.append(
                                        label
                                        | {
                                            "axis": name,
                                            "cell": idx,
                                            "share": ratio(value, p.sum()),
                                        }
                                    )
                    else:
                        r.update({k0: None for k0 in fields if k0 not in r})
                        r["linear"] = 0
                    if not i:
                        fields = tuple(r)
                    key = arm, k, f, sub, i
                    rows[key] = label | r
                    vectors[key] = a
                    own = arm, k, *SETTINGS[0], i
                    control = "C", k, f, sub, i
                    gain, cos, _, ok = relative(r, rows[own], a, vectors[own])
                    g, c, h, _ = relative(r, rows[control], a, vectors[control])
                    rows[key].update(
                        gain_vs_primary=gain,
                        cosine=cos,
                        pass_response=ok,
                        gain_vs_C=g,
                        cosine_C=c,
                        coherence_C=h,
                    )
                    if arm == "C" and i:
                        b, y = previous[k, f, sub, i]
                        require(label["time_us"] == b["time_us"], "off-clock C")
                        q, cos, _, ok = relative(r, b, a, y, tolerance=0.01, cosine=0.999)
                        checks.append(
                            label
                            | {
                                "previous": b["gain"],
                                "gain": r["gain"],
                                "relative": q,
                                "cosine": cos,
                                "replicated": ok,
                            }
                        )
    for row in rows.values():
        i, k, arm = row["frame"], row["k"], row["scheme"]
        control_ok = all(q["replicated"] for q in checks if q["k"] == k and q["frame"] <= i)
        panel_ok = all(rows[arm, k, f, s, i]["pass_response"] for f, s in SETTINGS)
        row.update(
            control_ok=int(control_ok),
            settings_ok=int(panel_ok),
            usable=int(control_ok and panel_ok),
        )
    return rows, checks, margins


def contrasts(sid, i, rows):
    direct = []
    summary = []
    selection = []
    receiver = []
    peak = run.TARGET[sid]
    base = {
        "run": sid,
        "frame": i,
        "primary": int(i == 2),
        "time_us": rows["C", 4, 1, 1000, i]["time_us"],
    }
    for k in (4, peak):
        for name in CONTRASTS:
            arms = "ZCTF" if name == CONTRASTS[-1] else name.replace("/", "")
            values = []
            ok = True
            for f, s in SETTINGS:
                q = [rows[arm, k, f, s, i] for arm in arms]
                ok &= all(v["usable"] for v in q)
                x = [v["gain"] for v in q]
                value = None
                if None not in x:
                    value = ratio(x[0], x[1]) if len(x) == 2 else ratio(x[0] * x[1], x[2] * x[3])
                values.append(value)
            status = classify(values, ok)
            tag = base | {"k": k, "contrast": name}
            for (f, s), v in zip(SETTINGS, values, strict=True):
                direct.append(tag | {"factor": f, "sub": s, "ratio": v, "eligible": int(ok)})
            summary.append(
                tag
                | {
                    "ratio": values[0],
                    "min": min(values) if None not in values else None,
                    "max": max(values) if None not in values else None,
                    "result": status,
                }
            )
    for arm in run.ARMS:
        q = []
        retained = []
        valid = True
        valid_target = True
        for f, s in SETTINGS:
            a, b, c = (rows[key, k, f, s, i] for key, k in [(arm, 4), (arm, peak), ("C", peak)])
            own = ratio(a["gain"], b["gain"]) if a["gain"] is not None else None
            control = ratio(b["gain"], c["gain"]) if b["gain"] is not None else None
            valid &= bool(a["usable"] and b["usable"] and own is not None)
            valid_target &= bool(b["usable"] and c["usable"] and control is not None)
            q.append(own)
            retained.append(control)
        for (f, s), v, y in zip(SETTINGS, q, retained, strict=True):
            selection.append(
                base
                | {
                    "scheme": arm,
                    "k": peak,
                    "factor": f,
                    "sub": s,
                    "k4_target": v,
                    "target_vs_C": y,
                    "loss": int(max(q) <= 2) if valid else None,
                    "retained": int(min(retained) >= 0.5) if valid_target else None,
                }
            )
    for f, s in SETTINGS:
        a, b = (rows[arm, 4, f, s, i] for arm in "CR")
        valid = bool(a["usable"] and b["usable"])
        moved = (
            (
                a["z_peak"] == 0
                and b["z_peak"] == 15
                and a["z0"] >= 2 * a["z15"]
                and b["z15"] >= 2 * b["z0"]
            )
            if valid
            else None
        )
        receiver.append(
            base
            | {
                "factor": f,
                "sub": s,
                "C_peak": a["z_peak"],
                "R_peak": b["z_peak"],
                "C_z0": a["z0"],
                "C_z15": a["z15"],
                "R_z0": b["z0"],
                "R_z15": b["z15"],
                "moved": int(moved) if valid else None,
            }
        )
    for r in receiver:
        r["switch"] = (
            int(all(v["moved"] for v in receiver))
            if all(v["moved"] is not None for v in receiver)
            else None
        )
    return {
        "ratios": direct,
        "comparisons": summary,
        "specificity": selection,
        "receiver": receiver,
    }
