"""Signed, paired projections of electron density. Never use a kinetic target in these probes."""

import numpy as np

from gyrofluid.buffer import run
from gyrofluid.inner import dynamics
from gyrofluid.spatial.score import mode, norm, ratio, require

SETTINGS = ((1, 1000), (2, 1000), (1, 2000))
RESOLVED = 1.0e-13


def first(lane):
    return min(
        (i for i in [lane.inner["first"], lane.parent["low_step"]] if i is not None), default=None
    )


def available(lane, frame):
    if len(lane.trace) <= frame:
        return None
    step = frame * lane.req[-1]
    require(
        lane.trace["step"][frame] == step and lane.trace["time_s"][frame] == lane.times[frame],
        "probe clock",
    )
    return bool(lane.full[frame] and (first(lane) is None or step <= first(lane)))


def overlap(a, b):
    if min(norm(a), norm(b)) <= RESOLVED:
        return None, None
    cross = np.vdot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(cross.real), float(abs(cross))


def response(plus, minus, cold, k):
    """Odd signal includes the probe amplitude. Even error includes the zonal mode."""
    require(
        plus.shape == minus.shape == (36, 24, 16) and (cold is None or cold.shape == plus.shape),
        "probe arrays",
    )
    odd = (plus - minus) * 0.5
    even = None if cold is None else ((plus - cold) + (minus - cold)) * 0.5
    modes, power, summary = dynamics.spectrum(odd)
    a = modes[:, k - 1]
    amp = norm(a)
    rms = float(np.sqrt(np.mean(odd * odd)))
    residual = None if even is None else float(np.sqrt(np.mean(even * even)))
    fraction = ratio(amp**2, power.sum())
    p = abs(a) ** 2
    # The signs can still provide a raw gain when the cold control stopped.
    # No even-error estimate or cold overlap exists at that clock.
    control = None if cold is None else mode(cold, k)
    active = None if control is None else norm(control)
    cosine, coherence = (None, None) if control is None else overlap(a, control)
    return a, {
        "odd": rms,
        "even": residual,
        "even_ratio": None if residual is None else ratio(residual, rms),
        "nonzero_rms": summary["rms"],
        "peak": summary["peak"],
        "amp": amp,
        "share": fraction,
        "leakage": ratio(np.delete(power, k - 1).sum(), power.sum()),
        "x01": ratio(p[:2].sum(), p.sum()),
        "ends": ratio(p[:, [0, -1]].sum(), p.sum()),
        "x_peak": int(p.sum(1).argmax()) if amp else None,
        "z_peak": int(p.sum(0).argmax()) if amp else None,
        "cold_amp": active,
        "cold_cosine": cosine,
        "cold_coherence": coherence,
        "projected_share": coherence**2 if coherence is not None else None,
    }


def matched(lanes, sid, k, factor, sub):
    signs = []
    for sign in ("plus", "minus"):
        req = (sid, f"k{k}_{factor}_{sign}", 0, "P", sub)
        require(req in run.PAIRS, "unplanned comparison")
        signs.append(lanes[req])
    cold = lanes[sid, "cold", 0, "B", sub]
    trials = (*signs, cold)
    require(all(v.times[:4] == cold.times[:4] for v in trials), "different cold times")
    details = {}
    vectors = {}
    for i in range(4):
        status = [available(v, i) for v in trials]
        ok = all(status)
        ready = None not in status
        row = {
            "run": sid,
            "k": k,
            "factor": factor,
            "sub": sub,
            "frame": i,
            "time_us": 1e6 * cold.times[i],
            "available": int(ready),
            "plus_clean": status[0],
            "minus_clean": status[1],
            "cold_clean": status[2],
            "eligible": int(ok),
        }
        if ready:
            y, values = response(*(v.density[i] for v in trials), k)
            row.update(values)
            vectors[i] = y
            if not i:
                base = values["amp"]
                require(base > RESOLVED and values["share"] > 0.99999 and ok, "wrong probe origin")
            row["gain"] = ratio(values["amp"], base)
            row["linear"] = int(
                ok
                and values["amp"] > RESOLVED
                and values["even_ratio"] is not None
                and values["even_ratio"] <= 0.1
                and values["share"] is not None
                and values["share"] >= 0.99
            )
        else:
            require(i > 0, "missing origin")
            row.update({name: None for name in details[0] if name not in row})
            row["linear"] = 0
        details[i] = row
    return details, vectors


def judge(ratios, eligible):
    require(len(ratios) == len(SETTINGS), "incomplete sensitivity panel")
    if not eligible or any(v is None or not np.isfinite(v) for v in ratios):
        return "unresolved"
    if min(ratios) >= 2:
        return "k4"
    if max(ratios) <= 0.5:
        return "target"
    if min(ratios) > 0.5 and max(ratios) < 2:
        return "similar"
    return "unresolved"


def collect(lanes):
    rows = []
    ratios = []
    verdicts = []
    for sid, peak in run.TARGET.items():
        out = {}
        for k in (4, peak):
            for factor, sub in SETTINGS:
                values, field = matched(lanes, sid, k, factor, sub)
                if (factor, sub) == SETTINGS[0]:
                    main, standard = values, field
                for i, r in values.items():
                    cos, change = None, None
                    if i in field and i in standard:
                        cos = overlap(field[i], standard[i])[0]
                        change = ratio(r["gain"], main[i]["gain"])
                    agree = (
                        cos is not None
                        and cos >= 0.99
                        and change is not None
                        and abs(change - 1) <= 0.1
                    )
                    r.update(
                        vs_primary=change,
                        cosine=cos,
                        pass_response=int(bool(agree and r["linear"] and main[i]["linear"])),
                    )
                    rows.append(r)
                    out[k, factor, sub, i] = r
        for i in range(1, 4):
            report = []
            for factor, sub in SETTINGS:
                a, b = (out[k, factor, sub, i] for k in (4, peak))
                require(a["time_us"] == b["time_us"], "off-clock ratio")
                ok = a["pass_response"] and b["pass_response"]
                estimate = (
                    ratio(a["gain"], b["gain"]) if a["available"] and b["available"] else None
                )
                report.append(
                    {
                        "run": sid,
                        "target": peak,
                        "factor": factor,
                        "sub": sub,
                        "frame": i,
                        "time_us": a["time_us"],
                        "gain_4": a["gain"],
                        "gain_target": b["gain"],
                        "ratio": estimate,
                        "eligible": int(ok),
                    }
                )
            ratios.extend(report)
            values = [a["ratio"] for a in report]
            eligible = all(a["eligible"] for a in report)
            verdicts.append(
                {
                    "run": sid,
                    "frame": i,
                    "primary": int(i == 3),
                    "target": peak,
                    "eligible": int(eligible),
                    "verdict": judge(values, eligible),
                }
            )
    return {"responses": rows, "ratios": ratios, "decisions": verdicts}
