"""Orthogonal density modes and the frozen two-timestep comparisons."""

import numpy as np

from gyrofluid.flux import pair
from gyrofluid.flux.score import norm_error, rms
from gyrofluid.node import waves
from gyrofluid.slope import ledger, run
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import ratio, require

STEPS = (1000, 2000)
ODD = ("y", "xy", "yz", "xyz")
TRANSFORM = cases._basis()[[2, 4, 6, 7]][:, ledger.LOW + 2] / 4


def modal(v):
    """Four half-differences at fixed x,z nodes to y,xy,yz,xyz coefficients."""
    require(v.shape[-1] == 4, "four y lines")
    return v @ TRANSFORM.T


def field(n):
    require(n.shape == (36, 16, 24, 8), "electron nodes")
    line = ledger.harmonic(ledger.tests(n))
    return line[..., 0], modal(line[:2, :, 1:])


def native(dg):
    mean = ledger.harmonic(dg[0, ..., 0].swapaxes(1, 2))
    slopes = ledger.harmonic(dg[0].swapaxes(1, 2)[:2, ..., [2, 4, 6, 7]])
    return mean, slopes


def amp(a, b):
    return waves.gain(rms(a), rms(b))


def metric(key, u, v, k0, k1, n):
    cos, coherence, deg = waves.alignment(v, k1)
    gain = amp(v, u)
    old_gain = amp(n, u)
    return {
        key + "_" + k: x
        for k, x in {
            "rms": rms(v),
            "kinetic_rms": rms(k1),
            "rel": norm_error(v, k1),
            "cos": cos,
            "coherence": coherence,
            "phase_deg": deg,
            "gain": gain,
            "kinetic_gain": amp(k1, k0),
            "old_gain_ratio": ratio(gain, old_gain) if gain is not None else None,
            "old_cos": waves.alignment(v, n)[0],
            "persistence_cos": waves.alignment(u, k1)[0],
        }.items()
    }


def comparison(seed, end, kinetic, old):
    m, a = seed
    n, b = end
    (v, c), (w, d) = kinetic
    ref, s = old
    power = np.sum(abs(n) ** 2, axis=1)
    row = {
        "pair_mean_rel": norm_error(n[:2], w[:2]),
        "mean_x0_share": ratio(power[0], power.sum()),
        "mean_winner": int(power.argmax()) if power.sum() else None,
        "mean_q": waves.alignment(*pair.split(n[:2]))[0],
    }
    row.update(metric("mean", m, n, v, w, ref))
    row.update(metric("slope", a, b, c, d, s))
    row.update(metric("y", a[..., 0], b[..., 0], c[..., 0], d[..., 0], s[..., 0]))
    for i, k in enumerate(ODD[1:], 1):
        row[k + "_rel"] = norm_error(b[..., i], d[..., i])
    for label, x, y in zip(
        ("x0", "x1", "common", "opposite"), [*b, *pair.split(b)], [*d, *pair.split(d)], strict=True
    ):
        row["y_" + label + "_rel"] = norm_error(x[:, 0], y[:, 0])
    return row


def details(tag, model, native):
    denom = np.linalg.norm(native) ** 2
    errors = np.linalg.norm(model - native) ** 2
    for label, x, y in zip(
        ("x0", "x1", "common", "opposite"),
        [*model, *pair.split(model)],
        [*native, *pair.split(native)],
        strict=True,
    ):
        for i, k in enumerate(ODD):
            v, w = x[:, i], y[:, i]
            cos, coh, deg = waves.alignment(v, w)
            yield tag | {
                "part": label,
                "coefficient": k,
                "rms": rms(v),
                "ref_rms": rms(w),
                "cosine": cos,
                "coherence": coh,
                "phase_deg": deg,
                "rel": norm_error(v, w),
                "ref_share": ratio(np.vdot(w, w).real, denom),
                "error_share": ratio(np.vdot(v - w, v - w).real, errors),
            }


def eligible(r):
    return bool(
        r
        and r["full"]
        and r["active"]
        and not r["touched"]
        and r["closed"]
        and all(
            r[name + "_" + k] is not None
            for name in ("mean", "slope", "y")
            for k in ("gain", "kinetic_gain", "cos")
        )
    )


def replicate(r):
    if not eligible(r):
        return False
    for name in ("mean", "slope", "y"):
        gain = r[name + "_old_gain_ratio"]
        cos = r[name + "_old_cos"]
        if gain is None or cos is None or abs(gain - 1) > 0.01 or cos < 0.999:
            return False
    return True


def decisions(rows, states, target):
    keyed = {(r["scheme"], r["sub"]): r for r in rows}
    require(len(keyed) == len(rows) and set(keyed) == set(states), "unmatched endpoints")
    controls = all(replicate(keyed.get(("N", t))) for t in STEPS)
    for (arm, t), r in keyed.items():
        n = keyed.get(("N", t))
        raw = eligible(r) and eligible(n)
        r.update(
            eligible=int(eligible(r)),
            paired=int(eligible(r) and controls),
            gain_ratio=ratio(r["mean_gain"], r["mean_kinetic_gain"])
            if r["mean_gain"] is not None
            else None,
            slope_move_vs_N=ratio(rms(states[arm, t][1] - states["N", t][1]), rms(target))
            if raw
            else None,
        )
        for key in ("slope_rel", "pair_mean_rel", "common_rate_rel", "mean_gain"):
            r[key + "_delta"] = r[key] - n[key] if raw else None
        r["slope_reduction"] = (
            1 - r["slope_rel"] / n["slope_rel"] if raw and n["slope_rel"] else None
        )
    all_ready = controls and len(rows) == len(run.PANEL) and all(r["paired"] for r in rows)
    for arm in run.ARMS:
        rr = [keyed.get((arm, t)) for t in STEPS]
        both = all(rr)
        ok = all(eligible(r) for r in rr)
        valid = ok and controls
        result = {
            "scheme": arm,
            "complete": int(both),
            "eligible": int(ok),
            "controls": int(controls),
            "paired": int(valid),
        }
        for key in (
            "gain_discrepancy",
            "step_slope_cos",
            "step_mean_cos",
            "growth",
            "wave",
            "slope_better",
            "mean_better",
            "primary",
            "material",
            "rate_better",
            "dominant",
        ):
            result[key] = None
        if ok:
            c, f = rr
            result["gain_discrepancy"] = abs(c["mean_gain"] / f["mean_gain"] - 1)
            for i, k in enumerate(("mean", "slope")):
                result["step_" + k + "_cos"] = waves.alignment(*(states[arm, t][i] for t in STEPS))[
                    0
                ]
        if valid:
            growth = all(0.5 <= r["gain_ratio"] <= 2 for r in rr)
            result["growth"] = int(growth)
            result["wave"] = int(
                growth
                and result["gain_discrepancy"] <= 0.1
                and all(
                    r["mean_cos"] >= 0.7 and r["mean_cos"] > r["mean_persistence_cos"] for r in rr
                )
            )
            if arm != "N":
                slope = all(r["slope_rel"] <= 0.9 * keyed["N", r["sub"]]["slope_rel"] for r in rr)
                better = all(r["pair_mean_rel_delta"] < 0 for r in rr)
                material = all(r["slope_move_vs_N"] >= 0.1 for r in rr)
                result.update(
                    slope_better=int(slope),
                    mean_better=int(better),
                    primary=int(slope and better and growth),
                    material=int(material),
                    rate_better=int(all(r["common_rate_rel_delta"] < 0 for r in rr)),
                )
                if all_ready:
                    result["dominant"] = int(
                        material
                        and all(
                            keyed[arm, t]["slope_move_vs_N"]
                            >= 2 * max(keyed[k, t]["slope_move_vs_N"] for k in run.ARMS if k != arm)
                            for t in STEPS
                        )
                    )
        yield result
