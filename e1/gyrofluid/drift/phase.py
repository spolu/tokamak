"""Frozen two-cell phase scores. Preserve failures and separate every decision."""

import numpy as np

from gyrofluid.drift import run
from gyrofluid.flux import budget, pair, score
from gyrofluid.node import waves
from gyrofluid.spatial.score import ratio, require

STEPS = (1000, 2000)


def channels(row, model, kinetic, old):
    a, b, p = (pair.split(w[:2]) for w in (model, kinetic, old))
    row.update(old_rms=score.rms(old), q=waves.alignment(*a)[0], kinetic_q=waves.alignment(*b)[0])
    for key, v in (("x0_pair_share", model), ("kinetic_x0_pair_share", kinetic)):
        power = budget.powers(v[:2])
        row[key] = ratio(power[0], power.sum())
    for k, i, j, r in zip(("c", "d"), a, b, p, strict=True):
        cos, coh, deg = waves.alignment(i, j)
        row.update(
            {
                k + "_rms": score.rms(i),
                "kinetic_" + k + "_rms": score.rms(j),
                "old_" + k + "_rms": score.rms(r),
                "old_" + k + "_cosine": waves.alignment(i, r)[0],
                k + "_cosine": cos,
                k + "_coherence": coh,
                k + "_phase_deg": deg,
                k + "_rel_l2": score.norm_error(i, j),
            }
        )
    if row["q"] is not None:
        np.testing.assert_allclose(pair.share(*a), row["x0_pair_share"], atol=2.0e-15)


def eligible(r):
    return score.eligible(r) and all(
        r[k] is not None
        for k in (
            "q",
            "kinetic_q",
            "c_cosine",
            "d_cosine",
            "cosine",
            "gain",
            "kinetic_gain",
            "persistence_cosine",
        )
    )


def replicates(r):
    return (
        eligible(r)
        and score.replicate(r)
        and all(r[k] is not None and r[k] >= 0.999 for k in ("old_c_cosine", "old_d_cosine"))
    )


def signed(values, limit):
    return min(values) >= limit or max(values) <= -limit


def endpoints(rows, vectors):
    lookup = {(r["scheme"], r["sub"]): r for r in rows}
    require(len(lookup) == len(rows) and set(lookup) == set(vectors), "ambiguous endpoint")
    controls = all(replicates(lookup.get(("N", s))) for s in STEPS)
    results = []
    for arm in run.ARMS:
        group = [lookup.get((arm, s)) for s in STEPS]
        both = all(group)
        valid = all(eligible(r) for r in group)
        paired = controls and valid
        for s, r in zip(STEPS, group, strict=True):
            if not r:
                continue
            n = lookup.get(("N", s))
            raw = eligible(r) and eligible(n)
            r.update(
                eligible=int(eligible(r)),
                paired=int(controls and eligible(r)),
                q_change=r["q"] - n["q"] if raw else None,
                c_error_change=r["c_rel_l2"] - n["c_rel_l2"] if raw else None,
                pair_error_change=r["x01_rel_l2"] - n["x01_rel_l2"] if raw else None,
                wave_numeric=score.wave(r),
            )
        change = dt = cos = None
        primary = radial = robust = wave = positive = None
        if valid:
            a, b = group
            change = abs(a["q"] - b["q"])
            dt = abs(a["gain"] / b["gain"] - 1)
            cos = waves.alignment(*(vectors[arm, s] for s in STEPS))[0]
        if paired:
            wave = int(dt <= 0.1 and all(r["wave_numeric"] for r in group))
            positive = int(all(r["q"] > 0 for r in group))
            if arm != "N":
                primary = int(
                    positive
                    and all(r["c_error_change"] < 0 and r["pair_error_change"] < 0 for r in group)
                )
                radial = int(
                    all(
                        r["share_error"] <= lookup["N", r["sub"]]["share_error"] / 2
                        and r["pair_error_change"] < 0
                        for r in group
                    )
                )
                robust = int(signed([r["q_change"] for r in group], 0.1))
        results.append(
            {
                "scheme": arm,
                "complete": int(both),
                "eligible": int(valid),
                "controls": int(controls),
                "paired": int(paired),
                "positive": positive,
                "primary": primary,
                "robust": robust,
                "radial": radial,
                "wave": wave,
                "q_step_change": change,
                "gain_step_error": dt,
                "step_cosine": cos,
            }
        )
    return results, responses(lookup)


def responses(lookup):
    records = []
    for sub in STEPS:

        def ready(arms, step=sub):
            return all(lookup.get((s, step), {}).get("paired") for s in arms)

        interaction = small = None
        if ready("ZCSN"):
            interaction = sum(
                sign * lookup[arm, sub]["q"]
                for arm, sign in zip("ZCSN", (1, -1, -1, 1), strict=True)
            )
        for key in ("q", "x0_pair_share", "c_rel_l2", "x01_rel_l2"):
            record = {"sub": sub, "metric": key, "interaction": interaction if key == "q" else None}
            for name, lo, hi in [("mean", "L", "H"), ("face", "R", "T")]:
                low = high = small = None
                if ready("N" + lo + hi):
                    n = lookup["N", sub][key]
                    low = lookup[lo, sub][key] - n
                    high = lookup[hi, sub][key] - n
                    small = (high - low) / 2
                record.update({name + "_low": low, name + "_high": high, name + "_centered": small})
            records.append(record)
    qs = [r for r in records if r["metric"] == "q"]
    winner = None
    if all(r[k + "_centered"] is not None for r in qs for k in ("mean", "face")):
        winner = "neither"
        for a, b in [("mean", "face"), ("face", "mean")]:
            vals = [r[a + "_centered"] for r in qs]
            if signed(vals, 0.01) and all(
                abs(v) >= 2 * abs(r[b + "_centered"]) for v, r in zip(vals, qs, strict=True)
            ):
                winner = a
    for r in records:
        r["larger"] = winner if r["metric"] == "q" else None
    return records
