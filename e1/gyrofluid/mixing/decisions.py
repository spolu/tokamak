"""Frozen two-setting decisions. Never fill a missing endpoint from a saved prefix."""

from gyrofluid.buffer import probes
from gyrofluid.mixing import run
from gyrofluid.node import waves
from gyrofluid.projected import probe, score
from gyrofluid.spatial.score import ratio, require
from gyrofluid.twist import compare


def paired(rows, states):
    lookup = {(r["scheme"], r["sub"]): r for r in rows}
    require(len(lookup) == len(rows) and set(lookup) == set(states), "unmatched endpoints")
    controls = all(
        score.eligible(lookup.get((s, sub))) and lookup[s, sub]["replicated"]
        for s in "NP"
        for sub in score.STEPS
    )
    contrasts = []
    decisions = []
    for arm in run.ARMS:
        arms = [lookup.get((arm, t)) for t in score.STEPS]
        ok = all(map(score.eligible, arms))
        valid = ok and controls
        diff = abs(arms[0]["mean_gain"] / arms[1]["mean_gain"] - 1) if ok else None
        item = {
            "scheme": arm,
            "complete_pair": int(ok),
            "controls": int(controls),
            "paired": int(valid),
            "gain_discrepancy": diff,
        }
        for k in score.SELECT:
            item[k + "_step_cos"] = (
                waves.alignment(*(score.vectors(states[arm, t])[k] for t in score.STEPS))[0]
                if ok
                else None
            )
        item["wave"] = (
            int(
                diff <= 0.10
                and all(
                    0.5 <= r["gain_ratio"] <= 2
                    and r["mean_cos"] >= 0.7
                    and r["mean_cos"] > r["mean_hold_cos"]
                    for r in arms
                )
            )
            if valid
            else None
        )
        item["x0_wins"] = int(all(r["peak_x"] == 0 for r in arms)) if valid else None
        pair = []
        if arm in ("X", "M"):
            for sub, r in zip(score.STEPS, arms, strict=True):
                p = lookup.get(("P", sub))
                comp = {"scheme": arm, "sub": sub, "controls": int(controls), "paired": int(valid)}
                for k in score.SELECT:
                    comp[k + "_improvement"] = (
                        1 - r[k + "_rel"] / p[k + "_rel"] if valid and p[k + "_rel"] else None
                    )
                for k in ("even", "odd"):
                    ref = k + "_native_facing"
                    f = k + "_facing"
                    comp[k + "_half"] = (
                        int(abs(r[f] - r[ref]) <= 0.5 * abs(p[f] - p[ref])) if valid else None
                    )
                comp["material"] = int(r["joint_move"] >= 0.1) if valid else None
                comp["primary"] = (
                    int(
                        p["joint_rel"] > 0
                        and r["joint_rel"] <= 0.9 * p["joint_rel"]
                        and r["pair_rel"] < p["pair_rel"]
                        and r["slope_rel"] < p["slope_rel"]
                        and 0.5 <= r["gain_ratio"] <= 2
                    )
                    if valid
                    else None
                )
                pair.append(comp)
            contrasts.extend(pair)
        for key in ("material", "primary", "even_half", "odd_half"):
            item[key] = int(all(c[key] for c in pair)) if valid and pair else None
        decisions.append(item)
    return contrasts, decisions


def historical(modes):
    prior = [r for r in modes if r["mode"] in score.CHECK]
    require(
        len(prior) == len(score.CHECK) and {r["mode"] for r in prior} == set(score.CHECK),
        "incomplete replication",
    )
    return int(
        all(
            r["old_ratio"] is not None
            and abs(r["old_ratio"] - 1) <= 0.01
            and r["old_cos"] is not None
            and r["old_cos"] >= 0.999
            for r in prior
        )
    )


def close(row, name, tol, threshold):
    gain = row[name + "_ratio"]
    c = row[name + "_cos"]
    return bool(
        row["eligible"]
        and gain is not None
        and abs(gain - 1) <= tol
        and c is not None
        and c >= threshold
    )


def judge(rows):
    require(
        len(rows) == 12
        and {(r["scheme"], r["factor"], r["sub"]) for r in rows}
        == {(s, f, t) for s in run.ARMS for f, t in probes.SETTINGS},
        "k4 coverage",
    )
    controls = [r for r in rows if r["scheme"] in "NP"]
    replicated = all(r["old_eligible"] and close(r, "old", 0.01, 0.999) for r in controls)
    checked = {
        s: all(close(r, "primary", 0.1, 0.99) for r in rows if r["scheme"] == s) for s in run.ARMS
    }
    for arm in run.ARMS:
        ok = replicated and checked["P"] and checked["N"] and checked[arm]
        ratios = [r["p_ratio"] for r in rows if r["scheme"] == arm]
        yield {
            "scheme": arm,
            "sensitivity": int(checked[arm]),
            "replicated": int(replicated),
            "paired": int(ok),
            "class_vs_P": compare.classify(ratios, ok),
        }


def signed(lanes, previous, tables):
    for frame in (1, 2):
        current = {
            (arm, f, t): probe.sample(lanes, arm, f, t, frame)
            for arm in run.ARMS
            for f, t in probes.SETTINGS
        }
        rows = []
        for f, sub in probes.SETTINGS:
            n = current["N", f, sub]
            p = current["P", f, sub]
            for arm in run.ARMS:
                sample = current[arm, f, sub]
                _, r = sample
                for lbl, ref in [("p", p), ("n", n), ("primary", current[arm, 1, 1000])]:
                    r[lbl + "_ratio"], r[lbl + "_cos"] = probe.relative(sample, ref)
                r.update(old_eligible=None, old_ratio=None, old_cos=None)
                if arm in "NP":
                    old = probe.sample(previous, arm, f, sub, frame)
                    r["old_eligible"] = old[1]["eligible"]
                    r["old_ratio"], r["old_cos"] = probe.relative(sample, old)
                for key in ("P", "X", "M"):
                    ref = n if key == "P" else p
                    r[key.lower() + "_over_" + ref[1]["scheme"].lower()] = (
                        ratio(current[key, f, sub][1]["gain"], ref[1]["gain"])
                        if current[key, f, sub][1]["gain"] is not None
                        else None
                    )
                rows.append(r)
        tables["probes"].extend(rows)
        tables["guard"].extend({"frame": frame} | r for r in judge(rows))
