"""K11 growth and shape. Keep raw metrics separate from paired physical decisions."""

import numpy as np

from gyrofluid.flux import pair
from gyrofluid.flux.score import norm_error, rms
from gyrofluid.node import waves
from gyrofluid.projected.reference import BASIS, MODES, ODD
from gyrofluid.slope import ledger, resolve
from gyrofluid.spatial.score import ratio, require

STEPS = (1000, 2000)
SELECT = ("mean", "pair", "slope", "joint", "x_common", "xy_opposite")
CHECK = ("mean", "slope", "joint")


def polynomial(n):
    require(n.shape == (36, 16, 24, 8), "density nodes")
    return ledger.harmonic(n @ BASIS.T / 8)


def native(packet):
    return ledger.harmonic(packet[0].swapaxes(1, 2))


def vectors(u):
    require(u.shape == (36, 16, 8), "full k11 polynomial")
    v = pair.split(u[:2])
    result = {
        "mean": u[..., 0],
        "pair": u[:2, :, 0],
        "slope": u[:2, ..., ODD],
        "joint": np.stack((v[0, :, 1], v[1, :, 4])),
    }
    for i, channel in enumerate(("common", "opposite")):
        for k, name in enumerate(MODES):
            result[name + "_" + channel] = v[i, :, k]
    return result


def metric(a, b, k0, k1, n=None, old=None):
    cos, coh, angle = waves.alignment(b, k1)
    gain = waves.gain(rms(b), rms(a))
    ref = waves.gain(rms(k1), rms(k0))
    archived = None if old is None else waves.gain(rms(old), rms(a))
    return {
        "start_rms": rms(a),
        "rms": rms(b),
        "native_start_rms": rms(k0),
        "native_rms": rms(k1),
        "gain": gain,
        "native_gain": ref,
        "rel": norm_error(b, k1),
        "cos": cos,
        "coherence": coh,
        "phase_deg": angle,
        "hold_cos": waves.alignment(a, k1)[0],
        "hold_rel": norm_error(a, k1),
        "move": ratio(rms(b - n), rms(k1)) if n is not None else None,
        "old_ratio": ratio(gain, archived) if gain is not None else None,
        "old_cos": waves.alignment(b, old)[0] if old is not None else None,
    }


def closure(bins, delta):
    v = bins[1:].sum(0)
    direct = v[..., 59]
    parts = v[..., :59].sum(-1)
    values = {}
    for key, index in [("mean", 0), ("x", 1), ("xy", 4), ("slope", ODD)]:
        for x in (0, 1):
            target = delta[x][..., index]
            for k, err in [
                ("parts", parts - delta),
                ("rhs", direct - delta),
                ("gap", parts - direct),
            ]:
                values[f"x{x}_{key}_{k}_rel"] = ratio(rms(err[x][..., index]), rms(target))
    values["closed"] = int(all(e is not None and e <= 1e-6 for e in values.values()))
    return values


def snapshot(tag, seed, end, observations, baseline, old, tables):
    a, b, c, d, base, original = [
        vectors(v) if v is not None else {} for v in (seed, end, *observations, baseline, old)
    ]
    row = tag.copy()
    resolved = True
    matched = True
    for k, item in b.items():
        metrics = metric(a[k], item, c[k], d[k], base.get(k), original.get(k))
        tables["modes"].append(tag | {"mode": k} | metrics)
        if k in SELECT:
            resolved &= all(
                metrics[field] is not None for field in ("gain", "native_gain", "cos", "hold_cos")
            )
            for field in ("gain", "native_gain", "rel", "cos", "phase_deg", "hold_cos", "move"):
                row[k + "_" + field] = metrics[field]
        if k in CHECK:
            matched &= (
                metrics["old_ratio"] is not None
                and abs(metrics["old_ratio"] - 1) <= 0.01
                and metrics["old_cos"] is not None
                and metrics["old_cos"] >= 0.999
            )
    row["resolved"] = int(resolved)
    row["replicated"] = int(matched) if tag["scheme"] == "N" else None
    for key, r in resolve.radial(tag, end[:2], observations[1][:2]):
        tables[key].append(r)
        if key == "radial":
            row[r["parity"] + "_facing"] = r["facing_fraction"]
    for key, r in resolve.radial(tag, observations[1][:2], observations[1][:2]):
        if key == "radial":
            row[r["parity"] + "_native_facing"] = r["facing_fraction"]
    power = (abs(b["mean"]) ** 2).sum(1)
    row.update(
        x0_share=ratio(power[0], power.sum()),
        peak_x=int(power.argmax()) if power.sum() else None,
        gain_ratio=ratio(row["mean_gain"], row["mean_native_gain"]) if resolved else None,
    )
    return row


def eligible(row):
    return bool(
        row
        and row["full"]
        and row["active"]
        and not row["touched"]
        and row["resolved"]
        and row["closed"]
    )


def compare(rows, states):
    lookup = {(r["scheme"], r["sub"]): r for r in rows}
    require(len(lookup) == len(rows) and set(lookup) == set(states), "duplicate or unmatched score")
    pair_rows = []
    for sub in STEPS:
        n, p = (lookup.get((s, sub)) for s in "NP")
        valid = eligible(n) and bool(n["replicated"]) and eligible(p)
        item = {
            "sub": sub,
            "N_eligible": int(eligible(n)),
            "P_eligible": int(eligible(p)),
            "N_replication": n["replicated"] if eligible(n) else None,
            "paired": int(valid),
        }
        for k in ("joint", "slope", "pair", "mean", "x_common", "xy_opposite"):
            item[k + "_improvement"] = (
                1 - p[k + "_rel"] / n[k + "_rel"] if valid and n[k + "_rel"] else None
            )
        for k in ("even", "odd"):
            name = k + "_facing"
            target = k + "_native_facing"
            item[k + "_half"] = (
                int(abs(p[name] - p[target]) <= 0.5 * abs(n[name] - n[target])) if valid else None
            )
        item.update(
            material=int(p["joint_move"] >= 0.1) if valid else None,
            primary=int(
                n["joint_rel"] > 0
                and p["joint_rel"] <= 0.9 * n["joint_rel"]
                and p["slope_rel"] < n["slope_rel"]
                and p["pair_rel"] < n["pair_rel"]
                and 0.5 <= p["gain_ratio"] <= 2
            )
            if valid
            else None,
        )
        pair_rows.append(item)
    paired = all(r["paired"] for r in pair_rows)
    decisions = []
    for arm in "NP":
        runs = [lookup.get((arm, t)) for t in STEPS]
        ok = all(map(eligible, runs))
        diff = abs(runs[0]["mean_gain"] / runs[1]["mean_gain"] - 1) if ok else None
        decisions.append(
            {
                "scheme": arm,
                "paired": int(paired),
                "gain_discrepancy": diff,
                "wave": int(
                    diff <= 0.1
                    and all(
                        0.5 <= r["gain_ratio"] <= 2
                        and r["mean_cos"] >= 0.70
                        and r["mean_cos"] > r["mean_hold_cos"]
                        for r in runs
                    )
                )
                if paired
                else None,
                "x0_wins": int(all(r["peak_x"] == 0 for r in runs)) if paired else None,
                "shape": int(all(r["even_half"] and r["odd_half"] for r in pair_rows))
                if paired and arm == "P"
                else None,
                "primary": int(all(r["primary"] for r in pair_rows))
                if paired and arm == "P"
                else None,
                "material": int(all(r["material"] for r in pair_rows))
                if paired and arm == "P"
                else None,
            }
        )
        for k in SELECT:
            decisions[-1][k + "_step_cos"] = (
                waves.alignment(*(vectors(states[arm, t])[k] for t in STEPS))[0] if ok else None
            )
    return pair_rows, decisions
