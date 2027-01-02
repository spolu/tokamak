"""Accepted stage power and moment closure. Keep raw M0 and divided n distinct."""

import numpy as np

from gyrofluid.mixing import load
from gyrofluid.nativeflux import stages
from gyrofluid.nativeflux.stages import BASIS, JINDEX, LABELS, SIGNS, SPECIES
from gyrofluid.spatial.score import ratio, require

NAMES = (*LABELS[1:16], "other", "collisionless_remainder", "rest_of_face", "flux_gap")
PHASES = np.array([1.0, 1.0, 4.0]) / 6


def multi(a):
    """Append charge, retaining both individual species. Leading axis = species."""
    return np.einsum("rs,s...->r...", SIGNS, a)


def norm(a):
    return np.linalg.norm(a)


def vpower(a, j):
    return (abs(a @ BASIS) ** 2 * j).sum(axis=(-3, -2, -1))


def derivatives(a):
    # a: species, x, z, term, polynomial. Not all columns are additive.
    raw = a[..., 1:16, :]
    extra = np.stack(
        (
            a[..., 1, :] - a[..., 2, :],
            a[..., 2, :] - a[..., 3:11, :].sum(-2),
            a[..., 12, :] - a[..., 14, :],
            a[..., 4, :] - a[..., 11, :] - a[..., 12, :],
        ),
        -2,
    )
    return np.concatenate((raw, extra), -2)


def joint(a):
    return np.stack(
        (a[..., 0, :, 1] + a[..., 1, :, 1], a[..., 0, :, 4] - a[..., 1, :, 4]), axis=-2
    ) / np.sqrt(2)


def integral(a, dt, j):
    # batch,stage,species,x,z,term,mode -> batch,stage,species,term,x,z,mode
    all_fields = multi(a.transpose(2, 0, 1, 3, 4, 5, 6)).transpose(1, 2, 0, 3, 4, 5, 6)
    state = all_fields[..., 0, :]
    rates = np.moveaxis(derivatives(all_fields), -2, 3)
    weight = dt[:, None] * PHASES
    x = state @ BASIS
    kinetic = (
        2
        * np.einsum(
            "bs,bsrxzi,bsrtxzi,xzi->brt", weight, x.conj(), rates @ BASIS, j, optimize=True
        ).real
    )
    coupled = (
        2
        * np.einsum(
            "bs,bsrai,bsrtai->brta", weight, joint(state).conj(), joint(rates), optimize=True
        ).real
    )
    linear = np.einsum("bs,bsrtxzi->brtxzi", weight, rates)
    direct = np.einsum("bs,bsrxzti->brtxzi", weight, all_fields[..., 16:, :])
    return kinetic, coupled, linear, direct


def assembled(raw):
    """Continuous test at radial node 1. Input already includes J."""
    return load.deposit(np.ones((2, 16, 8, 1)), raw @ BASIS)


def lifts(a):
    # Weighted first face cancels for every continuous radial test, prior to assembly.
    j = a[..., 18:, :]
    left = j[..., 0, :, :, :]
    right = j[..., 1, :, :, :]
    even = [0, 2, 3, 6]
    odd = [1, 4, 5, 7]
    upper = left[..., even]
    lower = right[..., even]
    return np.stack(
        (upper + lower, left[..., odd] - np.sqrt(3) * upper, right[..., odd] + np.sqrt(3) * lower)
    )


def stage_residual(a, dt, next_state):
    state = a[..., 0, :]
    rate = a[..., 1, :]
    v = state[:, 0]
    dx = dt.reshape(-1, 1, 1, 1, 1)
    first = v + dx * rate[:, 0]
    second = 0.75 * v + 0.25 * (state[:, 1] + dx * rate[:, 1])
    last = (v + 2 * (state[:, 2] + dx * rate[:, 2])) / 3
    return np.stack((first - state[:, 1], second - state[:, 2], last - next_state))


def check_blocks(path, times, dt, snaps, log, tables, *, analyze=None):
    jac = np.fromfile(path / "jac.f64", "<f8").reshape(2, 16, 24, 8)
    require(np.isfinite(jac).all() and jac.min() > 0, "bad Jacobian")
    j = jac.mean(2)
    variation = abs(jac - j[:, :, None]).max() / j.max()
    states = []
    raw = []
    for frame in (4, 5):
        n = snaps[frame][1][:2, :2].swapaxes(2, 3)
        states.append(multi(stages.harmonic(n, 3)))
        raw.append(multi(stages.harmonic(((n @ BASIS) * jac) @ BASIS.T / 8, 3)))
    _start, end = states
    _initial, final = raw
    size = len(dt)
    actions = []
    powers = []
    linear = np.zeros((10, 3, len(NAMES), 2, 16, 8), complex)
    direct = np.zeros((10, 3, 6, 2, 16, 8), complex)
    splits = np.arange(11) * size // 10
    require(np.diff(splits).min() > 0, "too few updates")
    touches = np.searchsorted(splits[1:], np.arange(size), side="right")
    samples = {size: end}
    weighted = {size: final}
    check = np.zeros((2, 4))
    peak = np.zeros((2, 2))
    previous = None
    consistency = np.zeros((3, 2))
    lift = 0.0
    flux = 0.0
    split = 0.0
    jac_check = 0.0
    for offset, a, e in stages.read_blocks(path, size):
        k = len(a)
        clock = dt[offset : offset + k]
        if offset == 0:
            origin = a[0, 0].copy()
            stages.witness(path, log, jac, origin, tables)
        else:
            consistency[2] = np.maximum(
                consistency[2], abs(previous - a[0, 0, ..., 0, :]).max(axis=(1, 2, 3))
            )
        prediction = (
            a[:, 0, ..., 0, :]
            + 2 * (a[:, 2, ..., 0, :] + clock[:, None, None, None, None] * a[:, 2, ..., 1, :])
        ) / 3
        previous = prediction[-1].copy()
        right = np.concatenate((a[1:, 0, ..., 0, :], prediction[-1:]))
        residue = stage_residual(a, clock, right)
        consistency = np.maximum(consistency, abs(residue).max(axis=(1, 3, 4, 5)))
        check += e.sum((0, 1))
        require(e[..., 1::2].min() > 0, "zero test reference")
        peak = np.maximum(peak, np.sqrt(e[..., 0::2] / e[..., 1::2]).max((0, 1)))
        lift = max(lift, abs(lifts(a)).max())
        flux = max(flux, abs(a[..., 4, :] - a[..., 11, :] - a[..., 12, :]).max())
        split = max(split, abs(a[..., 12, :] - a[..., 13:16, :].sum(-2)).max())
        jac_check = max(
            jac_check,
            abs((a[..., JINDEX, :] @ BASIS) * j[..., None, :] - a[..., 16:, :] @ BASIS).max(),
        )
        for i in splits[:-1]:
            if offset <= i < offset + k:
                samples[i] = multi(a[i - offset, 0, ..., 0, :])
                weighted[i] = multi(a[i - offset, 0, ..., 16, :])
        scalar, coupled, vector, density = integral(a, clock, j)
        actions.append(scalar)
        powers.append(coupled)
        np.add.at(linear, touches[offset : offset + k], vector)
        np.add.at(direct, touches[offset : offset + k], density)
    consistency[2] = np.maximum(consistency[2], abs(previous - end[:2]).max(axis=(1, 2, 3)))
    rms = np.sqrt(check[:, 0::2] / check[:, 1::2])
    for i, name in enumerate(SPECIES[:2]):
        tables["stages"].append(
            {
                "species": name,
                "flux_rms": rms[i, 0],
                "collisionless_rms": rms[i, 1],
                "flux_max_stage": peak[i, 0],
                "collisionless_max_stage": peak[i, 1],
                "stage1_max": consistency[0, i],
                "stage2_max": consistency[1, i],
                "step_max": consistency[2, i],
                "jac_y_rel": variation,
                "j_product_max": jac_check,
                "lift_max": lift,
                "flux_max": flux,
                "split_max": split,
            }
        )
    a = np.concatenate(actions)
    c = np.concatenate(powers)
    scalar = np.add.reduceat(a, splits[:-1])
    coupled = np.add.reduceat(c, splits[:-1])
    meta = summary(
        splits, times, j, states, raw, samples, weighted, scalar, coupled, linear, direct, tables
    )
    if analyze is not None:
        path = np.stack([samples[k] for k in splits])
        analyze(j, states, origin, scalar, coupled, linear, tables, times[splits], path)
    meta["flux_pass"] = int(rms[:, 0].max() <= 1.0e-8)
    return meta


def summary(
    splits, times, j, states, raw, samples, weighted, scalar, coupled, linear, direct, tables
):
    start, end = states
    initial, final = raw
    change = end - start
    d_raw = final - initial
    initial_power = vpower(start, j)
    growth = vpower(end, j) - initial_power
    require((growth != 0).all(), "zero net power")
    norm_d = np.array([norm(v) for v in change])
    norm_j = np.array([norm(v) for v in d_raw])
    joint_growth = (abs(joint(end)) ** 2 - abs(joint(start)) ** 2).sum((1, 2))
    checks = []
    for i, species in enumerate(SPECIES):
        anchor = norm_d[i] if i < 2 else max(norm_d[:2])
        raw_anchor = norm_j[i] if i < 2 else max(norm_j[:2])
        origin = norm(samples[0][i] - start[i]) / anchor
        gap = norm(linear[:, i, 0].sum(0) - change[i])
        jg = norm(direct[:, i, 1].sum(0) - d_raw[i])
        bg = scalar[:, i, NAMES.index("background")].sum() / growth[i]
        jump = scalar[:, i, NAMES.index("jump")].sum() / growth[i]
        signed = scalar[:, i, 0].sum() / growth[i] - 1
        row = {
            "species": species,
            "start_power": initial_power[i],
            "growth": growth[i],
            "growth_over_start": growth[i] / initial_power[i],
            "origin_scaled": origin,
            "j_origin_scaled": norm(weighted[0][i] - initial[i]) / raw_anchor,
            "closure_relative": gap / norm_d[i],
            "closure_scaled": gap / anchor,
            "j_closure_relative": jg / norm_j[i],
            "j_closure_scaled": jg / raw_anchor,
            "power_residual": signed,
            "jump_fraction": jump,
            "background_fraction": bg,
            "nonface_fraction": 1 - scalar[:, i, NAMES.index("first")].sum() / growth[i],
        }
        checks.append(row)
        tables["closure"].append(row)
    for tick in range(11):
        lo, hi = (0, 10) if not tick else (tick - 1, tick)
        a, b = splits[lo], splits[hi]
        begin = samples[a] if tick else start
        right = samples[b]
        actual = vpower(right, j) - vpower(begin, j)
        vec = linear[lo:hi].sum(0)
        rate = scalar[lo:hi].sum(0)
        pair = coupled[lo:hi].sum(0)
        jn = direct[lo:hi].sum(0)
        for i, species in enumerate(SPECIES):
            tag = {"species": species, "tick": tick}
            diff = right[i] - begin[i]
            tables["bins"].append(
                tag
                | {
                    "steps": b - a,
                    "left_us": times[a] * 1e6,
                    "right_us": times[b] * 1e6,
                    "increase": actual[i] / growth[i],
                    "power_gap": (rate[i, 0] - actual[i]) / growth[i],
                    "rhs_gap": norm(vec[i, 0] - diff) / norm_d[i],
                    "growth": np.sqrt(vpower(right[i], j) / initial_power[i]),
                    "a_gain": ratio(norm(joint(right[i])[0]), norm(joint(start[i])[0])),
                    "b_gain": ratio(norm(joint(right[i])[1]), norm(joint(start[i])[1])),
                }
            )
            for k, name in enumerate(NAMES):
                delta = vec[i, k]
                product = np.vdot(change[i], delta) / norm_d[i] ** 2
                tables["actions"].append(
                    tag
                    | {
                        "term": name,
                        "k11": rate[i, k] / growth[i],
                        "initial_units": rate[i, k] / initial_power[i],
                        "a": ratio(pair[i, k, 0], joint_growth[i]),
                        "b": ratio(pair[i, k, 1], joint_growth[i]),
                        "joint": ratio(pair[i, k].sum(), joint_growth[i]),
                        "vector_real": product.real,
                        "vector_imag": product.imag,
                        "vector_norm": norm(delta) / norm_d[i],
                    }
                )
            target = assembled(d_raw[i])
            total = norm(target)
            for k, name in enumerate(("rhs", "first", "jump", "mean_speed", "background"), 1):
                values = jn[i, k]
                load_value = assembled(values)
                product = np.vdot(target, load_value)
                tables["continuous"].append(
                    tag
                    | {
                        "term": name,
                        "size": ratio(norm(load_value), total),
                        "real": ratio(product.real, total**2),
                        "imag": ratio(product.imag, total**2),
                        "cancellation": ratio(norm(load_value), norm(values)),
                    }
                )
    return {
        "growth_positive": int(growth[0] > 0),
        "linear_pass": int(
            max(
                max(
                    r["origin_scaled"],
                    r["j_origin_scaled"],
                    r["closure_scaled"],
                    r["j_closure_scaled"],
                )
                for r in checks
            )
            <= 1.0e-6
        ),
        "power_pass": int(abs(checks[0]["power_residual"]) <= 1.0e-3),
        "background": checks[0]["background_fraction"],
        "jump": checks[0]["jump_fraction"],
    }
