"""Independent checks of the split mean-flow stencil and static endpoint diagnostics."""

import re

import numpy as np

from gyrofluid import inputs, start
from gyrofluid.drift import operator, run
from gyrofluid.flux import budget, pair, score
from gyrofluid.geometric import chart
from gyrofluid.inner import audit, dynamics
from gyrofluid.node import waves
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import ratio, require

FLOW = (11, 2, 16, 24, 4)


def check(lane, g, packet, bins):
    path = lane.path
    inputs.guard(path)
    code = lane.receipt["exit"]
    (record,) = re.findall(
        r"^FLOW (\d+) (\S+) (\S+)$", (path / "run.log").read_text(), re.MULTILINE
    )
    calls = int(record[0])
    work, split = map(float, record[1:])
    require(
        calls == lane.it * 3 + (lane.stop["stage"] if code == 3 else 0), "missing RHS evaluation"
    )
    require(0 <= work < 1.0e-9 and 0 <= split <= 1.0e-10, "work or split mismatch")
    arm = lane.req[3]
    parts = np.fromfile(path / "flow.f64", "<f8").reshape(FLOW)
    cells = np.fromfile(path / "budget.f64", "<f8").reshape(budget.SHAPE)
    used = (10 * lane.it + lane.req[-1] - 1) // lane.req[-1]
    require(np.isfinite(parts).all() and not parts[used + 1 :].any(), "unexpected drift bins")
    a, b, _ = run.SCALES[arm]
    require(
        (a or not parts[..., :2].any()) and (b or not parts[..., 2:].any()), "unexpected transport"
    )
    cell_error = abs(parts.sum(-1) - cells[..., 25]).max()
    require(cell_error < 1.0e-10, "incomplete mean budget")
    components = np.fft.rfft(parts, axis=3, norm="forward")[:, :, :, 11] * np.sqrt(2)
    np.testing.assert_allclose(components.sum(-1), bins[..., 25], rtol=0, atol=2.0e-11)
    phi = np.fromfile(path / "origin.f64", "<f8").reshape(36, 16, 24, 8)
    direct = operator.scaled_origin(g, packet, phi, arm)
    error = 0.0
    for (x, group, label), arr in direct.items():
        if label != "delta":
            recorded = cells[0, x, :, :, budget.LABELS.index((group, label))]
            error = max(error, np.max(abs(recorded - arr)))
    require(error < 1.0e-10, "initial physical flux mismatch")
    require(not cells[..., [8 * k + j for k in range(6) for j in (6, 7)]].any(), "product change")
    v = operator.velocity(chart.nodal(g)[:2], phi[:2])
    symbol = operator.coefficients(v, packet[0, :2, ..., 0], arm)
    diff = abs(symbol - components[0]).max()
    require(diff < 2.0e-11, "initial symbol mismatch")
    stats = {
        "rhs_calls": calls,
        "work_balance": work,
        "split_scaled": split,
        "split_abs": cell_error,
        "initial_flux_error": error,
        "initial_symbol_error": diff,
    }
    return components, stats


def charges(tag, start_wave, final, target, bins, split):
    """Use exactly one copy of the mean electric term in any sum."""
    both = np.concatenate((bins[1:], split[1:]), axis=-1).sum(0)
    target = pair.split(target)
    c, d = pair.split(both)
    denom = np.vdot(final, final).real
    end_c, end_d = pair.split(final)
    power = np.vdot(end_c, end_c).real
    seed_c = pair.split(start_wave)[0]
    seed = np.vdot(end_d, seed_c).real / denom
    bias = (end_d.conj() @ c).real / denom
    np.testing.assert_allclose(
        [bias[:50].sum() + seed, bias[50] + seed], budget.fraction(final) - 0.5, atol=2.0e-8
    )
    np.testing.assert_allclose(c[:, 51:].sum(-1), c[:, 25], atol=1.0e-11)
    np.testing.assert_allclose(d[:, 51:].sum(-1), d[:, 25], atol=1.0e-11)
    hc = budget.project(target[0], c)
    hd = budget.project(target[1], d)
    fc = end_c.conj() @ c / power
    for i in range(55):
        label = (
            budget.label(i)
            if i < 51
            else {"term": i, "group": "mean_split", "component": operator.NAMES[i - 51]}
        )
        yield (
            tag
            | label
            | {
                "c_re": hc[i].real,
                "c_im": hc[i].imag,
                "d_re": hd[i].real,
                "d_im": hd[i].imag,
                "fluid_c_re": fc[i].real,
                "fluid_c_im": fc[i].imag,
                "common_bias": bias[i],
                "seed_bias": seed if i == 50 else None,
            }
        )


def history(tag, start_wave, final, refs, bins, times, sub):
    value = start_wave.copy()
    for j in range(11):
        if j:
            value += bins[j, :, :, -1]
        c, d = pair.split(value)
        q, h, angle = waves.alignment(c, d)
        row = tag | {
            "tenth": j,
            "time_us": audit.seconds(times, j * sub // 10, sub) * 1.0e6,
            "q": q,
            "cd_coherence": h,
            "cd_deg": angle,
            "x0_pair": budget.fraction(value),
            "c_rms": score.rms(c),
            "d_rms": score.rms(d),
            "kinetic_q": None,
            "kinetic_x0_pair": None,
        }
        if j in (0, 10):
            k = refs[j // 10]
            row.update(
                kinetic_q=waves.alignment(*pair.split(k))[0], kinetic_x0_pair=budget.fraction(k)
            )
        yield row
    np.testing.assert_allclose(value, final, atol=1.0e-10, rtol=1.0e-6)


def static(tag, geometry, phi, density, native):
    """Apply unmodified mean binormal advection to both saved states and their crosses."""
    n = native[0, :2].swapaxes(1, 2) @ cases._basis()
    p = native[8, :2].swapaxes(1, 2) @ cases._basis()
    v = operator.velocity(geometry, phi)
    w = operator.velocity(geometry, p)
    rates = {
        label: pair.split(operator.coefficients(u, y)) * start.CS * 1.0e-6
        for label, u, y in [
            ("fluid", v, density),
            ("swap_velocity", w, density),
            ("swap_density", v, n),
            ("kinetic", w, n),
        ]
    }
    target = rates["kinetic"].sum(-1)
    for arm, action in rates.items():
        for k, channel in enumerate(("c", "d")):
            rate = action[k].sum(-1)
            key = tag | {"state": arm, "channel": channel}
            c, h, deg = waves.alignment(rate, target[k])
            even = action[k, :, ::2].sum(-1)
            odd = action[k, :, 1::2].sum(-1)
            diff = action[k, :, 2:].sum(-1)
            yield key | {
                "action_rms_us": score.rms(rate),
                "target_rms_us": score.rms(target[k]),
                "rel_l2": score.norm_error(rate, target[k]),
                "cosine": c,
                "coherence": h,
                "phase_deg": deg,
                "even_rms_us": score.rms(even),
                "odd_rms_us": score.rms(odd),
                "difference_rms_us": score.rms(diff),
                "odd_to_even": ratio(score.rms(odd), score.rms(even)),
                "even_error": score.norm_error(even, rates["kinetic"][k, :, ::2].sum(-1)),
                "odd_error": score.norm_error(odd, rates["kinetic"][k, :, 1::2].sum(-1)),
            }


def snapshots(lane, g, packet, snaps, tables):
    inputs.guard(lane.path)
    geo = chart.nodal(g)[:2]
    for i, r in enumerate(lane.trace):
        frame = 4 + i
        tag = dynamics.label(lane.req) | {
            "frame": frame,
            "time_us": r["time_s"] * 1.0e6,
            "full": int(lane.full[i]),
        }
        name = "potential" if i else "origin"
        phi = np.fromfile(lane.path / (name + ".f64"), "<f8").reshape(36, 16, 24, 8)[:2]
        data = np.fromfile(lane.path / "final.f64", "<f8").reshape(audit.SHAPE) if i else packet
        n = data[0, :2, ..., 0]
        native = snaps[frame][1]
        tables["stencil"].extend(static(tag, geo, phi, n, native))
        v = operator.velocity(geo, phi)
        w = operator.velocity(geo, native[8, :2].swapaxes(1, 2) @ cases._basis())
        for x, m, k in [
            ("x0", v[0], w[0]),
            ("x1", v[1], w[1]),
            ("shared", v.mean(0), w.mean(0)),
            ("difference", (v[0] - v[1]) / 2, (w[0] - w[1]) / 2),
            ("both", v, w),
        ]:
            tables["velocity"].append(
                tag
                | {
                    "part": x,
                    "model_rms": score.rms(m),
                    "kinetic_rms": score.rms(k),
                    "model_mean": m.mean(),
                    "kinetic_mean": k.mean(),
                    "rel_l2": score.norm_error(m, k),
                    "cosine": waves.alignment(m, k)[0],
                }
            )
