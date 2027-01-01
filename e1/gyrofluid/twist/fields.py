"""Verify every compact field and measure both traces of the signed mode at shared nodes."""

import numpy as np

from gyrofluid import inputs
from gyrofluid.geometric import chart, reference
from gyrofluid.inner import audit, dynamics
from gyrofluid.spatial import score
from gyrofluid.spatial.score import norm, ratio, require
from gyrofluid.twist.reference import corners, seam_jump, shift

VOL = (0.12 / 36) * (0.18426927174562848 / 24) * ((2 * np.pi - 1e-10) / 16) / 8


def recorded(lane):
    inputs.guard(lane.path)
    frames = len(lane.trace) - 1
    field = np.fromfile(lane.path / "fields.f64", "<f8").reshape(frames, 2, *audit.SHAPE[1:-1])
    require(np.isfinite(field).all(), "nonfinite field")
    return field


def quarter_samples(lane):
    """The worker samples before the next update; timeout is checked first."""
    inputs.guard(lane.path)
    sub = lane.req[-1]
    last = lane.it - int(lane.receipt["exit"] == 4)
    ticks = [step for step in range(sub // 4, last + 1, sub // 4) if step % sub]
    a = np.fromfile(lane.path / "quarters.f64", "<f8").reshape(len(ticks), 36, 16, 24)
    require(np.isfinite(a).all() and (a > 0).all(), "invalid intermediate density")
    out = {4 * i: d for i, d in enumerate(lane.density)}
    for step, values in zip(ticks, a.swapaxes(2, 3), strict=True):
        out[4 * step // sub] = values
    for quarter, values in out.items():
        spec = lane.modes[lane.modes["step"] == quarter * sub // 4]
        _, power, summary = dynamics.spectrum(values)
        np.testing.assert_allclose(spec["ne"], np.sqrt(power[[6, 10]]), atol=2.0e-15, rtol=3.0e-12)
        if quarter % 4 == 0:
            np.testing.assert_allclose(
                lane.trace[quarter // 4]["ne_rms"], summary["rms"], atol=2.0e-15, rtol=3.0e-12
            )
    return out


def verify(lane, g):
    jac = chart.nodal(g)[..., 0]
    metric = chart.polarization(g)
    records = []
    weight = jac[:, :, None, :] * VOL
    for frame, (q, phi) in enumerate(recorded(lane), start=1):
        # Direct assembly on the worker's actual charge, not the opposite-sign trial.
        free = reference.real_corners(jac, metric, q, free_ends=True)
        expected = corners(free, lane.req[3]) @ reference.HATS
        np.testing.assert_allclose(phi, expected, rtol=5.0e-11, atol=3.0e-11)
        np.testing.assert_array_equal(phi[0], lane.phi[frame])
        edge = lane.edge[frame]
        np.testing.assert_array_equal(q[0], edge[1, ..., 0] - edge[0, ..., 0])
        cut = lane.cuts[frame]
        np.testing.assert_allclose(
            q[:, 8].mean(-1), cut[..., 4] - cut[..., 0], rtol=5.0e-14, atol=3.0e-15
        )
        np.testing.assert_allclose(
            phi[:, 7:10].mean(-1).swapaxes(1, 2), cut[..., 8:], rtol=3.0e-15, atol=1.0e-14
        )
        t = lane.trace[frame]
        charge = np.sum(weight * q)
        energy = 0.5 * np.sum(weight * q * phi)
        np.testing.assert_allclose(energy, t["field"], rtol=1.0e-11, atol=2.0e-13)
        np.testing.assert_allclose(
            charge, t["number_i"] - t["number_e"], rtol=1.0e-11, atol=1.0e-12
        )
        err = phi - expected
        records.append(
            dynamics.label(lane.req)
            | {
                "frame": frame,
                "time_us": t["time_s"] * 1.0e6,
                "max_error_V": 100 * abs(err).max(),
                "relative_l2": ratio(np.linalg.norm(err), np.linalg.norm(expected)),
                "charge_error": abs(charge - (t["number_i"] - t["number_e"])),
                "energy_error": abs(energy - t["field"]),
            }
        )
    return records


def harmonic(delta, k):
    """Linear interpolation symbol, not a pure phase: use floor also for negative shifts."""
    angle = 2j * np.pi * k / 24
    a = np.floor(delta)
    f = delta - a
    return np.exp(angle * a) * (1 - f + f * np.exp(angle))


def traces(values, k):
    """Two adjacent radial cells give two traces on each of 11 shared nodes per end."""
    ends = np.stack([values[:12, 0, :, :2], values[:12, -1, :, 4:6]])
    return score.mode(ends.reshape(24, 24, 2), k).reshape(2, 12, 2)


def measures(raw, actual, k, arm):
    # Use the free nodal solution for the jump prediction. Both traces agree here.
    base = traces(raw, k)
    both = traces(actual, k)
    a, b = base[:, 1:, 0], base[:, :-1, 1]
    scale = norm(a)
    predicted = np.zeros_like(a)
    if arm in ("C", "T", "R"):
        lower = arm != "R"
        sign = 1 if lower else -1
        radius = np.arange(1, 12)
        delta = harmonic(sign * shift(radius - 0.5), k) - harmonic(sign * shift(radius + 0.5), k)
        predicted[0 if lower else 1] = a[1 if lower else 0] * delta
    # Subtract at shared points before the FFT. Near continuity, the error
    # of the opposite order scales with the inputs, not with their difference.
    measured = np.stack([score.mode(seam_jump(actual, upper), k) for upper in (False, True)])
    discrepancy = abs(both[:, :-1, 1] - both[:, 1:, 0] - measured)
    values = np.stack([actual[:12, 0, :, :2], actual[:12, -1, :, 4:6]])
    size = abs(values[:, :-1, :, 1]).max(-1) + abs(values[:, 1:, :, 0]).max(-1)
    require((discrepancy <= 64 * np.finfo(float).eps * size).all(), "jump FFT disagreement")
    change = both - base
    out = {
        "free_V": 100 * scale,
        "free_jump_V": 100 * norm(a - b),
        "fft_order_error_V": 100 * discrepancy.max(),
        "jump_prediction_error_V": 100 * norm(measured - predicted),
    }
    for end, side in enumerate(("lower", "upper")):
        diff = np.stack([change[end, 1:, 0], change[end, :-1, 1]])
        jump = norm(measured[end])
        out.update(
            {
                side + "_free_V": 100 * norm(a[end]),
                side + "_change_V": 100 * norm(diff),
                side + "_jump_V": 100 * jump,
                side + "_jump_rel": ratio(jump, scale),
                side + "_change_rel": ratio(norm(diff), scale),
            }
        )
    return out


def signed(plus, minus, k, g):
    jac = chart.nodal(g)[..., 0]
    metric = chart.polarization(g)
    arm = plus.req[3]
    require(arm == minus.req[3] and plus.times == minus.times, "mixed connection")
    result = {}
    for i, (p, m) in enumerate(zip(recorded(plus), recorded(minus), strict=False), start=1):
        charge, phi = (p - m) * 0.5
        # Subtract before extrapolating or solving to minimize cancellation on weak probes.
        free = reference.real_corners(jac, metric, charge, free_ends=True)
        expected = corners(free, arm)
        actual = phi @ np.linalg.inv(reference.HATS)
        err = norm(traces(actual - expected, k))
        row = measures(free, actual, k, arm)
        row["trace_error_V"] = 100 * err
        row["relative_trace_error"] = ratio(100 * err, row["free_V"])
        result[i] = row
    return result
