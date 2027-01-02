"""Clean signed k4 controls, kept separate from measured k11 growth."""

import re

import numpy as np

from gyrofluid.buffer import probes
from gyrofluid.geometric import chart
from gyrofluid.geometric import reference as plane
from gyrofluid.inner import dynamics
from gyrofluid.projected import reference, run
from gyrofluid.spatial.score import norm, ratio, require
from gyrofluid.twist import compare, fields


def verify(lane, g, *, field_map=None):
    """The common audit verifies frame zero. Reconstruct every later compact field."""
    (work,) = re.findall(r"^PROBE_WORK (\S+)$", (lane.path / "run.log").read_text(), re.MULTILINE)
    require(0 <= float(work) < 1e-9, "probe work mismatch")
    jac = chart.nodal(g)[..., 0]
    metric = chart.polarization(g)
    w = jac[:, :, None, :] * fields.VOL
    err = 0.0
    for i, (rho, phi) in enumerate(fields.recorded(lane), 1):
        raw = plane.real_corners(jac, metric, rho, free_ends=True)
        scheme = lane.req[3] if field_map is None else field_map
        expected = reference.corners(raw, scheme) @ plane.HATS
        np.testing.assert_allclose(phi, expected, rtol=5.0e-11, atol=3.0e-11)
        np.testing.assert_array_equal(phi[0], lane.phi[i])
        edge = lane.edge[i]
        np.testing.assert_array_equal(rho[0], edge[1, ..., 0] - edge[0, ..., 0])
        cut = lane.cuts[i]
        row = lane.trace[i]
        np.testing.assert_allclose(
            rho[:, 8].mean(-1), cut[..., 4] - cut[..., 0], rtol=5.0e-14, atol=3.0e-15
        )
        np.testing.assert_allclose(
            phi[:, 7:10].mean(-1).swapaxes(1, 2), cut[..., 8:], rtol=3.0e-15, atol=1.0e-14
        )
        np.testing.assert_allclose(
            0.5 * np.sum(w * rho * phi), row["field"], rtol=1.0e-11, atol=2.0e-13
        )
        np.testing.assert_allclose(
            np.sum(w * rho), row["number_i"] - row["number_e"], rtol=1.0e-11, atol=1.0e-12
        )
        err = max(err, 100 * abs(expected - phi).max())
    return dynamics.label(lane.req) | {
        "work": float(work),
        "nonorigin_fields": len(lane.trace) - 1,
        "max_error_V": err if len(lane.trace) > 1 else None,
    }


def sample(lanes, arm, factor, sub, frame):
    trio = tuple(lanes[k] for k in compare.keys(run.COLD[0], arm, 4, factor, sub))
    require(all(t.times == trio[0].times for t in trio), "unpaired probes")
    _, seed = compare.response(trio, 0, 4)
    expected = 1.0e-10 / factor * np.sqrt(11 / 36)
    require(compare.resolved(seed) and abs(seed["amp"] / expected - 1) < 1.0e-5, "k4 start")
    u, r = compare.response(trio, frame, 4)
    clean = u is not None and compare.resolved(r) and all(t.active[frame] for t in trio)
    return u, {
        "scheme": arm,
        "sub": sub,
        "factor": factor,
        "frame": frame,
        "time_us": trio[0].times[frame] * 1e6,
        "start_rms": seed["amp"],
        "available": r["available"],
        "eligible": int(clean),
        "plus_clean": r["plus_clean"],
        "minus_clean": r["minus_clean"],
        "cold_clean": r["cold_clean"],
        "rms": r.get("amp"),
        "gain": ratio(r.get("amp"), seed["amp"]) if u is not None else None,
        "even_odd": r.get("even_ratio"),
        "share": r.get("share"),
        "peak_x": r.get("x_peak"),
        "peak_z": r.get("z_peak"),
        "z0_share": r.get("z0"),
        "z15_share": r.get("z15"),
        "cold_amp": r.get("cold_amp"),
    }


def relative(current, other):
    u, a = current
    v, b = other
    if u is None or v is None:
        return None, None
    return ratio(a["gain"], b["gain"]), probes.overlap(u, v)[0]


def judge(rows):
    require(
        len(rows) == 6 and len({(r["scheme"], r["factor"], r["sub"]) for r in rows}) == 6,
        "k4 coverage",
    )
    checks = {}
    for arm in run.ARMS:
        checks[arm + "_sensitivity"] = int(
            all(
                r["eligible"]
                and r["primary_ratio"] is not None
                and abs(r["primary_ratio"] - 1) <= 0.1
                and r["primary_cos"] is not None
                and r["primary_cos"] >= 0.99
                for r in rows
                if r["scheme"] == arm
            )
        )
    n = [r for r in rows if r["scheme"] == "N"]
    checks["replicated"] = int(
        all(
            r["old_eligible"]
            and r["eligible"]
            and r["old_ratio"] is not None
            and abs(r["old_ratio"] - 1) <= 0.01
            and r["old_cos"] is not None
            and r["old_cos"] >= 0.999
            for r in n
        )
    )
    ratios = [r["p_over_n"] for r in n]
    return checks | {"class": compare.classify(ratios, all(checks.values()))}


def measure(lanes, previous, tables):
    for frame in (1, 2):
        current = {
            (arm, f, t): sample(lanes, arm, f, t, frame)
            for arm in run.ARMS
            for f, t in probes.SETTINGS
        }
        group = []
        for f, sub in probes.SETTINGS:
            old = sample(previous, "N", f, sub, frame)
            n = current["N", f, sub]
            p = current["P", f, sub]
            for v, r in (n, p):
                r["p_over_n"] = relative(p, n)[0]
                r["old_eligible"] = old[1]["eligible"]
                for name, other in [
                    ("old", old),
                    ("primary", current[r["scheme"], 1, 1000]),
                    ("n", n),
                ]:
                    r[name + "_ratio"], r[name + "_cos"] = relative((v, r), other)
                group.append(r)
        tables["probes"].extend(group)
        tables["guard"].append({"frame": frame} | judge(group))
    for arm in run.ARMS:
        for factor, sub in probes.SETTINGS:
            plus, minus, cold = [lanes[k] for k in compare.keys(run.COLD[0], arm, 4, factor, sub)]
            a, b, c = map(fields.quarter_samples, (plus, minus, cold))
            ticks = sorted(set(a) & set(b) & set(c))
            for tick in ticks:
                wave, _, _ = dynamics.spectrum((a[tick] - b[tick]) / 2)
                amp = norm(wave[:, 3])
                ref = plus.times[tick // 4]
                if tick % 4:
                    ref += (plus.times[tick // 4 + 1] - ref) * (tick % 4) / 4
                tables["quarters"].append(
                    {
                        "scheme": arm,
                        "sub": sub,
                        "factor": factor,
                        "tick": tick,
                        "time_us": 1e6 * ref,
                        "rms": amp,
                        "cold_rms": norm(dynamics.spectrum(c[tick])[0][:, 3]),
                    }
                )
