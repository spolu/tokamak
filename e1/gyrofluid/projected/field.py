"""Separate field, charge and fixed-map errors without assimilating observed fields."""

import numpy as np

from gyrofluid import start
from gyrofluid.flux import origin
from gyrofluid.flux.score import norm_error, rms
from gyrofluid.geometric import chart
from gyrofluid.geometric import reference as plane
from gyrofluid.node import waves
from gyrofluid.projected import reference
from gyrofluid.slope import connection, effects, ledger, resolve
from gyrofluid.slope.effects import projection
from gyrofluid.spatial.score import ratio


def quantities(geo, n, phi):
    p = phi[:2]
    lower = origin.trace(p[:, :1], 2, -1)
    top = origin.trace(p[:, -1:], 2, 1)
    q = ledger.harmonic(p) * start.T0
    vel = resolve.flow(geo, phi)
    common, _ = effects.action(geo[:2], n[:2], p)
    _, drive = connection.local(geo, n, phi)
    rates = (
        reference.transport(geo[:2], n[:2], p).sum(axis=(-2, -1)).swapaxes(0, 1) * start.CS * 1e-6
    )
    np.testing.assert_allclose(rates[0, :, 0], common * start.CS * 1e-6, rtol=1.0e-10, atol=2.0e-12)
    odd = resolve.action(vel, ledger.harmonic(n[:2] @ reference.BASIS.T / 8))
    np.testing.assert_allclose(rates[..., reference.ODD], odd, rtol=1.0e-10, atol=2.0e-12)
    return {
        "potential_V": q,
        "potential_z0_V": q[:, 0],
        "potential_other_V": q[:, 1:],
        "lower_V": ledger.harmonic(lower) * start.T0,
        "upper_V": ledger.harmonic(top) * start.T0,
        "y_jump_V": ledger.harmonic(connection.jumps(p)) * start.T0,
        "radial_jump_V": ledger.harmonic(
            origin.trace(p[1:, :1], 0, -1) - origin.trace(p[:1, :1], 0, 1)
        )
        * start.T0,
        "mean_velocity": vel,
        "drive_us": drive * start.CS * 1.0e-6,
        "common_mean_us": common * start.CS * 1.0e-6,
        "common_x_us": rates[0, :, 1],
        "opposite_xy_us": rates[1, :, 4],
        "common_y_us": rates[0, :, 2],
    }


def measured(g, packet):
    geo = chart.nodal(g)
    ne, ni, phi = packet[[0, 1, 8]].swapaxes(2, 3) @ reference.BASIS
    rho = ni - ne
    raw = plane.real_corners(geo[..., 0], chart.polarization(g), rho, free_ends=True)
    result = {"native": quantities(geo, ne, phi)}
    for arm in ("N", "P"):
        fixed = reference.corners(raw, arm) @ plane.HATS
        # First two rings suffice for trace metrics. No derivative across a
        # radial cell boundary enters these quantities.
        upper = connection.remapped(phi, arm)
        result[arm] = quantities(geo, ne, fixed)
        result[arm + "_upper"] = quantities(geo, ne, upper)
    return result, rho


def inputs(tag, geo, n, ion, phi, target, tables):
    fixed, rho = target
    arm = tag["scheme"]
    model = quantities(geo, n, phi)
    for label, actual in [
        ("model", model),
        ("native_charge", fixed[arm]),
        ("native_upper", fixed[arm + "_upper"]),
    ]:
        for k, a in actual.items():
            b = fixed["native"][k]
            c, h, angle = waves.alignment(a, b)
            tables["fields"].append(
                tag
                | {
                    "source": label,
                    "quantity": k,
                    "rms": rms(a),
                    "native_rms": rms(b),
                    "rel": norm_error(a, b),
                    "cosine": c,
                    "coherence": h,
                    "phase_deg": angle,
                    "lower_share": ratio(np.linalg.norm(a[:, 0]) ** 2, np.linalg.norm(a) ** 2)
                    if k in ("drive_us", "potential_V", "y_jump_V")
                    else None,
                }
            )
    for key in ("potential_V", "lower_V", "upper_V", "y_jump_V", "radial_jump_V", "mean_velocity"):
        actual = model[key]
        base = fixed[arm][key]
        ref = fixed["native"][key]
        total = actual - ref
        source = actual - base
        operator = base - ref
        np.testing.assert_allclose(total, source + operator, atol=2.0e-15)
        line = tag | {"quantity": key, "rel": norm_error(actual, ref)}
        for k, v in [("charge", source), ("operator", operator)]:
            p = projection(total, v)
            line[k + "_size"] = ratio(rms(v), rms(ref))
            line[k + "_projection"] = p.real if p is not None else None
        tables["split"].append(line)
    for selection, idx in [("pair", slice(2)), ("other", slice(2, None)), ("domain", slice(None))]:
        a = ledger.harmonic((ion - n)[idx])
        b = ledger.harmonic(rho[idx])
        c, h, angle = waves.alignment(a, b)
        tables["charge"].append(
            tag
            | {
                "region": selection,
                "rms": rms(a),
                "native_rms": rms(b),
                "cosine": c,
                "phase_deg": angle,
                "rel": norm_error(a, b),
            }
        )
