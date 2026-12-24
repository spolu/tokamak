"""Post-hoc XXL loss diagnostics. No optimization, masking of grids or forecast feedback."""

import numpy as np
from e0 import floor, moment9
from e0.physics import EV, MASS

from forecast import data
from freerun import radial
from grid_path import correction

SITES = (5, 12, 26)
ENDS = (1, 4, 8, 16, 32, 64, 100)
AMPLITUDES = (0.0, 0.5, 0.75, 1.0, 1.25)
THRESHOLDS = (1, 10, 100)
SIGNALS = ("ne", "ni", "phi")
VIOLATIONS = ("ne", "ni", "Tpar_e", "Tpar_i", "Tperp_e", "Tperp_i")


def covariance(n, velocity, weight):
    """Signed turbulent particle flux; neither density nor reference flux is a divisor."""
    return floor.average(floor.centered(n, weight) * floor.centered(velocity, weight), weight)


def training_flux_scale(references):
    """One fixed magnitude per site from the earlier train220 reference windows."""
    values = []
    for r in references:
        if (
            tuple(r["ix"]) != SITES
            or r["moment9"].shape != (200, 9, 3, 24)
            or r["exb_x"].shape != (200, 3, 24)
            or r["weight"].shape != (3, 24)
            or not np.all(r["weight"] > 0)
            or not np.allclose(r["weight"].sum(1), 1)
        ):
            raise ValueError("Bad train220 reference")
        n = r["moment9"][:100, 0].astype(float)
        values.append(covariance(n, r["exb_x"][:100], r["weight"]))
    scale = np.median(np.abs(values), axis=0)
    if len(values) != 220 or scale.shape != (3,) or not np.all((scale > 0) & np.isfinite(scale)):
        raise ValueError("Need 220 training scales")
    return scale


def statistics(plane, end):
    if not 1 <= end <= len(plane.fields):
        raise ValueError("Invalid prefix")
    fields, v, w = plane.fields[:end], plane.exb[:end], plane.weight
    n = fields[:, 0]
    power = np.asarray(
        [floor.average(floor.centered(a, w) ** 2, w) for a in (n, fields[:, 1], fields[:, 8], v)]
    )
    if not np.all(np.isfinite(power)) or np.any(power <= 0):
        raise ValueError("Undefined power: no log offset or partial mean")
    flux = covariance(n, v, w)
    return power, flux, flux / np.sqrt(power[0] * power[3])


def statistical_losses(p, f, q, g, scale):
    """Nine log-variance residuals and three signed covariance residuals. All required."""
    p, f, q, g, scale = (np.asarray(x, dtype=float) for x in (p, f, q, g, scale))
    if (
        p.shape != q.shape
        or p.shape != (3, 3)
        or not all(x.shape == (3,) for x in (f, g, scale))
        or not all(np.isfinite(x).all() for x in (p, f, q, g, scale))
        or not all((x > 0).all() for x in (p, q, scale))
    ):
        raise ValueError("Invalid support, scale or power")
    log_power = np.log(p) - np.log(q)
    signed = (f - g) / scale
    return {
        "power": float(np.square(log_power).mean()),
        "flux": float(np.square(signed).mean()),
        "log_power": log_power.tolist(),
        "signed": signed.tolist(),
    }


def bands(plane, end):
    """One-sided binormal variance in native modes 1–3 and 4–12; not E3 energy."""
    values = np.stack((plane.fields[:end, 0], plane.exb[:end]), axis=1)
    # Use the same unweighted periodic grid at each time. Exclude the zero mode.
    coef = np.fft.rfft(values, axis=-1, norm="forward")
    energy = np.abs(coef[..., 1:]) ** 2
    energy[..., :-1] *= 2
    return np.stack((energy[..., :3].sum(-1), energy[..., 3:].sum(-1))).mean(axis=1)


def prefix(plane, target, end):
    p, f, rho = statistics(plane, end)
    q, g, ref_rho = statistics(target, end)
    return (
        p,
        f,
        q,
        g,
        {
            "vr_power_ratio": (p[3] / q[3]).tolist(),
            "rho": rho.tolist(),
            "ref_rho": ref_rho.tolist(),
            "flux_values": f.tolist(),
            "ref_flux": g.tolist(),
            "band_ratios": (bands(plane, end) / bands(target, end)).tolist(),
        },
    )


def primitives(scores):
    """Use stored variances, not their square roots. Blocked sites need native fields."""
    if scores["power"] is None:
        raise ValueError("Recompute from the archived moment and potential fields")
    power = np.array(
        [
            [scores["power"][site][name + "_rms"] for site in ("edge", "separatrix", "SOL")]
            for name in SIGNALS
        ]
    )
    flux = np.array([scores["flux"][i - 1] for i in SITES], dtype=float)
    return power, flux


def native(plane):
    power, flux, _ = statistics(plane, 100)
    return power[:3], flux


def instantaneous(plane, target, scale):
    """Same proxies on individual y rings. No time centering across unrelated resets."""

    def rings(a):
        x = np.stack((a.fields[:, 0], a.fields[:, 1], a.fields[:, 8], a.exb), axis=1)
        center = x - (x * a.weight).sum(axis=-1, keepdims=True)
        power = (center[:, :3] ** 2 * a.weight).sum(axis=-1)
        flux = (center[:, 0] * center[:, 3] * a.weight).sum(axis=-1)
        return power, flux

    p, f = rings(plane)
    q, g = rings(target)
    if not (np.all(p > 0) and np.all(q > 0)):
        raise ValueError("Undefined instantaneous power")
    return {
        "power": float(np.square(np.log(p) - np.log(q)).mean()),
        "flux": float(np.square((f - g) / scale).mean()),
    }


def severity(x, flags):
    """Nonpositive temperature magnitudes in eV only where density is positive."""
    result = []
    for field in range(2, 6):
        bad = flags[:, field]
        species = field % 2
        n = x[:, species][bad]
        if (n <= 0).any():
            raise ValueError("Temperature is not defined at nonpositive density")
        factor = MASS[("elc", "ion")[species]] / EV
        m2 = x[:, field + 2][bad]
        # Use the same determinant as the sign test. These eV values are descriptive only.
        if field < 4:
            m1 = x[:, species + 2][bad]
            magnitude = factor * (m1**2 - n * m2) / n**2
        else:
            magnitude = -factor * m2 / (2 * n)
        if not np.isfinite(magnitude).all() or (magnitude < 0).any():
            raise ValueError("Inconsistent temperature sign")
        result.append(magnitude)
    return result


def amplitude_test(x):
    """Change electron fluctuations about each instantaneous binormal mean, offline only."""
    x = np.asarray(x, dtype=float)
    n, m, p, q = (x[:, k] for k in (0, 2, 4, 6))
    means = [a.mean(axis=2, keepdims=True) for a in (n, m, p, q)]
    result = []
    for factor in AMPLITUDES:
        if factor == 1:
            a, b, c, d = n, m, p, q
        else:
            a, b, c, d = (mu + factor * (v - mu) for v, mu in zip((n, m, p, q), means, strict=True))
        result.append(
            [
                int(np.count_nonzero(z))
                for z in (a <= 0, (a > 0) & (a * c <= b**2), (a > 0) & (d <= 0))
            ]
        )
    return result


def outer(x, truth, std):
    """Mean level and error in the last radial cell, without dividing by local moments."""
    out = {}
    for key, col in (("ne", 0), ("M2par_e", 4), ("M2perp_e", 6)):
        y = truth[:, col, -1].astype(float) / std[col]
        err = x[:, col, -1].astype(float) / std[col] - y
        out[key] = {
            "mean": float(y.mean()),
            "bias": float(err.mean()),
            "mse": float(np.square(err).mean()),
            "first_bias": float(err[0].mean()),
            "below": int((x[:, col, -1] <= 0).sum()),
        }
    return out


def measure(x, truth, geo, std, scale):
    """Score a complete 100-step warm continuation against its own aligned reference."""
    if (
        x.shape != (100, 9, *data.GRID)
        or x.shape != truth.shape
        or not np.isfinite(x).all()
        or not np.isfinite(truth).all()
    ):
        raise ValueError("Invalid warm support")
    x, truth = np.asarray(x, dtype=float), np.asarray(truth, dtype=float)
    plane, target = (radial.midplane(v, geo, SITES) for v in (x, truth))
    flags = moment9.nonpositive(x)
    base = moment9.nonpositive(truth)
    windows = []
    sse = np.zeros(9)
    start = 0
    for end in ENDS:
        pieces = correction(x[start:end], std)
        sse += pieces
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            p, f, q, g, extra = prefix(plane, target, end)
            losses = statistical_losses(p[:3], f, q[:3], g, scale)
        windows.append({"end": end, "sse": sse.tolist(), **losses, **extra})
        start = end
    bad = flags[:, 2]
    neg = severity(x, flags)
    observed = amplitude_test(x)
    by_lead = flags.sum(axis=(2, 3, 4))
    if observed[AMPLITUDES.index(1.0)] != by_lead.sum(0)[::2].tolist():
        raise ValueError("Unchanged amplitude must reproduce observed flags")
    return {
        "prefix": windows,
        "instantaneous": instantaneous(plane, target, scale),
        "outer": outer(x, truth, std),
        "lead": by_lead.tolist(),
        "radius": flags.sum(axis=(0, 3, 4)).tolist(),
        "amplitudes": observed,
        "same_cell": (flags & base).sum(axis=(0, 2, 3, 4)).tolist(),
        "same_position": (flags & base.any(axis=0)).sum(axis=(0, 2, 3, 4)).tolist(),
        "epar_m2_nonpositive": int(np.count_nonzero(bad & (x[:, 4] <= 0))),
        "epar_negative_ev": np.asarray([(neg[0] >= t).sum() for t in THRESHOLDS]).tolist(),
        "epar_n_below_1pct": int(np.count_nonzero(bad & (x[:, 0] < 0.01 * std[0]))),
    }, neg


def tails(values, *, runs=16):
    """Pooled severity across all required cases, not a mean of quantiles."""
    if runs not in (4, 16) or len(values) != runs or any(len(row) != 4 for row in values):
        raise ValueError("Expected complete runs and four directional temperatures")
    result = []
    for group in zip(*values, strict=True):
        a = np.concatenate(group)
        result.append(
            {
                "count": int(a.size),
                "at_least": [int((a >= t).sum()) for t in THRESHOLDS],
                "quantiles": np.quantile(a, [0.5, 0.9, 0.99, 1]).tolist() if len(a) else [None] * 4,
            }
        )
    return result
