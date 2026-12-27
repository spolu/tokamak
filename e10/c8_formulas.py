"""E10: fixed stencils, gate controls and native-field approximations for B2.H11."""

import numpy as np

from . import c8_heads as hd
from . import c8_kinetic as kn
from . import probe
from .c8 import require

# Each learned-coordinate term has shape [patches, head width]. V uses no vocabulary
# of physical labels; in particular a time difference of V is not a density derivative.
LATENT = {
    "lag1": (0,),
    "lag2": (0, 1),
    "lag7": tuple(range(7)),
    "isolated1": (7,),
    "isolated7": tuple(range(7, 14)),
    "lag1_drift": (0, 14),
    "lag1_wrong": (0, 15),
}
DENSITY = {
    "increment": (0,),
    "two": (0, 1),
    "seven": tuple(range(7)),
    "drift": (7,),
    "defect": (11,),
    "one_drift": (0, 7, 8),
    "one_wrong": (0, 9, 10),
    "seven_drift": (*range(7), 7, 8),
    "seven_wrong": (*range(7), 9, 10),
}
# Uncentered local inputs: patch now, seven consecutive increments, two drift patches
# and two wrong-orientation patches. Column zero of the matrix is a constant.
NOW, FIRST, OLDER, EXB, WRONG = np.split(np.arange(1, 833), (72, 144, 576, 704))
RAW = {
    "patch": NOW,
    "delta1": FIRST,
    "delta7": np.r_[FIRST, OLDER],
    "advection": EXB[:64],
    "delta1_drift": np.r_[FIRST, EXB],
    "delta1_wrong": np.r_[FIRST, WRONG],
    "delta7_drift": np.r_[FIRST, OLDER, EXB],
    "delta7_wrong": np.r_[FIRST, OLDER, WRONG],
}
GATES = (
    "term1",
    "two_tokens",
    "local_gain",
    "local_gain_fixed_mix",
    "fixed_gain_local_mix",
    "shifted",
)
RULES = ("self", "half", "mean", *LATENT, *GATES, *RAW)


def gradients(x, dx, dy):
    """Apply to trailing spatial axes, no radial wrap. Periodic binormal direction."""
    return np.gradient(x, dx, axis=-3), (np.roll(x, -1, axis=-2) - np.roll(x, 1, axis=-2)) / (
        2 * dy
    )


def drift_terms(geo, phi):
    px, py = gradients(phi, geo.dx, geo.dy)
    beta = probe.DT * geo.factor
    # Coefficients of f_x, f_y in −Δt v_E·∇f or the same-axis control.
    return np.stack((beta * py, -beta * px)), np.stack((beta * px, beta * py))


def advect(f, vector, dx, dy):
    fx, fy = gradients(f, dx, dy)
    return fx * vector[0] + fy * vector[1]


def learned_advection(values, vector, geo):
    v = values.T.reshape(-1, *hd.GRID)
    beta = kn.patch(vector).reshape(hd.PATCHES, 2, 8).mean(2).T.reshape(2, *hd.GRID)
    return advect(v, beta, 2 * geo.dx, 2 * geo.dy).reshape(v.shape[0], -1).T


def inputs(replay, history, potential, geo):
    """Only observed frames. history standardized; potential in volts, newest two in time order."""
    z = history.astype(np.float64)
    increments = (z[1:] - z[:-1])[::-1]
    vectors = [drift_terms(geo, phi.astype(np.float64)) for phi in potential[::-1]]
    drifts = [
        advect(z[-i - 1, :8], vectors[i][mode], geo.dx, geo.dy)
        for mode in range(2)
        for i in range(2)
    ]
    raw = np.column_stack(
        (
            np.ones(hd.PATCHES),
            kn.patch(z[-1]),
            kn.patch(increments.reshape(-1, *z.shape[2:])),
            *(kn.patch(a) for a in drifts),
        )
    )
    require(raw.shape == (hd.PATCHES, 833), "Bad patch matrix")
    terms = [
        *replay.lagged,
        *replay.isolated,
        *(learned_advection(replay.current, v, geo) for v in vectors[0]),
    ]
    density = np.stack(
        [*increments[:, 0], *(a[0] for a in drifts), increments[0, 0] - drifts[1][0]]
    )
    return np.stack(terms), density, raw


def product(terms, target, projection=None):
    t = np.concatenate((terms, target[None]))
    if projection is not None:
        t = t @ projection.T
    x = t.reshape(len(t), -1)
    return x @ x.T


def sufficient(replay, features, projection, self_prediction):
    latent, density, raw = features
    x = np.column_stack((raw, replay.message))
    correction = replay.forecast[0] - self_prediction[0]
    return {
        "latent": product(latent, replay.message, projection),
        "density": product(density, correction),
        "raw": x.T @ x,
        "weights": replay.attention.mean(1),
    }


def scalar_fits(gram, indexes):
    result = {}
    for key, ids in indexes.items():
        a, b = gram[np.ix_(ids, ids)], gram[list(ids), -1]
        sd = np.sqrt(np.diag(a))
        require((sd > 0).all(), "Null design")
        result[key] = np.linalg.solve(a / sd[:, None] / sd[None, :], b / sd) / sd
    return result


def affine(gram, ids, output=32):
    """Scale each predictor by its centered RMS; do not penalize the intercept."""
    jj = np.r_[0, ids]
    a = gram[np.ix_(jj, jj)]
    b = gram[jj, -output:]
    variance = np.diag(a)[1:] - a[0, 1:] ** 2 / a[0, 0]
    require((variance > 0).all(), "Constant input")
    a[1:, 1:] += kn.RIDGE * np.diag(variance)
    return np.linalg.solve(a, b)


def fit(stats):
    avg = stats["weights"] / stats["weights"].sum()
    return {
        **scalar_fits(stats["latent"], LATENT),
        **scalar_fits(stats["density"], DENSITY),
        **{name: affine(stats["raw"], ids) for name, ids in RAW.items()},
        "mean": avg,
    }


def gates(weights, average, lagged):
    """Vary the weight on history independently of how the past values are mixed."""
    past = weights[1:]
    gain = past.sum(0)
    require((gain > 0).all() and (weights[:2].sum(0) > 0).all(), "Degenerate attention")
    conditional = past / gain
    shifted = np.roll(past.reshape(7, *hd.GRID), hd.GRID[1] // 2, axis=2).reshape(past.shape)
    first = lagged[0]
    return {
        "term1": past[0, :, None] * first,
        "two_tokens": (past[0] / weights[:2].sum(0))[:, None] * first,
        "local_gain": gain[:, None] * first,
        "local_gain_fixed_mix": gain[:, None]
        * np.einsum("t,tij->ij", average[1:] / average[1:].sum(), lagged),
        "fixed_gain_local_mix": average[1:].sum() * np.einsum("ti,tij->ij", conditional, lagged),
        "shifted": np.einsum("ti,tij->ij", shifted, lagged),
    }


def replacements(replay, features, params):
    latent, _, raw = features
    out = {
        "self": np.zeros_like(replay.message),
        "half": 0.5 * replay.lagged[0],
        "mean": np.einsum("t,tij->ij", params["mean"][1:], replay.lagged),
    }
    for name, idx in LATENT.items():
        out[name] = np.einsum("t,tij->ij", params[name], latent[list(idx)])
    out.update(gates(replay.attention, params["mean"], replay.lagged))
    for name, ids in RAW.items():
        out[name] = raw[:, np.r_[0, ids]] @ params[name]
    require(
        tuple(out) == RULES and all(np.isfinite(v).all() for v in out.values()),
        "Unexpected candidates",
    )
    return out


def density_errors(features, params, correction):
    results = [np.sum(correction**2)]
    for name, indices in DENSITY.items():
        estimate = np.einsum("t,txyz->xyz", params[name], features[1][list(indices)])
        results.append(np.sum((estimate - correction) ** 2))
    return np.array(results)
