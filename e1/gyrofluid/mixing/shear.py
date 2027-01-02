"""Post hoc conversion of a pure first-face density pattern into continuous load."""

import numpy as np

from gyrofluid import start
from gyrofluid.mixing import load
from gyrofluid.spatial.score import ratio

PARTS = ("mean_mean", "mean_slope", "slope_mean", "slope_slope")


def split(geo, mat):
    """The two velocity factors multiply two density factors, at fixed z Gauss layer."""
    _, j = load.projectors(geo)
    symbol = -1j * np.sin(load.THETA) / start.STEP[1]
    result = np.zeros((17, 4), complex)
    tr = np.sqrt(3)
    for layer in (0, 1):
        start_site = 2 * layer
        inv = 1 / j[:, [start_site, start_site + 1, start_site + 4, start_site + 5]]
        t2 = np.array([(1 - tr) / 2, (1 + tr) / 2, (1 + tr) / 2, (1 - tr) / 2]) ** 2
        factor = (load.SHIFT - 1) / (4 * start.STEP[1] * (inv @ t2))
        for a, b in np.ndindex(2, 2):
            v = 2 * (1 if not a else 2 / tr)
            n = np.sqrt(2) * (1 if not b else tr)
            rate = np.zeros(16, complex)
            for i, k in np.ndindex(2, 2):
                out = load.EVEN[(a ^ b) + 2 * (i ^ k)]
                density = load.EVEN[b + 2 * k]
                rate += mat[:, a ^ b, out, 1 - b, density] * (2 * layer - 1) ** (i + k) / symbol
            for z in (0, 1):
                result[z : z + 16, 2 * a + b] += load.H[layer, z] * factor * v * n * rate
    return result


def report(tag, pieces, denominator, tables):
    for tick in range(11):
        block = pieces[tick - 1] if tick else pieces.sum(0)
        for name, value in zip((*PARTS, "sum"), [*block.T, block.sum(1)], strict=True):
            p = np.vdot(denominator, value)
            den = np.vdot(denominator, denominator).real
            tables["shear"].append(
                tag
                | {
                    "tick": tick,
                    "term": name,
                    "real": ratio(p.real, den),
                    "imag": ratio(p.imag, den),
                    "size": ratio(np.linalg.norm(value), np.sqrt(den)),
                }
            )


def measure(geo, books, tables):
    parts = {}
    total = {}
    for key, (poly, mat) in books.items():
        v = []
        for a in mat:
            h = split(geo, a)
            np.testing.assert_allclose(
                h.sum(1), load.advection(geo, a)[0], atol=1.0e-13, rtol=1.0e-9
            )
            v.append(h)
        total[key] = load.partition(geo, poly[1:].sum(0), mat[1:].sum(0))["total"]
        parts[key] = np.stack(v[1:])
    for (arm, sub), values in parts.items():
        label = {"scheme": arm, "sub": sub}
        report(label, values, total[arm, sub], tables)
        if arm in "XM" and ("P", sub) in parts:
            report(
                label | {"scheme": arm + "-P"},
                values - parts["P", sub],
                total[arm, sub] - total["P", sub],
                tables,
            )
