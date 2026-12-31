"""Verify the frozen voltage calculation with real nodal quadrature and radial flux sums."""

from pathlib import Path

import numpy as np

from gyrofluid import inputs, response, start
from gyrofluid.limiter import drop, run, voltage
from gyrofluid.spatial import cases


def face(f, alias=0.0):
    # A row (1,1)/2 averages neighboring nodal values. The last row
    # averages the last and first endpoint. Minimum norm fixes Nyquist.
    a = 0.5 * (np.eye(16) + np.roll(np.eye(16), 1, axis=1))
    v = np.linalg.lstsq(a, f.T, rcond=None)[0].T
    # Sensitivity only: same fraction of each ring's mean added to its
    # unobserved alternating mode. Not a data-derived uncertainty bound.
    v = v + alias * np.mean(f, axis=1, keepdims=True) * (-1.0) ** np.arange(16)
    return np.column_stack((v, v[:, 0]))


def real(g, charge, kind, alias=0.0):
    j = g[0]
    metric = g[14]
    radial = np.sqrt(1 / 3) * np.array([-1.0, 1.0])
    weights = 0.5 * np.array([1 - radial, 1 + radial])
    odd = np.array([-1.0, 1.0])
    if kind in ("periodic_load", "periodic_both"):
        nodal = face(j, alias)
        # Keep the actual means even if an input mean has an unresolvable
        # component in the left null space.
        jn = j[..., None] + 0.5 * np.diff(nodal, axis=1)[..., None] * radial
        dr = 0.5 * (jn[2:] - jn[:-2])
        dr = np.vstack(
            (
                0.5 * (-3 * jn[:1] + 4 * jn[1:2] - jn[2:3]),
                dr,
                0.5 * (3 * jn[-1:] - 4 * jn[-2:-1] + jn[-3:-2]),
            )
        )
        local = jn[:, :, None, :] + 0.5 * radial[None, None, :, None] * dr[:, :, None, :]
    else:
        local = j[:, :, None, None]
    if kind in ("periodic_metric", "periodic_both"):
        h = face(metric, alias)
    else:
        h = np.column_stack((metric[:, 0], 0.5 * (metric[:, :-1] + metric[:, 1:]), metric[:, -1]))
    # Evaluate all four x,z modes directly in physical Gauss space.
    a, b, c, d = charge.mean(axis=1)[..., [0, 1, 3, 5]].transpose(2, 0, 1)
    ux = a[:, :, None] + b[:, :, None] * odd
    uz = c[:, :, None] + d[:, :, None] * odd
    nodes = local * (ux[..., None] + uz[..., None] * odd)
    # Integrate each bilinear x,z hat against charge, then assemble in z.
    load = 0.25 * np.einsum("abij,ki,lj->abkl", nodes, weights, weights)
    assembled = np.zeros((37, 17))
    mass = np.zeros((17, 17))
    for k in range(2):
        for l in range(2):
            assembled[k : 36 + k, l : 16 + l] += load[:, :, k, l]
            mass += np.diag(np.ones(17 - abs(k - l)) * 0.5 * (weights[k] @ weights[l]), l - k)
    mass[[0, -1], [0, -1]] *= 0.5
    b = np.linalg.solve(mass, assembled.T).T
    phi = np.zeros_like(b)
    # 1D grounded radial solves: sum charge to determine flux to an
    # integration constant. Choose that constant to close the far end.
    for z in range(17):
        for x, t in [(0, 12), (12, 36)] if z in (0, 16) else [(0, 36)]:
            flux = np.r_[0, np.cumsum(b[x + 1 : t, z])]
            inv = 1 / h[x:t, z]
            total = np.sum(flux * inv) / np.sum(inv)
            phi[x + 1 : t, z] = np.cumsum((total - flux) * inv)[:-1] * start.STEP[0] ** 2
    return phi * 100


def measure(root, out):
    inputs.guard(root, out, Path(__file__).parent)
    record = []
    peak = 0.0
    for sid, ny in run.GRIDS:
        inputs.guard(root, out)
        g, snaps = cases.load(root, sid, ny)
        for key in [0, 14]:
            np.testing.assert_allclose(face(g[key]), drop.periodic(g[key]), atol=2e-15, rtol=2e-13)
        group = {}
        for tag, (_, dg) in snaps.items():
            charge = dg[1] - dg[0]
            for kind in voltage.KINDS:
                ref = drop.planes(g, charge, kind)
                actual = real(g, charge, kind)
                peak = max(peak, float(abs(ref - actual).max()))
                np.testing.assert_allclose(actual, ref, atol=1.0e-9, rtol=0.0)
            if tag in run.frames(sid, ny):
                continue
            for alias in (0.0, -0.001, 0.001, -0.01, 0.01):
                plane = real(g, charge, "periodic_both", alias)
                for z in [0, 15]:
                    pred = voltage.cells(plane, z)[0, 0]
                    target = voltage.reference(dg, z)[0, 0]
                    group.setdefault((z, alias), []).append((pred, target))
        for (z, alias), values in group.items():
            pred, target = map(np.stack, zip(*values, strict=True))
            record.append(
                dict(run=sid, ny=ny, z=z, nyquist_fraction=alias, **voltage.errors(pred, target))
            )
    response.output(out, {"nyquist": record})
    return peak


if __name__ == "__main__":
    import sys

    print("max absolute voltage difference", measure(*map(Path, sys.argv[1:])))
