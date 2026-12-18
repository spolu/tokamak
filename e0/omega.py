"""Cold-electron ky=0 proxy for 00193. Not Gkeyll's DG Jacobian or a solver timestep bound."""

import numpy as np
from scipy.linalg import eigh

from e0.noise import ORIGINS
from e0.physics import EV, MASS
from e0.reference import HISTORY
from e0.review import check

# Linearized polarization weight from the scan deck, not the instantaneous electron density.
POLARIZATION = 2e19 * (MASS["ion"] + MASS["elc"]) / 1.129**2


def weights(geo, density):
    """Squared-gradient weights using cell-mean metric factors and the initial electron profile."""
    check(density.shape == (36, 16) and np.all(density > 0), "Wrong density support")
    jac = geo["jacobgeo"][:, 0, :].astype(float)
    bz = geo["cmag"][:, 0, :] / (jac * geo["bmag"][:, 0, :])
    gxx = geo["gij"][0, :, 0, :]
    check(np.all((jac > 0) & (gxx > 0) & np.isfinite(bz)), "Bad geometry")
    return jac * gxx, jac * density * bz**2 * EV**2 / (MASS["elc"] * POLARIZATION), density * bz


def modes(geo, density, *, pin_sol=False):
    """Leading two Q1 potential modes from the pre-restart density and geometry only."""
    x, z = geo["x"], geo["z"]
    check(len(x) == 37 and len(z) == 17 and np.isclose(x[12], 0.04), "Wrong LCFS")
    dx, dz = x[1] - x[0], z[1] - z[0]
    check(np.allclose(np.diff(x), dx) and np.allclose(np.diff(z), dz), "Nonuniform grid")
    radial, parallel, force = weights(geo, density)
    # ky=0 removes the y shift on closed field lines. At the two target corners phi=0.
    # Open-line ends are natural (no sheath model); also check the opposite, pinned limit.
    nodes = np.arange(37 * 17).reshape(37, 17)
    nodes[[0, -1]] = -1
    nodes[:12, -1] = nodes[:12, 0]
    nodes[12, [0, -1]] = -1
    if pin_sol:
        nodes[12:, [0, -1]] = -1
    _, indices = np.unique(nodes, return_inverse=True)
    ids = indices.reshape(nodes.shape)  # all Dirichlet nodes share index 0
    corners = np.stack([ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]], axis=-1).reshape(-1, 4)
    # Map the four nodal values to coefficients of the unit-RMS basis (1, x, z, xz).
    a, b = np.array([[-1, -1, 1, 1], [-1, 1, -1, 1]]) / np.sqrt(3)
    transform = np.stack([np.ones(4), a, b, a * b]) / 4
    n = ids.max()

    def stiffness(components, weight, step):
        grad = transform[components] * np.sqrt(12) / step
        blocks = weight.reshape(-1, 1, 1) * (grad.T @ grad)
        mat = np.zeros((n + 1, n + 1))
        np.add.at(mat, (corners[:, :, None], corners[:, None, :]), blocks)
        return mat[1:, 1:]

    # Solve in ns^-2. Keep the third frequency to show separation of the leading pair.
    mass = stiffness([1, 3], radial, dx)
    spring = stiffness([2, 3], parallel * 1e-18, dz)
    eig, vec = eigh(spring, mass, subset_by_index=[n - 3, n - 1])
    check(eig[0] > 0, "Degenerate generalized eigenproblem")
    np.testing.assert_allclose(vec.T @ mass @ vec, np.eye(3), atol=1e-11)
    np.testing.assert_allclose(spring @ vec, (mass @ vec) * eig, atol=1e-11)
    values = np.vstack([np.zeros((1, 2)), vec[:, :0:-1]])[corners]
    shapes = (values.transpose(2, 0, 1) @ transform.T).reshape(2, 36, 16, 4)
    return np.sqrt(eig[::-1]) * 1e9, shapes, force


def projected_fraction(pattern, basis):
    """Squared norm projected onto a span, accounting for nonorthogonal templates."""
    flat = basis.reshape(len(basis), -1).T
    check(np.linalg.matrix_rank(flat) == len(basis), "Degenerate templates")
    q, _ = np.linalg.qr(flat)
    x = pattern.reshape(-1, flat.shape[0])
    energy = np.sum(x**2)
    check(energy > 0, "Zero pattern")
    return float(np.sum((x @ q) ** 2) / energy)


def radial_overlap(phi, shapes, radial):
    """Squared overlap in the radial polarization energy metric, including subcell xz slopes."""

    def grad(p):
        return p[..., [1, 3]] * np.sqrt(radial)[..., None]

    return projected_fraction(grad(phi), grad(shapes))


def archive_power(view, shapes, force):
    """Use a single fixed pair of spatial templates. Exclude the three selected increments."""
    check(len(view) == 645, "Unexpected 00193 support")
    origins = np.arange(HISTORY - 1, len(view) - 1)
    use = origins[~np.isin(origins, list(ORIGINS))]
    out = {"transitions": len(use)}
    for key, x, basis in (
        ("phi", view.core[:, 8], shapes[..., 0]),
        ("elc_M1", view.extended[:, view.indices[2]], shapes[..., 2] * force),
    ):
        delta = np.diff(x.astype(float), axis=0)[use]
        mean = delta.mean(axis=2)
        share = float(np.mean(mean**2) / np.mean(delta**2))
        fraction = projected_fraction(mean, basis)
        out[key] = {
            "mean_y_share": share,
            "projection_of_mean": fraction,
            "projection_of_total": share * fraction,
        }
    return out
