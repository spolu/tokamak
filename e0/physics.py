"""TCV P1 diagnostics. Field arrays end in (x,y,z); native DG arrays end in modes.

Conventions: gkeyll 75c25360e3de, gyrokinetic_mom_3x2v_ser_p1,
gk_maxwellian_moments, binop_div_set_3d_ser_p1, and the published TCV input deck.
"""

from itertools import product

import numpy as np

# Use the solver's constants, not current CODATA.
EV = 1.602176487e-19
MASS = {"elc": 9.10938215e-31, "ion": 2.01410177811 * 1.672621637e-27}
CHARGE = {"elc": -EV, "ion": EV}
CORE = ("ne", "ni", "ue", "ui", "Tpar_e", "Tpar_i", "Tperp_e", "Tperp_i", "phi")
UNITS = ("m^-3", "m^-3", "m/s", "m/s", "eV", "eV", "eV", "eV", "V")


def basis(scale):
    # The 3D serendipity P1 ordering is 1,x,y,z,xy,xz,yz,xyz.
    x, y, z = np.asarray(list(product((-scale, scale), repeat=3))).T
    return np.stack((np.ones_like(x), x, y, z, x * y, x * z, y * z, x * y * z)) / np.sqrt(8.0)


GAUSS = basis(1.0)
CORNERS = basis(np.sqrt(3.0))


def average(data, ndim=3):
    """One physical cell mean per component; hybrid velocity basis has 48 modes."""
    modes = {3: 8, 5: 48}[ndim]
    if data.shape[-1] % modes or data.ndim != ndim + 1:
        raise ValueError("Not a modal P1 array")
    return np.moveaxis(data[..., ::modes], -1, 0) / np.sqrt(2.0**ndim)


def weak_divide(a, b):
    # GL2 is exact for every weak product (three factors of degree <=1 per axis).
    # The division matrix diagonalizes in this orthonormal evaluation basis.
    limited = np.any(b @ CORNERS < 0, axis=-1, keepdims=True)
    with np.errstate(divide="raise", invalid="raise"):
        return (
            np.where(limited, a[..., :1], a @ GAUSS) / np.where(limited, b[..., :1], b @ GAUSS)
        ) @ GAUSS.T


def multiply(a, b):
    return ((a @ GAUSS) * (b @ GAUSS)) @ GAUSS.T


def moments(f, vmap, dv, bmag, jac, mass):
    """Reintegrate a *native* simultaneous 5D snapshot, not the lossy kinetic export.

    bmag is the solver's bmag_corn (not bmag used by the drift analysis).
    f already contains the phase-space Jacobian. vmap contains two P1 modes
    each of mapped parallel velocity and magnetic moment on the computational grid.
    """
    if (
        f.shape != (*jac.shape[:3], 12, 8, 48)
        or vmap.shape != (12, 8, 4)
        or bmag.shape != jac.shape
        or jac.shape[-1] != 8
    ):
        raise ValueError("Unexpected phase-space or geometry layout")
    v0, v1, mu0, mu1 = np.moveaxis(vmap, -1, 0)
    # Each tuple lists the 8 spatial coefficients at a fixed velocity basis mode.
    zero = (0, 1, 2, 3, 6, 7, 8, 16)
    lin = (4, 9, 10, 11, 17, 18, 19, 26)
    sq = (32, 33, 34, 35, 37, 38, 39, 43)
    mu = (5, 12, 13, 14, 20, 21, 22, 27)
    vol = np.pi / 2 * dv[0] * dv[1] / mass
    # Fused contraction over velocity: bounded temporary memory per x slab.
    fields = np.empty((*jac.shape, 4))
    weights = np.zeros((12, 8, 48, 8, 4))
    for i, (a, b, c, d) in enumerate(zip(zero, lin, sq, mu, strict=True)):
        weights[:, :, a, i, 0] = 2
        weights[:, :, a, i, 1] = np.sqrt(2) * v0
        weights[:, :, b, i, 1] = np.sqrt(2) * v1
        weights[:, :, a, i, 2] = v0**2 + v1**2
        weights[:, :, b, i, 2] = 2 * v0 * v1
        weights[:, :, c, i, 2] = 2 / np.sqrt(5) * v1**2
        weights[:, :, a, i, 3] = np.sqrt(2) * mu0
        weights[:, :, d, i, 3] = np.sqrt(2) * mu1
    for idx, slab in enumerate(f):
        fields[idx] = ((slab.reshape(-1, 12 * 8 * 48) @ weights.reshape(-1, 32)) * vol).reshape(
            fields[idx].shape
        )
    n, p, par, perp = np.moveaxis(fields, -1, 0)
    perp = multiply(perp, bmag) * (2 / mass)
    u = weak_divide(p, n)
    tpar = weak_divide(par - multiply(p, u), n)
    tperp = weak_divide(perp * 0.5, n)
    return {
        "M0": weak_divide(n, jac),
        "M1": weak_divide(p, jac),
        "M2par": weak_divide(par, jac),
        "M2perp": weak_divide(perp, jac),
        "BiMaxwellianMoments": np.concatenate([weak_divide(n, jac), u, tpar, tperp], axis=-1),
    }


def core_fields(elc, ion, phi):
    """n, u_parallel, T_parallel/m, T_perp/m from BiMaxwellianMoments; export T in eV."""
    if elc.shape != ion.shape or elc.shape[-1] != 32 or phi.shape != elc.shape[:-1] + (8,):
        raise ValueError("Unexpected bi-Maxwellian/potential components")
    e, i = average(elc), average(ion)
    e[2:] *= MASS["elc"] / EV
    i[2:] *= MASS["ion"] / EV
    return np.concatenate([np.stack((e, i), axis=1).reshape(8, *elc.shape[:3]), average(phi)])


def drift(core, b_i, bmag, jac, dy, dz):
    """Signed contravariant radial drift in m/s, particle flux and transported thermal energy.

    Match the authors' PyGkyl x-drift definitions (including np.gradient edge
    stencils). Conductive heat is a covariance over a specified window, not the
    instantaneous thermal flux returned here.
    """
    if (
        core.shape[-4] != 9
        or core.shape[-3:] != bmag.shape
        or b_i.shape != (3, *bmag.shape)
        or jac.shape != bmag.shape
    ):
        raise ValueError("Unexpected field or geometry dimensions")
    if np.any(jac <= 0) or np.any(bmag <= 0):
        raise ValueError("Invalid magnetic magnitude or volume Jacobian")

    def cross(a):
        ay, az = np.gradient(a, dy, dz, axis=(-2, -1))
        return b_i[1] * az - b_i[2] * ay

    vexb = cross(core[..., 8, :, :, :]) / (jac * bmag)
    grad = cross(bmag) / (jac * bmag**2)
    out = {}
    for s, species in enumerate(("elc", "ion")):
        temp = core[..., 4 + s, :, :, :] + 2 * core[..., 6 + s, :, :, :]
        v = vexb + core[..., 6 + s, :, :, :] * (EV / CHARGE[species]) * grad
        gamma = core[..., s, :, :, :] * v
        out[species + "_vr"] = v
        out[species + "_Gamma"] = gamma
        out[species + "_thermal"] = 0.5 * EV * temp * gamma
    return out
