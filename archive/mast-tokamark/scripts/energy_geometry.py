"""Flux mapping and conditional electron inventory. No inversion for unknown sources."""

from dataclasses import dataclass

import numpy as np
from matplotlib.path import Path
from scipy.interpolate import RegularGridInterpolator


class Exclude(ValueError):
    """Frame fails a specific audit gate."""


@dataclass
class FluxMap:
    interpolator: RegularGridInterpolator
    boundary: Path
    axis_r: float
    axis_psi: float
    span: float
    check_error: float
    boundary_error: float

    def flux(self, r, z):
        return (self.interpolator((z, r)) - self.axis_psi) / self.span

    def chord(self, r, z):
        points = np.column_stack((r, np.full_like(r, z)))
        mask = self.boundary.contains_points(points)
        return np.where(mask, self.flux(r, z), np.nan)

    def polygon_volume(self):
        # Integrate 2 pi R dR dZ exactly for a piecewise-linear boundary.
        r, z = self.boundary.vertices.T
        s, t = np.roll(r, -1), np.roll(z, -1)
        return np.pi / 3 * abs(((r + s) * (r * t - s * z)).sum())

    def quadrature(self, refinement=2):
        """Midpoint weights on the equilibrium mesh, restricted to the LCFS polygon."""
        z, r = self.interpolator.grid

        def subdivide(x):
            step = np.diff(x) / refinement
            mid = x[:-1, None] + step[:, None] * (np.arange(refinement) + 0.5)
            return mid.ravel(), np.repeat(step, refinement)

        rc, dr = subdivide(r)
        zc, dz = subdivide(z)
        rr, zz = np.meshgrid(rc, zc)
        mask = self.boundary.contains_points(np.column_stack((rr.ravel(), zz.ravel()))).reshape(rr.shape)
        dv = (2 * np.pi * rr * dr * dz[:, None])[mask]
        psi = self.flux(rr[mask], zz[mask])
        volume = self.polygon_volume()
        if not len(psi) or volume <= 0 or abs(dv.sum() / volume - 1) > 0.02:
            raise Exclude("volume")
        if not np.isfinite(psi).all() or psi.min() < -0.02 or psi.max() > 1.02:
            raise Exclude("interior_flux")
        return psi.clip(0, 1), dv


def mapping(eq, i):
    """eq: one discharge's equilibrium arrays in SI, in (z, R, time) order."""
    r, z = eq["major_radius"], eq["z"]
    ar, az = eq["magnetic_axis_r"][i], eq["magnetic_axis_z"][i]
    if not np.isfinite([ar, az]).all():
        raise Exclude("missing_axis")
    coords = np.column_stack((eq["lcfs_r"][:, i], eq["lcfs_z"][:, i]))
    b = coords[np.isfinite(coords).all(axis=1)]
    if (
        len(b) < 40
        or np.linalg.norm(np.diff(b, axis=0), axis=1).max() > 0.15
        or np.linalg.norm(b[0] - b[-1]) > 0.02
        or not Path(b).contains_point((ar, az))
    ):
        raise Exclude("boundary")
    grid = RegularGridInterpolator((z, r), eq["psi"][:, :, i], bounds_error=False)
    axis = grid((az, ar)).item()
    edge = grid((b[:, 1], b[:, 0]))
    span = np.median(edge) - axis
    if not np.isfinite(edge).all() or not np.isfinite(span) or abs(span) < 1e-6:
        raise Exclude("flux_span")
    scatter = np.quantile(abs((edge - axis) / span - 1), 0.95)
    refs = np.array([eq[f"rpsi{level}_{side}"][i] for level in (90, 95, 100) for side in ("in", "out")])
    actual = (grid((0.0, refs)) - axis) / span
    error = np.max(abs(actual - np.repeat([0.90, 0.95, 1.0], 2)))
    if not np.isfinite(error) or error > 0.02 or scatter > 0.02:
        raise Exclude("surface_check")
    return FluxMap(grid, Path(b), ar, axis, span, error, scatter)


def branch(psi, p, mask, *, min_edge):
    good = mask & np.isfinite(psi) & (psi >= -0.02) & (psi <= 1.02) & np.isfinite(p) & (p > 0)
    x = psi[good].clip(0, 1)
    y = p[good]
    if len(x) < 12 or x.min() > 0.05 or x.max() < min_edge:
        raise Exclude("chord_span")
    if np.diff(x).min() < -0.01:
        raise Exclude("chord_folding")
    order = np.argsort(x)
    x, j = np.unique(x[order], return_index=True)
    if np.diff(x).max() > 0.125:
        raise Exclude("chord_gap")
    return x, y[order[j]]


def inventory(geom, r, z, p, *, sensitivity=True):
    psi = geom.chord(r, z)
    out = r >= geom.axis_r
    x, y = branch(psi, p, out, min_edge=0.90)
    q, dv = geom.quadrature()
    pressure = np.interp(q, x, y)
    we = 1.5 * (pressure * dv).sum()
    if not sensitivity:
        return {"we_kj": we / 1000}
    volume = geom.polygon_volume()
    result = {
        "we_kj": we / 1000,
        "volume_m3": volume,
        "quad_relative_error": abs(dv.sum() / volume - 1),
        "unbracketed_volume": dv[(q < x[0]) | (q > x[-1])].sum() / dv.sum(),
        "edge_zero_relative": 0.0,
        "nearest_relative": abs(1.5 * (y[np.searchsorted((x[1:] + x[:-1]) / 2, q)] * dv).sum() / we - 1),
    }
    if x[-1] < 1:
        taper = np.interp(q, np.r_[x, 1.0], np.r_[y, 0.0])
        result["edge_zero_relative"] = abs(1.5 * (taper * dv).sum() / we - 1)
    try:
        qc, wc = geom.quadrature(1)
    except Exclude:
        pass
    else:
        result["coarse_relative"] = abs(1.5 * (np.interp(qc, x, y) * wc).sum() / we - 1)
    try:
        xm, ym = branch(geom.chord(r, 0.0), p, out, min_edge=0.90)
    except Exclude:
        pass
    else:
        result["midplane_relative"] = abs(1.5 * (np.interp(q, xm, ym) * dv).sum() / we - 1)
    try:
        xi, yi = branch(psi[::-1], p[::-1], (~out)[::-1], min_edge=0.70)
    except Exclude:
        pass
    else:
        # Compare *profiles* on overlap, not just two integrals that can cancel.
        same = (q >= max(x[0], xi[0])) & (q <= min(x[-1], xi[-1]))
        inside = np.interp(q[same], xi, yi)
        outside = pressure[same]
        weight = dv[same]
        result["branch_volume"] = weight.sum() / dv.sum()
        result["branch_l1_relative"] = (abs(inside - outside) * weight).sum() / (
            (inside + outside) * weight / 2
        ).sum()
    return result
