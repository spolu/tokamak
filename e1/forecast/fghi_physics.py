"""Training-only H/I observables. Center over y, never over frames."""

import numpy as np
import torch
from e0.physics import EV, MASS

from .data import GRID
from .stats import Scales

DENSITY_UNIT = 1e18


def _temperature(moments, eps2, mass_ev):
    n, m1, parallel, perp = moments.chunk(4, dim=1)
    inv = n / (n.square() + eps2)
    tpar = mass_ev * (parallel * inv - (m1 * inv).square())
    tperp = 0.5 * mass_ev * perp * inv
    return n, (tpar + 2 * tperp) / 3, tperp


def _weights(jac, trapezoid):
    w = jac * trapezoid
    return w / w.sum(dim=-1, keepdim=True)


def _center(x, w):
    return x - (w * x).sum(dim=-1, keepdim=True)


class Midplane:
    """Regularized moment9 diagnostics on x=1:35, z=8. dz spans two cells."""

    def __init__(self, scales: Scales, density_rms: np.ndarray, dy: float, dz: float):
        rms = np.asarray(density_rms, dtype=np.float64)
        if rms.shape != (2, GRID[0]) or not np.all(np.isfinite(rms) & (rms > 0)):
            raise ValueError("Invalid training density RMS")
        self.dy, self.dz = float(dy), float(dz)
        if not np.isfinite([dy, dz]).all() or min(dy, dz) <= 0:
            raise ValueError("Invalid midplane spacing")

        # Fold 1e18 into all moment transforms before casting; never square SI densities.
        fields = np.stack((scales.fields.std, scales.fields.mean)).astype(np.float64)
        fields[:, :8] /= DENSITY_UNIT
        geo = np.stack((scales.geometry.std, scales.geometry.mean))
        eps2 = (0.05 * rms[:, 1:-1] / DENSITY_UNIT) ** 2
        mass_ev = np.array([MASS["elc"], MASS["ion"]]) / EV
        trapezoid = np.ones(GRID[1])
        trapezoid[[0, -1]] = 0.5
        self._cpu = tuple(
            torch.tensor(a, dtype=torch.float32, device="cpu")
            for a in (
                fields[..., None, None],
                geo[..., None, None],
                eps2[..., None],
                mass_ev[:, None, None],
                trapezoid,
            )
        )
        self._devices = {torch.device("cpu"): self._cpu}

    def _constants(self, pred, geometry):
        if pred.shape[1:] != (9, *GRID) or geometry.shape != (len(pred), 11, *GRID):
            raise ValueError("Expected batched moment9 and geometry grids")
        device = pred.device
        if device not in self._devices:
            with torch.inference_mode(False):
                self._devices[device] = tuple(a.to(device) for a in self._cpu)
        return self._devices[device]

    def temperature_variance(self, pred: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        """H: [batch, electron/ion, radius] spatial temperature variance in eV²."""
        with torch.autocast(pred.device.type, enabled=False):
            (std, mean), (gs, gm), eps2, mass_ev, trap = self._constants(pred, geometry)
            moments = pred[..., 8][:, :8, 1:-1].float() * std[:8] + mean[:8]
            _, temp, _ = _temperature(moments, eps2, mass_ev)
            jac = geometry[:, :1, 1:-1, :, 8].float() * gs[:1] + gm[:1]
            w = _weights(jac, trap)
            return (w * _center(temp, w).square()).sum(dim=-1)

    def _radial(self, slab, by, bz):
        # Differentiate standardized values before restoring the scale: offsets cancel.
        lo, mid, hi = slab.unbind(-1)
        dy = torch.gradient(mid, spacing=(self.dy,), dim=(-1,))[0]
        return by * ((hi - lo) / self.dz) - bz * dy

    def ion_heat(self, pred: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        """I: [batch, radius] signed conductive ion heat in kW/m²."""
        with torch.autocast(pred.device.type, enabled=False):
            (std, mean), (gs, gm), eps2, mass_ev, trap = self._constants(pred, geometry)
            slab = pred[..., 7:10][:, :, 1:-1]
            ion = slice(1, 8, 2)
            moments = slab[:, ion, :, :, 1].float() * std[ion] + mean[ion]
            n, temp, perp = _temperature(moments, eps2[1:], mass_ev[1:])
            geo = geometry[:, :5, 1:-1, :, 7:10]
            jac = geo[:, 0, :, :, 1].float() * gs[0] + gm[0]
            b = geo[:, 1].float()
            bmag = b[..., 1] * gs[1] + gm[1]
            by, bz = (geo[:, 3:5, :, :, 1].float() * gs[3:5] + gm[3:5]).unbind(1)
            exb = self._radial(slab[:, 8].float(), by, bz) * std[8] / (jac * bmag)
            grad_b = self._radial(b, by, bz) * gs[1] / (jac * bmag.square())
            gamma = n[:, 0] * (exb + perp[:, 0] * grad_b)
            w = _weights(jac, trap)
            cov = (w * _center(temp[:, 0], w) * _center(gamma, w)).sum(dim=-1)
            return (1.5 * EV * DENSITY_UNIT / 1000) * cov
