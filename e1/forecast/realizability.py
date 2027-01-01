"""One-step standardized moment9 MSE plus a dimensionless realizability penalty."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .data import FIELDS
from .stats import Scales

MARGIN = 1e-4
WEIGHT = 1.0


class Realizability:
    def __init__(self, scales: Scales, *, weight: float = WEIGHT):
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("Invalid realizability weight")
        self.weight = float(weight)
        mean = np.asarray(scales.fields.mean, dtype=np.float64)
        std = np.asarray(scales.fields.std, dtype=np.float64)
        if (
            mean.shape != (len(FIELDS),)
            or std.shape != mean.shape
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or (std <= 0).any()
        ):
            raise ValueError("Invalid moment9 training scales")
        # Fold inverse standardization and physical units together before casting to FP32.
        # Each pair is [electron, ion]; n*v² = std(M2par) for both second moments.
        n, second = std[:2], std[4:6]
        v = np.sqrt(second / n)
        units = np.concatenate((n, n * v, second, second))
        affine = np.stack((std[:8], mean[:8])) / units
        self._affine = torch.tensor(affine, dtype=torch.float32).view(2, 8, 1, 1, 1)
        self._devices = {}

    def policy(self=None):
        # Preserve Realizability.policy() for the historical unit-weight runs.
        return {
            "base": "standardized moment9 MSE",
            "weight": WEIGHT if self is None else self.weight,
            "margin": MARGIN,
            "scaling": "per species: n=training std(M0), v=sqrt(training std(M2par)/n)",
            "terms": ["lambda_min([[M0/n,M1/(n*v)],[M1/(n*v),M2par/(n*v^2)]])", "M2perp/(n*v^2)"],
            "penalty": "mean(relu(margin - term)^2) over batch, grid, species and terms",
        }

    def penalty(self, pred_standardized):
        if pred_standardized.ndim != 5 or pred_standardized.shape[1] != len(FIELDS):
            raise ValueError("Expected [batch,9,x,y,z] prediction")
        device = pred_standardized.device
        if device not in self._devices:
            self._devices[device] = self._affine.to(device)
        scale, offset = self._devices[device]
        moments = pred_standardized[:, :8].float() * scale + offset
        n, m1, parallel, perp = moments.chunk(4, dim=1)
        # vector_norm chooses zero subgradient at repeated eigenvalues. Subtract the
        # off-diagonal correction from the smaller diagonal to preserve tiny densities.
        delta = (n - parallel) * 0.5
        radius = torch.linalg.vector_norm(torch.stack((delta, m1)), dim=0)
        minimum = torch.minimum(n, parallel) - (radius - delta.abs())
        terms = torch.stack((minimum, perp))
        # A positive infinity must not silently pass the one-sided hinge.
        deficits = torch.where(torch.isfinite(terms), F.relu(MARGIN - terms), terms)
        return deficits.square().mean()

    def __call__(self, model, history, geometry, controls, targets, *, recompute=False):
        if history.ndim != 6 or targets.shape != (history.shape[0], 1, *history.shape[2:]):
            raise ValueError("Expected H=1 targets shaped [batch,1,9,x,y,z]")
        if recompute:
            pred = checkpoint(model, history, geometry, controls, use_reentrant=False)
        else:
            pred = model(history, geometry, controls)
        pred = pred.float()
        truth = targets[:, 0].float()
        if pred.shape != truth.shape:
            raise ValueError("Prediction shape mismatch")
        return F.mse_loss(pred, truth) + self.weight * self.penalty(pred)
