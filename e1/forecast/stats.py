"""Training-only population scales and balanced window sampling."""

from dataclasses import dataclass

import numpy as np

from .data import HISTORY, origins
from .exports import cohort


@dataclass(frozen=True)
class Transform:
    mean: np.ndarray
    std: np.ndarray
    constant: np.ndarray

    def apply(self, values, axis):
        shape = [1] * values.ndim
        shape[axis] = len(self.std)
        if values.shape[axis] != len(self.std):
            raise ValueError("Wrong channel dimension")
        z = (values - self.mean.reshape(shape)) / self.std.reshape(shape)
        result = z.astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite standardized input")
        return result


@dataclass(frozen=True)
class Scales:
    panel: str
    markers: tuple
    fields: Transform
    geometry: Transform
    controls: Transform


def population(parts, *, allow_constant=False):
    """Merge centered block sums in float64. Each part is [channels, observations...]."""
    count = 0
    mean = m2 = 0.0
    low, high = np.inf, -np.inf
    for part in parts:
        x = np.asarray(part, dtype=np.float64).reshape(len(part), -1)
        n = x.shape[1]
        if not n or not np.isfinite(x).all():
            raise ValueError("Empty or nonfinite observations")
        low = np.minimum(low, x.min(1))
        high = np.maximum(high, x.max(1))
        center = x.mean(1)
        delta = center - mean
        m2 = m2 + np.square(x - center[:, None]).sum(1) + delta**2 * (count * n / (count + n))
        mean = mean + delta * (n / (count + n))
        count += n
    if not count:
        raise ValueError("Empty sample")
    constant = high == low
    if not allow_constant and constant.any():
        raise ValueError("Constant forecast channel")
    std = np.where(constant, 1.0, np.sqrt(m2 / count))
    if not np.all(np.isfinite(std) & (std > 0)):
        raise ValueError("Bad scale")
    return Transform(np.where(constant, low, mean), std, constant)


def check_panel(runs, panel):
    if tuple(r.case for r in runs) != cohort(panel):
        raise ValueError("Need the complete frozen cohort in manifest order")


def fit(runs, panel):
    if panel not in ("pilot", "train32"):
        raise ValueError("Only training cohorts can fit transforms")
    check_panel(runs, panel)
    blocks = (r.fields[i : i + 16].swapaxes(0, 1) for r in runs for i in range(0, len(r.frame), 16))
    return Scales(
        panel,
        tuple(r.marker_sha256 for r in runs),
        population(blocks),
        population((r.geometry for r in runs), allow_constant=True),
        population((r.controls[:, None] for r in runs), allow_constant=True),
    )


def require_scales(runs, panel, scales):
    check_panel(runs, panel)
    if panel == "validation":
        if scales.panel != "train32":
            raise ValueError("Validation requires train32 scales")
    elif panel != scales.panel or tuple(r.marker_sha256 for r in runs) != scales.markers:
        raise ValueError("Wrong fit cohort or changed exports")


class Windows:
    """One standardized copy per frame. No overlapping-window materialization."""

    def __init__(self, runs, panel, scales, horizon=1):
        require_scales(runs, panel, scales)
        self.training = panel != "validation"
        self.horizon = horizon
        self.origins = [origins(r.frame, horizon) for r in runs]
        if any(not len(o) for o in self.origins):
            raise ValueError("Run without complete windows")
        self.geometry = np.stack([scales.geometry.apply(r.geometry, 0) for r in runs])
        self.controls = np.stack([scales.controls.apply(r.controls, 0) for r in runs])
        self.states = []
        for r in runs:
            x = np.empty_like(r.fields)
            for i in range(0, len(x), 16):
                x[i : i + 16] = scales.fields.apply(r.fields[i : i + 16], 1)
            self.states.append(x)

    def sample(self, rng, size):
        if not self.training:
            raise ValueError("Do not sample validation for training")
        ri = rng.integers(len(self.states), size=size)
        offsets = np.array([rng.choice(self.origins[i]) for i in ri])
        pieces = np.stack(
            [
                self.states[i][t - HISTORY + 1 : t + 1 + self.horizon]
                for i, t in zip(ri, offsets, strict=True)
            ]
        )
        return (pieces[:, :HISTORY], self.geometry[ri], self.controls[ri], pieces[:, HISTORY:])
