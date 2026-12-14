"""Task 3-1 in observation units. Keep timestamps per signal and NaNs through scoring."""

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch

PROFILES = ("thomson_scattering-t_e", "thomson_scattering-n_e")
CONTROLS = (
    "pulse_schedule-i_plasma",
    "pulse_schedule-n_e_line",
    "summary-power_nbi",
    "gas_injection-total_injected",
)
PROTOCOLS = ("benchmark_replay", "command_only")


@dataclass
class ForecastInputs:
    t0: np.ndarray
    profile_t: np.ndarray
    profile_x: np.ndarray
    actuator_t: np.ndarray
    actuator_x: np.ndarray
    channel_coords: np.ndarray

    @classmethod
    def from_mapping(cls, data):
        return cls(**{f.name: data[f.name] for f in fields(cls)})

    def validate(self):
        n = len(self.t0)
        if not (
            n > 0
            and self.t0.shape == (n,)
            and self.profile_t.shape == (n, 2)
            and self.profile_x.shape == (n, 120, 2)
            and self.channel_coords.shape == (n, 120)
            and self.actuator_t.shape == self.actuator_x.shape == (n, 220, 4)
        ):
            raise ValueError("Expected task 3-1 input shapes")
        if not np.all(np.diff(self.channel_coords, axis=1) > 0):
            raise ValueError("Channel coordinates must increase")
        if not np.all(self.profile_t <= self.t0[:, None]):
            raise ValueError("Invalid input profile time")


@dataclass
class Windows:
    shot_id: np.ndarray
    campaign: np.ndarray
    window_index: np.ndarray
    t0: np.ndarray
    profile_t: np.ndarray
    profile_x: np.ndarray  # [window, 120, 2]
    actuator_t: np.ndarray
    actuator_x: np.ndarray  # [window, 220, 4]
    target_t: np.ndarray
    target_y: np.ndarray  # [window, 10, 120, 2]
    channel_coords: np.ndarray
    geometry_provenance: np.ndarray

    @property
    def profile_x_mask(self):
        return np.isfinite(self.profile_x)

    @property
    def target_mask(self):
        return np.isfinite(self.target_y)

    def take(self, indices):
        return Windows(**{f.name: getattr(self, f.name)[indices] for f in fields(self)})

    def save(self, path: Path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(**data)

    @classmethod
    def concat(cls, batches):
        return cls(
            **{f.name: np.concatenate([getattr(b, f.name) for b in batches]) for f in fields(cls)}
        )


def disjoint(*splits):
    seen = set()
    for split in splits:
        ids = set(split)
        if ids & seen:
            raise ValueError(f"Shot overlap: {ids & seen}")
        seen |= ids


def uniform_indices(count, limit):
    if count <= 0 or limit <= 0:
        raise ValueError("No eligible windows")
    return np.linspace(0, count - 1, min(count, limit)).round().astype(int)


def normalization(stats, names):
    return tuple(np.array([stats[n][k] for n in names]) for k in ("mean", "std"))


def features(w: Windows | ForecastInputs, stats, protocol, zero_actuators=False):
    if isinstance(w, Windows):
        w = ForecastInputs.from_mapping(vars(w))
    w.validate()
    if protocol not in PROTOCOLS:
        raise ValueError(protocol)
    x, mask = w.profile_x, np.isfinite(w.profile_x)
    valid = np.isfinite(w.actuator_x) & np.isfinite(w.actuator_t)
    if protocol == "command_only":
        # No schedule version is demonstrably known at the cut. Mask all future values.
        valid &= w.actuator_t < w.t0[:, None, None]
    controls = np.where(valid, w.actuator_x, np.nan)
    mean, std = normalization(stats, PROFILES)
    a_mean, a_std = normalization(stats, CONTROLS)
    x = np.where(mask, (x - mean) / std, 0)
    controls = np.concatenate((np.where(valid, (controls - a_mean) / a_std, 0), valid), axis=-1)
    if zero_actuators:
        controls.fill(0)
    return tuple(torch.as_tensor(a, dtype=torch.float32) for a in (x, mask, controls, w.channel_coords))
