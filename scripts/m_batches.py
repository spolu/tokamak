"""M-1 offline data contract. Keep magnetic labels inaccessible to inference."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from m_model import SENSORS
from m_objective import Masks, Objective, Targets

from tokop.data.full import REPORT
from tokop.data.source import digest
from tokop.data.windows import CONTROLS, PROFILES, normalization

HISTORY = Path("artifacts/runs/next/history")
PAYLOAD = Path("artifacts/runs/m/payload")


class Inputs(NamedTuple):
    profiles: torch.Tensor
    sensors: torch.Tensor
    radii: torch.Tensor
    actuators: torch.Tensor
    times: torch.Tensor
    cut: torch.Tensor

    def take(self, index):
        return Inputs(*(v[index] for v in self))

    def apply(self, masks: Masks):
        return Inputs(*masks.hide(self.profiles, self.sensors), *self[2:])


@dataclass
class Dataset:
    inputs: Inputs
    forecast: torch.Tensor
    map_index: torch.Tensor
    field: torch.Tensor
    geometry: torch.Tensor
    contour: torch.Tensor

    def __len__(self):
        return len(self.forecast)

    def targets(self, idx):
        frames = self.map_index[idx]
        return Targets(
            self.forecast[idx],
            self.inputs.profiles[idx],
            self.inputs.sensors[idx],
            self.field[frames],
            self.geometry[frames],
            self.contour[frames],
        )


def read(path):
    return json.loads(path.read_text())


def verified(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Changed {path}")
    return np.load(path, allow_pickle=False)


def training_stats(pilot=False):
    root = PAYLOAD / ("pilot" if pilot else "train")
    with verified(root / "stats.npz", read(root / "summary.json")["stats_sha256"]) as data:
        return dict(data)


def objective(stats, device):
    return Objective(*(stats[k] for k in ("basis", "mean", "std", "field_scales", "spacing"))).to(device)


def standardize(raw, mean, std):
    if not np.all(np.isfinite(mean) & np.isfinite(std) & (std > 0)):
        raise ValueError("Invalid training moments")
    x = np.asarray((raw - mean) / std, dtype=np.float32)
    if not np.array_equal(np.isfinite(raw), np.isfinite(x)):
        raise ValueError("Normalization changed support")
    return x


def prepare(w, history, sensors, stats, magnetic, device):
    np.testing.assert_array_equal(history[:, -1], w.profile_x)
    if sensors.shape != (len(history), 10, SENSORS):
        raise ValueError("Incompatible histories")
    x = standardize(history, *normalization(stats, PROFILES))
    magnetic_x = standardize(sensors, magnetic["sensor_mean"], magnetic["sensor_std"])
    magnetic_x[:, :, ~magnetic["sensor_use"]] = np.nan
    a = standardize(w.actuator_x, *normalization(stats, CONTROLS))
    valid = np.isfinite(w.actuator_t) & np.isfinite(a)
    before = w.actuator_t < w.t0[:, None, None]
    if (valid[:, 20:] & before[:, 20:]).any() or (valid[:, :20] & ~before[:, :20]).any():
        raise ValueError("Unexpected replay segments")
    radii = w.channel_coords.astype("f4")
    if not np.all(np.diff(radii, axis=1) > 0):
        raise ValueError("Invalid grid")
    # Keep clocks in float64 until after comparison to the cut.
    return Inputs(
        *(torch.as_tensor(arr, device=device) for arr in (x, magnetic_x, radii, a, w.actuator_t, w.t0))
    )


def load(w, split, stats, magnetic, device, *, pilot=False):
    if pilot and split != "train":
        raise ValueError("No validation access in pilot")
    stage = "pilot" if pilot else "train" if split == "train" else "validation"
    root = PAYLOAD / stage
    checksum = read(root / "summary.json")["splits"][split]["sha256"]
    metadata = read(Path("artifacts/next/07-history.json"))
    if digest(REPORT / "audit.json") != metadata["audit_sha256"]:
        raise ValueError("Changed benchmark")
    with verified(HISTORY / f"{split}.npz", metadata["splits"][split]["sha256"]) as raw:
        take = slice(0, len(w.t0)) if pilot else slice(None)
        np.testing.assert_array_equal(raw["shot"][take], w.shot_id)
        np.testing.assert_array_equal(raw["origin"][take], w.profile_t)
        history = raw["history"][take].copy()
    with verified(root / f"{split}.npz", checksum) as data:
        np.testing.assert_array_equal(data["shot"], w.shot_id)
        np.testing.assert_array_equal(data["origin"], w.profile_t)
        inputs = prepare(w, history, data["sensors"], stats, magnetic, device)
        idx = data["map_index"]
        field, geom, contour = (
            torch.as_tensor(data[k], device=device) for k in ("field", "geometry", "contour")
        )
        if (
            idx.shape != (len(w.t0), 10)
            or idx.min() < 0
            or idx.max() >= len(field)
            or not len(field) == len(geom) == len(contour)
            or any(
                not v[0].isnan().all() or not torch.isfinite(v[1:]).all() for v in (field, geom, contour)
            )
        ):
            raise ValueError("Invalid magnetic target bank")
    target = standardize(w.target_y, *normalization(stats, PROFILES))
    return Dataset(
        inputs,
        torch.as_tensor(target, device=device),
        torch.as_tensor(idx, device=device),
        field,
        geom,
        contour,
    )
