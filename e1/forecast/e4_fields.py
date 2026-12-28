"""E4-B2 shared M3 cache. Original E5 fields, transforms and scoring remain separate."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from . import data, e5_probe, moment13, startup, stats
from .e5_inputs import require


@dataclass(frozen=True)
class Arm:
    start: int
    stop: int
    feedback: bool = True

    @property
    def fields(self):
        return moment13.M3[self.start : self.stop]

    @property
    def count(self):
        return len(self.fields)

    @property
    def inputs(self):
        return 9 + (self.count if self.feedback else 0)

    @property
    def contract(self):
        outputs = data.FIELDS + self.fields
        return {
            "history_fields": outputs[: self.inputs],
            "outputs": outputs,
            "feedback": outputs[: self.inputs],
            "m3_units": moment13.UNITS,
            "selection": data.FIELDS,
        }


ARMS = {
    "e4-b2-e": Arm(0, 2),
    "e4-b2-i": Arm(2, 4),
    "e4-b2-ei": Arm(0, 4),
    "e4-b2-aux": Arm(0, 4, False),
}


class Cache:
    """Append four raw fields during verified packing; normalize in place, train first."""

    def __init__(self):
        self.transform = None
        self.info = {"fields": moment13.M3, "units": moment13.UNITS}

    def begin(self, folder, lengths):
        self.raw = np.lib.format.open_memmap(
            folder / "m3.npy", mode="w+", dtype="<f4", shape=(sum(lengths), 4, *data.GRID)
        )

    def add(self, path, index, offset, n):
        cols = moment13.columns(index)
        raw = np.load(path / "extended/fields.npy", mmap_mode="r", allow_pickle=False)
        require(raw.dtype == np.float32 and len(raw) == n, "Native M3 layout")
        for j in range(0, n, 32):
            block = raw[j : j + 32][:, cols]
            require(np.isfinite(block).all(), "Nonfinite M3")
            self.raw[offset + j : offset + j + len(block)] = block

    def finish(self, label, cases, lengths, guard, workers):
        train = label == "train220"
        require(
            train == (self.transform is None) and label in ("train220", "validation"),
            "M3 scale order",
        )
        if train:

            def blocks():
                for j in range(0, len(self.raw), 32):
                    guard()
                    yield self.raw[j : j + 32].swapaxes(0, 1)

            self.transform = stats.population(blocks())
            self.info.update(
                mean=self.transform.mean,
                std=self.transform.std,
                cells=len(self.raw) * int(np.prod(data.GRID)),
            )
        transform = self.transform
        starts = np.cumsum([0, *lengths[:-1]])

        def normalize(i):
            guard()
            raw = self.raw[starts[i] : starts[i] + lengths[i]]
            total = np.zeros(4)
            # Work backwards so the preceding frame is still unscaled at each chunk boundary.
            for end in range(len(raw), 0, -32):
                start = max(0, end - 32)
                lo = max(start, startup.SUPPORT)
                if lo < end:
                    diff = raw[lo:end].astype("f8") - raw[lo - 1 : end - 1]
                    total += np.square(diff).sum((0, 2, 3, 4))
                raw[start:end] = transform.apply(raw[start:end], 1)
            return total / ((len(raw) - startup.SUPPORT) * np.prod(data.GRID) * transform.std**2)

        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(normalize, range(len(cases))))
        self.info[label] = {c.sid: v for c, v in zip(cases, rows, strict=True)}
        self.raw.flush()
        del self.raw


def scales(info, arm):
    require(
        tuple(info["fields"]) == moment13.M3 and info["units"] == moment13.UNITS,
        "M3 transform identity",
    )
    mu, sd = (np.array(info[k], dtype=np.float64) for k in ("mean", "std"))
    require(
        mu.shape == sd.shape == (4,) and np.isfinite([mu, sd]).all() and (sd > 0).all(),
        "M3 transform",
    )
    sl = slice(arm.start, arm.stop)
    return stats.Transform(mu[sl], sd[sl], np.zeros(arm.count, dtype=bool))


class Host(e5_probe.Host):
    def __init__(self, path, device, arm):
        super().__init__(path, device, history=8)
        self.arm = arm
        self.m3 = torch.from_numpy(np.load(path / "m3.npy", mmap_mode="c", allow_pickle=False))
        require(
            self.m3.shape == (sum(self.sizes), 4, *data.GRID) and self.m3.dtype == torch.float32,
            "M3 cache shape",
        )
        self.buffers3 = {}
        info = json.loads((path.parent / "scales.json").read_bytes())["m3"]
        self.m3_info = info
        scale = scales(info, arm)
        self.contract = arm.contract | {
            "m3_mean": scale.mean.tolist(),
            "m3_std": scale.std.tolist(),
            "m3_cells": info["cells"],
        }

    def real(self, start):
        sl = slice(start, start + self.history + 1)
        return torch.cat((self.frames[sl], self.m3[sl, self.arm.start : self.arm.stop]), dim=1)

    def batch(self, ids, t, horizon=1):
        history, geo, ctrl, truth = super().batch(ids, t, horizon)
        positions, pad = e5_probe.offsets(self.sizes, ids, t, horizon, history=self.history)
        if not self.arm.feedback:
            positions = positions[:, self.history :]
        n = positions.size
        if n not in self.buffers3:
            self.buffers3[n] = torch.empty((n, 4, *data.GRID), pin_memory=True)
        buf = self.buffers3[n]
        torch.index_select(self.m3, 0, torch.from_numpy(positions.ravel()), out=buf)
        extra = buf.to(self.device).view(len(ids), -1, 4, *data.GRID)
        extra = extra[:, :, self.arm.start : self.arm.stop]
        if self.arm.feedback:
            observed = extra[:, : self.history]
            if pad.any():
                mask = torch.as_tensor(pad, device=self.device)[..., None, None, None, None]
                observed = observed.masked_fill(mask, 0)
            history = torch.cat((history, observed), dim=2)
        return history, geo, ctrl, torch.cat((truth, extra[:, -horizon:]), dim=2)
