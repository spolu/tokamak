"""Synthetic full path: two species, time jitter, mapped kinetic and auxiliary streams."""

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from e0 import export as ex
from e0.physics import EV, MASS, moments


def dg(shape, x):
    a = np.zeros((*shape, 8))
    a[..., 0] = np.sqrt(8) * x
    return a


class Example:
    def __init__(self, path, temp=None, *, extension=False, validation=False, prefix=None):
        assert not extension and not validation and prefix is None
        self.row = {"id": "00192", "kappa": 1.7, "delta": -0.6, "power_MW": 0.1}
        self.marker = {"id": "00192"}
        self.space = (2, 4, 3)
        self.grid = [np.arange(n + 1, dtype=float) for n in self.space]
        self.vel = [np.linspace(-1, 1, 13), np.linspace(0, 1, 9)]
        self.map = np.zeros((12, 8, 4))
        self.map[..., 0] = np.sqrt(2) * (-1 + (np.arange(12)[:, None] + 0.5) / 6)
        self.map[..., 1] = 1 / (6 * np.sqrt(6))
        self.map[..., 2] = np.sqrt(2) * 1e-18
        self.f = np.zeros((*self.space, 12, 8, 48))
        self.f[..., 0] = np.sqrt(32) * 1e-12
        self.arrays = {k: np.tile(dg(self.space, 1.0), c) for k, c in ex.GEO.items()}
        self.arrays["bmag"] = dg(self.space, 1.1)
        self.arrays["field"] = dg(self.space, np.broadcast_to(np.arange(4)[None, :, None], self.space))
        for s in ex.SPECIES:
            vals = moments(
                self.f,
                self.map,
                (1 / 6, 1 / 8),
                self.arrays["bmag_corn"],
                self.arrays["jacobgeo"],
                MASS[s],
            )
            for k, native in vals.items():
                self.arrays[s + "_" + k] = native
            for key in ("M2", "M3par", "M3perp"):
                self.arrays[s + "_" + key] = dg(self.space, 2 if key == "M2" else 4e39)
            for key in ("HamiltonianMoments", "source_HamiltonianMoments"):
                self.arrays[s + "_" + key] = np.tile(dg(self.space, 1.0), 3)
        self.layouts = {
            k: {
                "cells": self.space,
                "type": 1,
                "lower": [],
                "upper": [],
                "basis": "serendipity",
                "order": 1,
            }
            for k in self.arrays
        }
        self.layouts["field_energy"] = {"type": 2}
        self.layouts["elc"] = {"type": 1, "cells": self.f.shape[:-1]}
        self.times = {i: i * 2e-6 for i in range(6)}
        self.revisions = {i: "75c25360e3de" if i < 3 else "6362e2a19fa5" for i in self.times}
        self.clocks = {k: self.times for k in self.arrays}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def inventory(self):
        return self.layouts

    def check(self):
        return self.times, {0: 0.0, 5: 10e-6}, {}

    def read(self, key, frame=None):
        if key.endswith("_mapc2p_vel"):
            return self.vel, self.map
        if key == "field_energy":
            return [np.arange(10) * 2e-8], np.ones((10, 1))
        if key in ex.SPECIES:
            return self.grid + self.vel, self.f
        return self.grid, self.arrays[key]


def test_restarted_series():
    # The intermediate 4.1 and 5.2 samples must not survive the rewind to 3.9.
    times = np.array([0, 0, 1, 2, 3, 4.1, 5.2, 3.9, 4, 5, 5, 6.0])
    mask = ex.latest_branch(times)
    assert np.flatnonzero(mask).tolist() == [1, 2, 3, 4, 7, 8, 10, 11]
    assert np.all(np.diff(times[mask]) > 0)
    with pytest.raises(ValueError):
        ex.latest_branch([2, 1])
    with pytest.raises(ValueError):
        ex.latest_branch([1, float("nan")])


def test_bundle(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "Archive", Example)
    source = Path("00192.tar")

    def preflight(archive, clocks):
        root = tmp_path / "00192.partial"
        assert (root / "catalog.json").is_file() and (root / "core/geometry.npz").is_file()
        assert not (root / "kinetic/distribution.npy").exists()
        assert archive.row["id"] == "00192"

    ex.export(source, tmp_path, before_reduce=preflight)
    dst = tmp_path / "00192"
    rpt = json.loads((dst / "report.json").read_text())
    assert len(rpt["exports"]) == 3
    for name in ("core", "extended", "kinetic"):
        index = json.loads((dst / name / "index.json").read_text())
        assert index["revision"] == [
            "75c25360e3de" if i < 3 else "6362e2a19fa5" for i in index["frame"]
        ]
    for label, b in rpt["exports"].items():
        assert ex.bundle(dst / label) == b
    x = np.load(dst / "core/fields.npy")
    f = np.load(dst / "kinetic/distribution.npy")
    assert x.shape == (6, 9, 2, 4, 3) and f.shape == (2, 2, 2, 4, 3, 12, 8)
    assert_allclose(f, 1e-12, rtol=1e-6)
    assert_allclose(x[:, 6:8], 1e-18 / EV, rtol=1e-6)
    assert_allclose(x[:, 8, 0, :, 0], np.tile(np.arange(4), (6, 1)), atol=1e-6)
    extended = np.load(dst / "extended/fields.npy")
    assert extended.shape == (6, 32, 2, 4, 3)
    labels = json.loads((dst / "extended/index.json").read_text())["fields_component_units"]
    assert_allclose(extended[:, labels.index(["elc_M3par", 0, "10^30 s^-3"])], 4e9)
    recon = json.loads((dst / "reconstruction.json").read_text())
    assert not recon["missing_comparisons"]
    assert all(max(err for frame, err in vals) < 1e-10 for vals in recon["relative_DG_L2"].values())
    with pytest.raises(FileExistsError):
        ex.export(source, tmp_path)
    with pytest.raises(ValueError):
        ex.export(Path("00008.tar"), tmp_path)
