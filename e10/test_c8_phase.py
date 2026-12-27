"""Synthetic and aggregate checks of E10-C8-P; no checkpoint or private fields."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from . import c8
from . import c8_phase as ph
from . import c8_phase_check as check
from . import c8_phase_edit as edit
from . import c8_phase_law as law
from . import c8_phase_mean as mean
from . import c8_values as v


def test_drift_sign_area_average_and_analytic_wave():
    x = np.arange(36)[:, None, None] * 0.01
    y = 2 * np.pi * np.arange(24)[None, :, None] / 24
    z = np.arange(16)[None, None, :] * 0.2
    a = np.ones((36, 24, 16))
    geom = v.Grid(0.01, 2 * np.pi / 24, 0.2, a, 2 * a, np.stack([a, 0 * a, a]))
    phi = 7 * x + np.sin(y) + z
    xy, xyz = ph.drift(phi, geom, np.stack([0 * a, 0 * a, 2 * a]))
    np.testing.assert_allclose(xy, xyz[:2], atol=1e-16)
    np.testing.assert_allclose(xy, check.reference(phi, geom), atol=1e-16)
    np.testing.assert_allclose(xy[1], 1e-6 * 14 / geom.dy, rtol=1e-12)
    assert xy[0, 0, 0, 0] < 0
    wave = 2 * np.pi * law.IY / 12
    np.testing.assert_allclose(ph.analytic(5 + np.cos(wave)), np.exp(1j * wave), atol=1e-14)


def test_transport_and_backtrace_extrapolate_without_radial_wrap():
    x, y, z = law.IX, law.IY, law.IZ
    d = np.random.default_rng(815).uniform(-1.5, 1.5, size=(3, *x.shape))
    field = (x + 5 * z + 2) * np.exp(2j * np.pi * y * 4 / 12)
    expected = (x - d[0] + 5 * (z - d[2]) + 2) * np.exp(2j * np.pi * (y - d[1]) * 4 / 12)
    np.testing.assert_allclose(law.advect(field, d), expected, atol=2e-12)
    np.testing.assert_allclose(law.advect(field, d[:2]), check.direct(field, d[:2]), atol=2e-12)
    d[1] = 0
    np.testing.assert_allclose(law.advect(field, d, linear=True), law.advect(field, d), atol=2e-12)


def test_symmetric_nyquist_and_circular_loss_at_wrap_and_zero():
    z = (-1.0) ** law.IY
    d = np.zeros((2, *z.shape))
    d[1] = 0.5
    np.testing.assert_allclose(law.advect(z, d), 0, atol=1e-14)
    a = np.exp(1j * (np.pi - 0.01)) * np.ones_like(z)
    b = 3 * np.conj(a)
    loss = law.losses(a, b, np.stack([a, 3 * a, b]))
    np.testing.assert_allclose(loss[:2, 0], 3 * (1 - np.cos(0.02)), atol=1e-14)
    np.testing.assert_allclose(loss[2], 0, atol=1e-14)
    assert np.isfinite(law.losses(a, 0 * b, np.stack([a, b]))).all()
    assert law.unit(np.zeros(2, dtype=complex)).tolist() == [1, 1]


def test_phase_rotation_edits_restore_exact_translation():
    d = np.zeros((2, *law.IY.shape))
    d[1] = 0.27

    def wave(t):
        return np.exp(2j * np.pi * 2 * (law.IY - t * 0.27) / 12)

    cur, old, prior = 3 * wave(1), 2 * wave(0), wave(-1)
    z = np.stack([cur, old, prior])
    a, b = edit.split(cur, old)
    np.testing.assert_allclose(a + b, old - cur, atol=1e-12)
    np.testing.assert_allclose((a * b.conj()).real, 0, atol=1e-14)
    controls = edit.edits(z, d, 1.25)
    np.testing.assert_allclose(controls["physical"], old, atol=1e-14)
    np.testing.assert_allclose(controls["previous"], old, atol=1e-14)
    np.testing.assert_allclose(abs(controls["no_rotation"]), abs(old), atol=1e-14)
    np.testing.assert_allclose(abs(controls["no_amplitude"]), abs(cur), atol=1e-14)
    assert np.linalg.norm(controls["reverse"] - old) > 1


def test_direct_modal_prediction_and_selection_guard():
    rng = np.random.default_rng(19)
    z = rng.normal(size=(4, *ph.hd.GRID)) + 1j * rng.normal(size=(4, *ph.hd.GRID))
    d = np.ones((18, 1, 8))
    target = np.roll(z, 1, axis=-2)
    scores = mean.modal(z, target, d)
    assert scores.shape == (3, 3, 4, 5)
    assert scores[:, 1].max() < 1e-18 and scores[:, 2].min() > 0
    with pytest.raises(ValueError, match="Pilot only"):
        law.selection({"loss": np.zeros((16, 19, 3, 21, 4, 3))})


def test_frozen_phase_report():
    root = Path(__file__).resolve().parents[1] / "results/E10/c8/phase"
    info = json.loads((root / "summary.json").read_bytes())
    assert info["axes"] == ph.PILOT and info["checkpoint"] == c8.CHECKPOINT
    assert info["pilot_speed"] == 1.25 and info["validation_runs"] == 16
    assert info["direct_rms_max"] < 5e-5 and info["zero_tokens"] == info["undefined_rotations"] == 0
    verification = json.loads((root / "verification.json").read_bytes())
    assert verification["max_relative_error"] < 1e-10 and verification["comparisons"] == 4560

    def table(name):
        with (root / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    assert len(table("prediction")) == len(ph.REGIONS) * len(ph.LABELS) * len(law.RULES)
    assert len(table("modes")) == 3 * 4 * 2 * 5
    assert len(table("profiles")) == 3 * 4 * 10
    assert len(table("edits")) == (len(edit.NAMES) + len(mean.PROFILE)) * 10
    assert all(
        int(r["wins"]) == 16
        for r in table("prediction")
        if r["rule"] == "physical" and r["signal"] == "pair"
    )
