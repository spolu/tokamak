"""Synthetic and reproducibility checks for E10-C8-D, no private data needed."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from e0.physics import CHARGE, MASS

from . import c8
from . import c8_drift as d
from . import c8_drift_check as audit
from . import c8_drift_fit as fit
from . import c8_drift_offset as offset
from . import c8_drift_score as score
from . import c8_phase_mean as mean
from . import c8_values as values


def test_signed_diamagnetic_velocity_uses_perpendicular_pressure_before_division():
    nx, ny, nz = 36, 24, 16
    a = np.ones((nx, ny, nz))
    dx, dy = 0.01, 0.002
    grid = values.Grid(dx, dy, 0.05, a, 2 * a, np.stack([a, 0 * a, a]))
    x = np.arange(nx)[:, None, None] * dx
    y = 2 * np.pi * np.arange(ny)[None, :, None] / ny
    n = 2e18
    frame = np.zeros((9, *a.shape))
    frame[8] = 700 * x
    for s, species in enumerate(("elc", "ion")):
        frame[s] = n * (1 + 1.25 * np.cos(y))
        frame[6 + s] = 2 * n * abs(CHARGE[species]) * (180 - 100 * x) / MASS[species]
    assert frame[0].min() < 0
    for order in ("native", "coarse", "fourth"):
        profiles, _ = d.profiles(frame, grid, order)
        np.testing.assert_allclose(profiles[0], 0.7, rtol=1e-10)
        np.testing.assert_allclose(profiles[1], 0.1, rtol=1e-10)
        np.testing.assert_allclose(profiles[2], -0.1, rtol=1e-10)
    np.testing.assert_allclose(audit.native(frame, grid), profiles, rtol=1e-10)
    frame[1, 35, :, 3] = 0
    with pytest.raises(ValueError, match="binormal mean"):
        d.profiles(frame, grid)


def test_fourth_order_is_exact_through_degree_four_without_wrap():
    x = np.arange(36) * 0.03
    for k in range(1, 5):
        np.testing.assert_allclose(d.derivative(x**k, 0.03, "fourth"), k * x ** (k - 1), atol=1e-12)
    a = x.copy()
    a[-1] = 1e6
    np.testing.assert_allclose(d.derivative(a, 0.03, "fourth")[:29], 1, atol=1e-12)


def test_null_recovers_resolved_shift_and_splits_real_nyquist():
    y = np.indices((36, 24, 16))[1]
    n = 1 + np.cos(2 * np.pi * y * 3 / 24) + np.sin(2 * np.pi * y * 4 / 24)
    for t in (1, 2):
        a, b = d.null(n, np.full((36, 16), 0.37), t)
        np.testing.assert_allclose(
            a, d.shift(d.ph.analytic(d.ph.average(n)), np.full((18, 8), 0.37 * t)), atol=1e-13
        )
        np.testing.assert_allclose(
            b, d.shift(d.density24(n), np.full((18, 8), 0.74 * t)), atol=1e-13
        )
    np.testing.assert_allclose(d.shift((-1.0) ** y, np.full((36, 16), 0.5)), 0, atol=1e-12)
    np.testing.assert_allclose(d.shift(n, np.ones((36, 16))), np.roll(n, 1, axis=1), atol=1e-12)


def test_modal_fit_matches_direct_circular_loss_and_gradient():
    rng = np.random.default_rng(815)
    z = rng.normal(size=(4, *d.hd.GRID)) + 1j * rng.normal(size=(4, *d.hd.GRID))
    shift = rng.normal(size=(18, 1, 8))
    label = d.shift(z, shift[:, 0] * 1.18)
    ref = mean.modal(z, label, shift)
    for j, s in enumerate((0.0, *mean.SCALES)):
        got = score.modal(z, label, s * shift[:, 0][None])
        np.testing.assert_allclose(got[:, 0], ref[:, j], atol=2e-11)
    x = rng.normal(size=(100, 4))
    c = rng.normal(size=(100, 5)) + 1j * rng.normal(size=(100, 5))
    b = rng.normal(size=4)

    def evaluate(k):
        return fit.objective(x, c, 1000, k)

    h = 1e-6
    fd = np.array([(evaluate(b + j)[0] - evaluate(b - j)[0]) / (2 * h) for j in np.eye(4) * h])
    np.testing.assert_allclose(fd, evaluate(b)[1], rtol=1e-6, atol=1e-6)


def test_coefficients_and_offsets_recover_synthetic_motion():
    rng = np.random.default_rng(26)
    x = rng.normal(size=(6, 78, 4)) * 0.2
    true = np.array([1.0, 1.0, 0.51, -0.08])
    phase = (x @ true)[..., None] * fit.WAVE
    weights = rng.random(phase.shape)
    cross = weights * np.exp(-1j * phase)
    b, err, _, _ = fit.estimate(x, cross, weights, "pressure")
    np.testing.assert_allclose(true, b, atol=1e-6)
    assert abs(err) < 1e-9
    target = np.array([-0.57, 0.22, 1.3, 5.99, -5.99])
    np.testing.assert_allclose(
        offset.optimum(np.exp(-1j * target[:, None] * fit.WAVE)), target, atol=1e-6
    )


def test_signed_pressure_public_tables():
    p = Path(__file__).resolve().parents[1] / "results/E10/c8/diamagnetic"

    def table(name):
        with (p / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    info = json.loads((p / "summary.json").read_bytes())
    assert info["checkpoint"] == c8.CHECKPOINT and info["pressure_passes"]
    assert info["phase_histories"] == 304 and info["edit_histories"] == 64
    assert info["max_resolved_error"] < 1e-10 and info["max_direct_rms"] < 5e-5
    assert info["min_mean_density"] > 0 and info["nonpositive"]["SOL"]["mean_pressure"][1] == 215
    audit_info = json.loads((p / "verification.json").read_bytes())
    assert audit_info["phase_checks"] == 9120 and audit_info["max_relative_loss_difference"] < 1e-10
    assert len(table("radial")) == 18 and len(table("edits")) == 10 * len(score.RULES)
    primary = [
        r
        for r in table("paired")
        if r["rule"] == "pressure"
        and r["reference"] in ("legacy", "gain")
        and r["region"] == "all"
        and r["us"] == "2"
        and r["metric"] in ("phase", "density_mse")
    ]
    assert len(primary) == 4 and all(int(r["wins"]) == 16 and float(r["gain"]) > 0 for r in primary)
    assert all(
        int(r["beats_measured"]) == 0
        for r in table("resolution")
        if r["data"].startswith("pure") and r["rule"] == "half" and r["region"] == "all"
    )
