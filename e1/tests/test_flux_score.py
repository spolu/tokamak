"""Synthetic tests for finite-time budgets, eligibility, and signed wave scores."""

import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.flux import budget, origin, run, score
from gyrofluid.spatial import cases


def test_exact_phase_and_rms():
    z = np.arange(24) * np.pi / 12
    wave = np.broadcast_to(np.cos(11 * z)[None, :, None], (36, 24, 16))
    v = score.mode(3 + wave)
    u = v * 1j
    info = score.endpoint(u, v, u, 2j * v, v)
    assert info["rms"] == pytest.approx(2**-0.5)
    assert info["x0_share"] == pytest.approx(1 / 36)
    assert info["x01_rel_l2"] == pytest.approx(np.sqrt(5) / 2)
    assert info["cosine"] == pytest.approx(0)
    assert info["coherence"] == pytest.approx(1)
    assert info["phase_deg"] == pytest.approx(90)
    assert info["persistence_cosine"] == pytest.approx(1)
    assert score.wave(info) == 0


def test_corner_derivative_and_trace_product():
    s = cases._basis()[1:4].T
    x, y, z = (s * np.array(start.STEP) / (2 * np.sqrt(3))).T
    f = x * y + 2 * y * z + 3 * z * x + 4 * x * y * z
    df = np.stack(
        (y + 3 * z + 4 * y * z, x + 2 * z + 4 * x * z, 2 * y + 3 * x + 4 * x * y), axis=-1
    )
    np.testing.assert_allclose(origin.gradient(f), df, atol=2.0e-15)
    for axis in range(3):
        a = s[:, axis]
        for side in (-1, 1):
            v = origin.trace(a, axis, side)
            np.testing.assert_allclose(v, side * np.sqrt(3))
            np.testing.assert_allclose(v * v - origin.trace(a * a, axis, side), 2.0)


def test_budget_layout():
    y = np.arange(24) * np.pi / 12
    raw = np.zeros(budget.SHAPE)
    raw[3, 1, 7, :, 22] = 5 - np.sin(11 * y)
    a = budget.harmonic(raw)
    assert a.shape == (11, 2, 16, 51)
    assert a[3, 1, 7, 22] == pytest.approx(1j / np.sqrt(2))
    with pytest.raises(ValueError):
        budget.harmonic(raw[:-1])


def test_projections_and_telescoping_share():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 16)) + 1j * rng.normal(size=(2, 16))
    raw = rng.normal(size=(11, 2, 16, 51)) + 1j * rng.normal(size=(11, 2, 16, 51))
    raw[..., -1] = raw[..., :-1].sum(-1)
    change = raw[1:].sum(0)
    b = a + change[..., -1]
    assert budget.closure(a, b, change)["closed"] == 1
    assert budget.closure(a, b + 1, change)["closed"] == 0
    rows, times, split = budget.profile(a, b, b - a, raw)
    assert split[:-1].sum() == pytest.approx(budget.fraction(b) - budget.fraction(a))
    assert times[-1]["x0_pair_share"] == pytest.approx(budget.fraction(b))
    for r in rows:
        if r["term"] == 50:
            assert r["kinetic_re"] == pytest.approx(1) and abs(r["kinetic_im"]) < 1.0e-12
    diff = budget.improvement(b, a, b, change, np.zeros_like(change))
    assert diff[:-1].sum() == pytest.approx(score.norm_error(a, b) ** 2)


def test_recovery_requires_two_metrics_and_two_steps():
    v = np.ones((36, 16), complex)
    rows = []
    vectors = {}
    for s in run.ARMS:
        for step in score.STEPS:
            r = {
                "scheme": s,
                "sub": step,
                "full": 1,
                "touched": 0,
                "closed": 1,
                "rms": 0.1,
                "gain_over_old": 1.0,
                "old_cosine": 1.0,
                "x0_share": 0.5,
                "share_error": 0.1,
                "x01_rel_l2": 0.25,
                "gain": 2.0,
                "gain_ratio": 1.0,
                "cosine": 0.8,
                "persistence_cosine": 0.78,
            }
            if s == "N":
                r.update(x0_share=0.25, share_error=0.35, x01_rel_l2=0.5)
            if s == "O":
                r.update(x01_rel_l2=0.6)
            if s == "X" and step == 2000:
                r.update(touched=1)
            if s == "Y" and step == 1000:
                r.update(full=0)
            if s == "B":
                r.update(persistence_cosine=0.8)
            if s == "M" and step == 1000:
                r.update(gain=2.3)
            rows.append(r)
            vectors[s, step] = v
    raw, contrasts = score.compare(rows, vectors)
    d = {r["scheme"]: r for r in raw}
    assert d["I"]["recovery"] == d["I"]["material"] == 1
    assert d["O"]["material"] == 1 and d["O"]["recovery"] == 0
    assert d["X"]["recovery"] is None and d["Y"]["recovery"] is None
    assert d["B"]["wave"] == d["M"]["wave"] == 0
    assert len(contrasts) == 4
    broken = [r for r in rows if not (r["scheme"] == "N" and r["sub"] == 1000)]
    raw, _ = score.compare(broken, vectors)
    assert all(r["recovery"] is None for r in raw)
    assert next(r for r in raw if r["scheme"] == "I")["wave"] == 1
