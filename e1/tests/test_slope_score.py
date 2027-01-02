"""Synthetic orthogonality, accounting, controls and endpoint policies."""

import numpy as np
import pytest

from gyrofluid.slope import effects, ledger, run, score
from gyrofluid.spatial import cases


def test_modes():
    rng = np.random.default_rng(42)
    cells = rng.normal(size=(9, 36, 24, 16, 8))
    v = cells[0].swapaxes(1, 2) @ cases._basis()
    model = score.field(v)
    native = score.native(cells)
    for a, b in zip(model, native, strict=True):
        np.testing.assert_allclose(a, b, atol=1.0e-14)
    t = ledger.tests(v[:2])
    h = ledger.harmonic(t)[..., 1:]
    np.testing.assert_allclose(np.linalg.norm(h), 2 * np.linalg.norm(model[1]))
    other = (model[0] * 1j, model[1] * 1j)
    r = score.comparison(model, model, (model, other), model)
    for k in ("mean", "slope", "y"):
        assert r[k + "_phase_deg"] == pytest.approx(90.0)
        assert r[k + "_cos"] == pytest.approx(0.0)
        assert r[k + "_rel"] == pytest.approx(np.sqrt(2.0))


def fixture():
    rng = np.random.default_rng(925)
    target = (rng.normal(size=(36, 16)) + 1j, rng.normal(size=(2, 16, 4)) + 1j)
    seed = tuple(v * 1.0j / 100 for v in target)
    old = tuple(0.6 * v for v in target)
    rows = []
    states = {}
    for req in run.PANEL:
        arm, t = req[-2:]
        v = target if arm == "A" else old
        data = {
            "scheme": arm,
            "sub": t,
            "touched": 0,
            "closed": 1,
            "full": 1,
            "active": 1,
            "common_rate_rel": 0.0 if arm == "A" else 0.5,
        }
        rows.append(data | score.comparison(seed, v, (seed, target), old))
        states[arm, t] = v
    return rows, states, target[1]


def test_hit():
    d = list(score.decisions(*fixture()))
    assert d[0]["primary"] is None
    assert d[1]["primary"] == d[1]["dominant"] == d[1]["wave"] == d[1]["rate_better"] == 1
    assert d[2]["primary"] == d[2]["material"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"touched": 1},
        {"active": 0},
        {"closed": 0},
        {"slope_old_cos": 0.998},
        {"y_old_gain_ratio": 0.95},
    ],
)
def test_invalid_control(bad):
    rows, states, target = fixture()
    rows[0].update(bad)
    for r in score.decisions(rows, states, target):
        assert not r["paired"] and r["primary"] is None and r["wave"] is None


def test_missing():
    rows, states, target = fixture()
    rows.pop()
    del states["Z", 1000]
    d = list(score.decisions(rows, states, target))
    assert d[1]["primary"] == 1 and d[1]["dominant"] is None
    assert d[-1]["complete"] == 0 and d[-1]["primary"] is None


def test_ledger_closure():
    v = np.zeros(ledger.SHAPE, complex)
    v[1:, :, :, 1:, 25] = 0.1j
    v[1:, :, :, 1:, 58] = -0.01j
    v[1:, :, :, 0, 8] = 0.2
    v[..., 59] = v[..., :59].sum(-1)
    v[0] = 10 * v[1]
    ledger.check(v, "A")
    m = np.ones((36, 16), complex)
    q = np.ones((2, 16, 4), complex)
    m1 = m.copy()
    m1[:2] += 2
    s = q.copy()
    s[..., 0] += 0.9j
    assert effects.close(v, (m, q), (m1, s))["closed"] == 1
    assert effects.close(v, (m, q), (m1, s * 2))["closed"] == 0
    rows = list(effects.term_rows({}, v, q, s, (q, 2 * s)))
    assert len(rows) == 60
    assert rows[-1]["error_re"] + rows[-1]["seed_error_re"] == pytest.approx(1)
    h = list(effects.history({}, v, (m, q), (m1, s), [8e-6, 10e-6]))
    assert len(h) == 11 and h[-1]["time_us"] == pytest.approx(10)
    groups = list(effects.combine({}, v, s, 2 * s))
    assert sum(row["all_re"] for row in groups) == pytest.approx(rows[-1]["final_re"])
