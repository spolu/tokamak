"""Synthetic decisions, missing controls and conserved two-cell sums."""

import numpy as np
import pytest

from gyrofluid.drift import phase, run, transport
from gyrofluid.flux import budget, pair, score


def fixture():
    z = np.arange(16)
    u = np.exp(1j * z)[None, :] * np.ones((36, 1))
    u[1] *= -0.6
    n = u.copy()
    n[1] *= 3
    rows = []
    vectors = {}
    for sub in phase.STEPS:
        for arm in run.ARMS:
            v = n if arm != "Z" else u
            row = {
                "scheme": arm,
                "sub": sub,
                "full": 1,
                "closed": 1,
                "touched": 0,
            } | score.endpoint(u, v, u, u, n)
            phase.channels(row, v, u, n)
            rows.append(row)
            vectors[arm, sub] = v
    return rows, vectors


def test_cell_recovery_not_persistence():
    rows, vectors = fixture()
    r, t = phase.endpoints(rows, vectors)
    assert r[1]["primary"] == r[1]["robust"] == r[1]["radial"] == 1
    assert r[1]["wave"] == 0
    assert r[0]["primary"] is None
    assert r[2]["primary"] == r[2]["positive"] == 0
    assert t[0]["interaction"] == pytest.approx(2)
    assert t[0]["larger"] == "neither"


@pytest.mark.parametrize(
    "bad",
    [{"touched": 1}, {"closed": 0}, {"full": 0}, {"old_c_cosine": 0.99}, {"gain_over_old": 1.02}],
)
def test_bad_control(bad):
    rows, vectors = fixture()
    rows[0].update(bad)
    r, t = phase.endpoints(rows, vectors)
    assert all(v["paired"] == 0 and v["primary"] is None for v in r)
    assert t[0]["larger"] is None


def test_doses():
    rows, vectors = fixture()
    for r in rows:
        r["q"] = {"N": 0, "H": 0.05, "L": -0.01, "T": 0.01, "R": -0.01}.get(r["scheme"], 0.4)
    del vectors["Z", 1000]
    rows.pop(1)
    r, t = phase.endpoints(rows, vectors)
    assert r[1]["complete"] == 0 and r[1]["primary"] is None
    assert t[0]["interaction"] is None and t[0]["larger"] == "mean"
    assert t[0]["mean_centered"] == pytest.approx(0.03)
    for v in rows:
        if v["sub"] == 2000 and v["scheme"] == "H":
            v["q"] = -0.07
    assert phase.endpoints(rows, vectors)[1][0]["larger"] == "neither"


def test_channel_projection():
    rg = np.random.default_rng(411)
    a = rg.uniform(size=(2, 16)) + 2j
    bins = np.zeros(budget.SHAPE[:3] + (51,), complex)
    split = np.zeros(bins.shape[:-1] + (4,), complex)
    split[1:] = rg.normal(size=split[1:].shape) * 0.02j
    bins[1:, ..., 25] = split[1:].sum(-1)
    bins[1:, ..., 16] = rg.normal(size=(10, 2, 16)) * 0.1
    bins[1:, ..., -1] = bins[1:, ..., :50].sum(-1)
    b = a + bins[1:, ..., -1].sum(0)
    rows = list(transport.charges({}, a, b, b - a, bins, split))
    assert len(rows) == 55
    for k in ("c_re", "d_re", "c_im", "d_im", "common_bias"):
        assert rows[25][k] == pytest.approx(sum(r[k] for r in rows[51:]))
    assert rows[50]["c_re"] == pytest.approx(1) and rows[50]["d_re"] == pytest.approx(1)
    assert rows[50]["common_bias"] + rows[50]["seed_bias"] == pytest.approx(
        pair.share(*pair.split(b)) - 0.5
    )
    data = list(transport.history({}, a, b, (a, b), bins, [0.000008, 0.000010], 1000))
    assert len(data) == 11 and all(r["kinetic_q"] is None for r in data[1:-1])
    assert data[-1]["q"] == pytest.approx(data[-1]["kinetic_q"])
