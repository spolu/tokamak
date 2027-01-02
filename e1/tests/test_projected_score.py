"""Synthetic endpoint, probe, channel and temporal allocation checks."""

import numpy as np
import pytest

from gyrofluid.projected import budget, field, probe, reference, score, shape


def random(seed=7):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(36, 16, 8)) + 1j * rng.normal(size=(36, 16, 8))


def make():
    target = random()
    start = target * 0.01j
    original = target * 0.6
    states = {}
    rows = []
    tables = {"radial": [], "faces": [], "modes": []}
    for sub in score.STEPS:
        for arm in "NP":
            end = target if arm == "P" else original
            states[arm, sub] = end
            r = score.snapshot(
                {"sub": sub, "scheme": arm}, start, end, (start, target), original, original, tables
            )
            rows.append(r | {"full": 1, "active": 1, "touched": 0, "closed": 1})
    return rows, states


def test_orthogonality_and_phase():
    v = random()
    pairs = score.vectors(v)
    np.testing.assert_allclose(
        sum(np.linalg.norm(pairs[n]) ** 2 for n in pairs if "_" in n), np.linalg.norm(v[:2]) ** 2
    )
    np.testing.assert_array_equal(pairs["joint"][1], (v[0, :, 4] - v[1, :, 4]) / np.sqrt(2))
    r = score.metric(v, v, v, 1j * v)
    assert r["phase_deg"] == pytest.approx(90.0) and r["cos"] == pytest.approx(0.0)
    assert r["rel"] == pytest.approx(np.sqrt(2))


def test_gate_and_motion():
    rows, states = make()
    paired, results = score.compare(rows, states)
    assert results[1]["primary"] == results[1]["material"] == results[1]["wave"] == 1
    assert paired[0]["joint_improvement"] == pytest.approx(1.0)
    rows[1]["joint_rel"] = rows[0]["joint_rel"] * 0.91
    assert score.compare(rows, states)[1][1]["primary"] == 0
    rows[1]["joint_rel"] = rows[0]["joint_rel"] * 0.90
    rows[1]["pair_rel"] = rows[0]["pair_rel"]
    assert score.compare(rows, states)[1][1]["primary"] == 0
    rows[1]["pair_rel"] = 0.0
    rows[1]["mean_hold_cos"] = rows[1]["mean_cos"]
    assert score.compare(rows, states)[1][1]["wave"] == 0


@pytest.mark.parametrize(
    "bad", [{"touched": 1}, {"active": 0}, {"closed": 0}, {"replicated": 0}, {"resolved": 0}, None]
)
def test_unresolved(bad):
    rows, states = make()
    if bad:
        rows[0].update(bad)
    else:
        del states["N", 1000]
        rows.pop(0)
    _, results = score.compare(rows, states)
    assert all(r["paired"] == 0 and r["primary"] is None and r["wave"] is None for r in results)


def test_odd_response_guards():
    rows = [
        {
            "scheme": s,
            "sub": t,
            "factor": f,
            "eligible": 1,
            "primary_ratio": 1.0,
            "primary_cos": 0.9999,
            "old_eligible": 1,
            "old_ratio": 1.0,
            "old_cos": 1.0,
            "p_over_n": 1.5,
        }
        for s in "NP"
        for f, t in probe.probes.SETTINGS
    ]
    assert probe.judge(rows)["class"] == "comparable"
    for r in rows:
        r["p_over_n"] = 10.0
    assert probe.judge(rows)["class"] == "large increase"
    rows[0]["old_ratio"] = 0.98
    assert probe.judge(rows)["class"] == "unresolved"
    rows[0]["old_ratio"] = 1.0
    rows[-1]["primary_cos"] = 0.989
    assert probe.judge(rows)["class"] == "unresolved"


def test_integral_channels_and_fraction():
    v = random()
    end = random(8)
    delta = end - v
    h = np.zeros(reference.POLYNOMIAL, complex)
    a = np.zeros(reference.COUPLING, complex)
    h[0, ..., 59] = 100.0
    h[1:, ..., 25] = delta[:2] / 10
    h[1:, ..., 59] = h[1:, ..., 25]
    for i, (name, (ch, j)) in enumerate(budget.TARGETS.items()):
        x = score.vectors(delta)[name]
        a[1:, :, ch, j, 1 - ch, 4 if i == 0 else 1] = x / 10
    assert score.closure(h, delta[:2])["closed"] == 1
    h[2, 0, :, 1, 59] += 1.0e-3
    assert not score.closure(h, delta[:2])["closed"]
    h[2, 0, :, 1, 59] = h[2, 0, :, 1, 25]
    tables = {
        key: []
        for key in ("terms", "processes", "links", "coupling", "shape", "bins", "allocations")
    }
    budget.integrated({}, h, a, (v, end), end, None, tables)
    assert len(tables["terms"]) == 120 and len(tables["coupling"]) == 32
    for r in tables["links"]:
        assert r["residual"] < 1.0e-14 and r["increment_re"] == pytest.approx(1)
    shape.allocate({}, v, h, budget.GROUPS, tables)
    for k, i, j in [("even", 0, 1), ("odd", 2, 4)]:

        def facing(q, i=i, j=j):
            u = q[:2, :, i]
            b = q[:2, :, j] * np.sqrt(3)
            lo = u - b
            hi = u + b
            return np.linalg.norm([hi[0], lo[1]]) ** 2 / np.linalg.norm([lo, hi]) ** 2

        for blocks in (1, 2, 5, 10):
            total = sum(
                r["sum"]
                for r in tables["allocations"]
                if r["blocks"] == blocks and r["parity"] == k
            )
            assert total == pytest.approx(facing(end) - facing(v))


def test_rate_axes():
    rng = np.random.default_rng(42)
    geo = np.ones((2, 16, 8, 20))
    phi = np.broadcast_to(reference.BASIS[1], (2, 16, 24, 8)).copy() * 0.001
    phi[1] *= -1
    n = rng.normal(size=(1, 16, 24, 1)) * reference.BASIS[1] + 1.0
    n = np.repeat(n, 2, axis=0)
    r = field.quantities(geo, n, phi)
    assert r["opposite_xy_us"].shape == r["common_x_us"].shape == (16,)
    assert abs(r["opposite_xy_us"]).max() > 0.01
    np.testing.assert_allclose(r["common_x_us"], 0.0, atol=1.0e-12)
    assert len(r) == 13


def test_facing_ends():
    a = random()[:2, :, 0]
    b = np.array([[1], [-1]]) * a / np.sqrt(3)
    assert shape.fraction(a, b)[0] == pytest.approx(1.0)
    assert shape.fraction(a, -b)[0] == pytest.approx(0.0)
    _, y = shape.weights(a, b, a, -b)
    assert np.vdot(y, -2 * b).real == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        shape.fraction(0 * a, 0 * b)
