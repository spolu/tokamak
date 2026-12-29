import numpy as np
import pytest
from e0.physics import EV, MASS

from gyrofluid import balance as b
from gyrofluid import experiment as ex
from gyrofluid import scores


def slab():
    arr = np.ones((36, 24, 16))
    return {
        "jacobgeo": arr,
        "bmag": arr * 2,
        "b_i": np.stack((0 * arr, 0 * arr, arr)),
        "x": np.linspace(0, 0.12, 37),
        "y": np.linspace(0, 0.18426927174562848, 25),
        "z": np.linspace(-np.pi, np.pi, 17),
    }


@pytest.mark.parametrize("order", [2, 4])
def test_drifts(order):
    geo = slab()
    x = geo["x"][:-1, None, None] * geo["jacobgeo"]
    z = geo["z"][None, None, :-1] * geo["jacobgeo"]
    y = np.sin(np.arange(24)[None, :, None] * np.pi / 12) * geo["jacobgeo"]
    # Slab with B varying radially, phi=x: v_y=1/B and v_gradB,y=T/(s B²).
    geo["bmag"] += x
    chart = b.Chart(geo, order)
    terms = chart.rates(y, 3 * z, 0 * y, 4 * y, -1, chart.electric(x))
    np.testing.assert_allclose(terms["E"], -chart.diff(y, 1) / chart.b, atol=1e-10)
    np.testing.assert_allclose(terms["S"], -3, atol=1e-10)
    np.testing.assert_allclose(terms["G"], 4 * chart.diff(y, 1) / chart.b**2, atol=1e-10)
    np.testing.assert_array_equal(terms["C"], 0)


def test_field_line_transform():
    # An allowed oblique wave with +1 winding after untwisting; open cosine mode.
    a = 0.23018279736
    q = 1.2 + 1.4 * ((a + 11.5 / 300 - 0.04) / a) ** 2
    z = (np.arange(16) + 0.5) * np.pi / 8
    arg = 2 * np.pi * np.arange(24)[:, None] / 24 + (5 - 1.5 * q) * z
    temp = np.zeros((36, 24, 16))
    temp[11] = np.cos(arg)
    temp[12:] = np.cos(z / 2)
    h = b.hilbert(temp)
    np.testing.assert_allclose(h[11], np.sin(arg), atol=1e-8)
    np.testing.assert_allclose(h[12, 0], np.sin(z / 2), atol=1e-12)
    np.testing.assert_array_equal(h[:11], 0)


@pytest.mark.parametrize("s", [0, 1])
def test_maxwellian_flux_and_charge(s):
    chart = b.Chart(slab(), 2)
    fields = np.zeros((3, 9, 36, 24, 16))
    measured = np.zeros((3, 4, 36, 24, 16))
    n, u, t = 2e19, 17000, 50
    mass = MASS[("elc", "ion")[s]]
    fields[:, s] = n
    fields[:, s + 2] = n * u
    fields[:, s + 6] = 2 * EV / mass * n * t
    measured[:, 2 * s + 1] = fields[:, s + 6] * u / 1e30
    (_, _, _), (_, mu, terms), (_, heat, _) = b.species(
        fields, chart, s, chart.electric(fields[:, 8]), measured
    )
    np.testing.assert_allclose(mu, n * t / 2)
    np.testing.assert_allclose(heat / (n * t * u), 0, atol=1e-14)
    np.testing.assert_allclose(terms["M3"], 0, atol=1e-9)


def test_causality_and_rotation():
    chart = b.Chart(slab(), 4)
    # Translation by 3 y cells in 2 microseconds, arbitrary waveform including Nyquist.
    prev = np.random.default_rng(42).normal(size=(36, 24, 16))
    state = np.array([np.roll(prev, i * 3, 1) for i in range(3)])
    speed = np.full((3, 36, 1, 16), 3 * chart.step[1] / b.DT)
    factor = ex.phase(b.DT * speed, 24 * chart.step[1])

    def forecast(x):
        terms = dict.fromkeys("SCG", np.zeros_like(x))
        terms["E"] = -speed * chart.diff(x, 1)
        return ex.moving(x, terms, chart, speed, factor, ())

    correct = forecast(state)
    np.testing.assert_allclose(correct["target"], correct["rotate"], atol=1e-12)
    for key in ("lag", "R", "old"):
        np.testing.assert_allclose(correct[key], 0, atol=1e-12)
    state[-1] *= -100
    changed = forecast(state)
    for key in correct.keys() - {"target"}:
        np.testing.assert_array_equal(correct[key], changed[key])
    assert np.any(correct["target"] != changed["target"])


def test_unconnected_corner_cannot_affect_any_scored_component():
    chart = b.Chart(slab(), 4)
    state = np.random.default_rng(413).normal(size=(3, 9, 36, 24, 16))
    state[:, :2] += 5
    electric = chart.electric(state[:, 8])

    def design():
        speed = b.avg(electric[0][1])
        factor = ex.phase(b.DT * speed, 24 * chart.step[1])
        return list(ex.designs(state, chart, 1, electric, speed, factor, None))

    before = design()
    state[:, 1, 35, :, 15] = -1e-4
    after = design()
    for (_, _, a), (_, _, c) in zip(before, after, strict=True):
        for k in a:
            np.testing.assert_array_equal(a[k][:, 2:-2, :, 2:-2], c[k][:, 2:-2, :, 2:-2])
    state[:, 1, 33, :, 15] = -1e-4
    with pytest.raises(ValueError, match="denominator"):
        design()


def test_normal_equations_and_no_oracle_in_baseline():
    x = np.random.default_rng(9).normal(size=(4, 512))
    x[0] = x[1] - 0.3 * x[2] + 0.2 * x[3]
    keys = ["target", "rotate", "R", "lag"]
    weights = scores.fit(keys, x @ x.T, {"rotate": 1}, ["R", "lag"])
    np.testing.assert_allclose(list(weights.values()), [1, -0.3, 0.2])
    assert abs(scores.vector(keys, weights) @ x).max() < 1e-12
    for name, fixed, fitted in scores.candidates("step", "mu"):
        if name not in ("measured", "oracle", "oracle_lag"):
            assert "M3" not in fixed and "M3" not in fitted and "target" not in fitted
