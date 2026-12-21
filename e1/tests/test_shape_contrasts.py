import numpy as np
import pytest
from e0 import floor, moment9
from e0.physics import EV, MASS
from results.E3.fig11 import shaping

from freerun import radial


def test_signed_shape_contrast_is_paired_before_error():
    def item(run, sign, window, value):
        return {
            "run": run,
            "delta": sign * 0.6,
            "kappa": 1.8,
            "power_MW": 1,
            "cell": 5,
            "x_cm": -2.167,
            "site": "edge",
            "metric": "Te",
            "window": window,
            "value": value,
            "drift": 0,
            "short": 0,
        }

    rows = [item("pos", 1, w, v) for w, v in zip("ABC", (7, 9, 8), strict=True)]
    rows += [item("neg", -1, w, v) for w, v in zip("ABC", (5, 6, 9), strict=True)]
    context = {("pos", 5, "Te"): 7, ("neg", 5, "Te"): 2}
    (r,) = shaping(rows[::-1], context)
    assert [r[k] for k in ("A", "B", "C", "input4")] == [2, 3, -1, 5]
    assert [r[k] for k in ("abs_err_A", "abs_err_C", "abs_err_input4")] == [1, 4, 2]
    with pytest.raises(ValueError):
        list(shaping(rows + rows[:1], context))
    with pytest.raises(ValueError):
        list(shaping([*rows[:-1], {**rows[-1], "power_MW": 5}], context))


def test_weighted_skewness_and_flux_centring():
    x = np.array([[[0.0, 0.0, 2.0]]])
    w = np.array([[0.25, 0.5, 0.25]])
    mu, _, rms, skew = radial.moments(x, w)
    np.testing.assert_allclose(mu, 0.5)
    np.testing.assert_allclose(rms, np.sqrt(0.75))
    np.testing.assert_allclose(skew, 2 / np.sqrt(3))
    np.testing.assert_allclose(radial.moments(10 - 9 * x, w)[3], -skew)
    with pytest.raises(ValueError):
        radial.moments(np.ones_like(x), w)

    n = 10 + x
    temp = 2 + x
    d = {"ne": n, "Te": temp, "Ti": temp, "phi": x, "Gammae": n, "Gammai": -n}
    stats = radial.statistics(d, 1 + x, w)
    assert stats["exb_turb"][0] == pytest.approx(0.75)
    assert stats["exb_mean"][0] == pytest.approx(16.5)
    assert stats["phi_rel"][0] == pytest.approx(np.sqrt(0.75) / 2.5)
    assert stats["exb_skew"][0] == pytest.approx(2 / np.sqrt(3))
    assert stats["Qe"][0] / EV == pytest.approx(1.125)
    assert stats["Qe"][0] == -stats["Qi"][0]


def test_four_frame_repeat_and_block_recentring():
    rng = np.random.default_rng(42)
    x = np.zeros((100, 9, 2, 24))
    for i, species in enumerate(("elc", "ion")):
        x[:, i] = 10 + rng.normal(size=(100, 2, 24))
        x[:, 4 + i] = x[:, i] * 100 * EV / MASS[species]
        x[:, 6 + i] = 2 * x[:, 4 + i]
    x[:, 8] = rng.normal(size=(100, 2, 24))
    v = rng.normal(size=(100, 2, 24))
    w = np.full((2, 24), 1 / 24)
    g = np.zeros_like(w)
    p = radial.Plane(x, v, g, w)
    vals, se, flags, bad = radial.window(p)
    assert not bad.any() and set(vals) == set(se) == set(flags)
    np.testing.assert_allclose(vals["Te"], 100)
    refs = []
    for j in range(5):
        select = np.arange(100) // floor.BLOCK != j
        a, b = x[select, 0], v[select]
        refs.append((a * b).mean(axis=(0, 2)) - a.mean(axis=(0, 2)) * b.mean(axis=(0, 2)))
    np.testing.assert_allclose(se["exb_turb"], 2 * np.std(refs, axis=0))
    sub = moment9.diagnostics(x[:4], v[:4], g)
    baseline = radial.statistics(sub, v[:4], w)
    repeated = radial.statistics(
        {k: np.tile(a, (25, 1, 1)) for k, a in sub.items()}, np.tile(v[:4], (25, 1, 1)), w
    )
    for name in baseline:
        np.testing.assert_allclose(baseline[name], repeated[name], atol=1e-12)
