"""E10-C8-R: phase and indexing controls, no private input dependencies."""

import numpy as np
import pytest

from e10 import c8_identify as ident
from e10 import c8_scan as r
from e10 import c8_scan_check as check
from e10 import c8_scan_report as report


def test_analytic_known_translation_and_frequency_units():
    rng = np.random.default_rng(815)
    speed = rng.uniform(-2.2, 1.7, (19, 18, 8))
    y = np.arange(24)[None, None, :, None]
    amp = rng.normal(size=(19, 18, 1, 8)) + 1j * rng.normal(size=(19, 18, 1, 8))
    x = amp * np.exp(2j * np.pi * 4 * y / 24)
    label = amp * np.exp(2j * np.pi * 4 * (y - 2 * speed[:, :, None]) / 24)
    spatial, modal = r.errors(x, label, np.stack((speed, speed * 0, -speed), 1))
    np.testing.assert_allclose(spatial[:, 0], 0, atol=1e-20)
    np.testing.assert_allclose(modal[..., 3], spatial, atol=1e-11)
    assert np.all(spatial[:, 1:] > 0)


def test_matching_repeats_identification_contract():
    rng = np.random.default_rng(51)
    x = rng.normal(size=(19, 18, 24, 8))
    y = rng.normal(size=x.shape)
    v = rng.normal(size=(19, 3, 18, 8))
    s = np.stack((v[:, 1] / 2, v[:, 1] / 2), axis=1)
    c = r.t.cross(r.ph.analytic(x), r.ph.analytic(y))
    # Compare density with the same signal supplied in all three field slots.
    fields = np.repeat(c[:, None], 3, axis=1)
    row = {"profiles": v, "cross": fields, "split": s}
    params = {"N": 0.6, "H": 0.4, "ion": -0.5}
    diff, support, history = r.differences(c, v, -0.5)
    for g, sl in enumerate(r.ph.REGIONS.values()):
        expected = ident.evaluate(row, params, sl)
        np.testing.assert_array_equal(expected["support"], support[g])
        np.testing.assert_allclose(
            diff[g], expected["loss"][:, 0].sum(-1)[:, [0, 2, 4, 3]], rtol=1e-12
        )
    assert history.shape == (3, 5)


def test_alpha_and_window_alignment():
    v = np.ones((19, 3, 18, 8))
    dx = r.steps(v, (1.6, -0.7, np.zeros((18, 8))))
    assert len(set(r.SWEEP)) == len(r.ALPHAS) == 13
    np.testing.assert_allclose(dx[0, r.SWEEP, 0, 0], 1 + np.asarray(r.ALPHAS))
    x = np.arange(19)
    w = r.windows(x, x * 3, x * 2, -x)
    np.testing.assert_array_equal(w, [171, 513, 342, 36, 135, 126, 45])


def test_reference_dft_including_real_nyquist():
    rng = np.random.default_rng(42)
    a, b = rng.standard_normal((2, 19, 18, 8, 24))
    step = rng.normal(size=(4, 19, 18, 8))

    def modes(x):
        z = x @ check.BASIS.conj().T / 12
        z[..., -1] = z[..., -1].real / 2
        return z

    x, y = (r.ph.analytic(x.swapaxes(-1, -2)) for x in (a, b))
    actual, _ = r.errors(x, y, np.moveaxis(step, 0, 1))
    np.testing.assert_allclose(actual.sum(0), check.spatial(modes(a), modes(b), step), rtol=1e-12)


def test_empty_matched_contrast_never_counts_as_a_win():
    a, b = np.ones(220), np.full(220, 2.0)
    mask = report.PANELS["new212"]
    first = report.comparisons(a, b, mask)
    assert report.passes(first) and first["group_wins"] == 27 and first["wins"] == 212
    a[0] = b[0] = 0
    few = report.comparisons(a, b, mask)
    assert few["wins"] == few["observed"] == 211 and few["n"] == 212 and not report.passes(few)
    assert report.comparisons(b, a, mask)["median"] == -1


def test_bad_density_is_not_excluded():
    t = np.ones((19, 18, 24, 8), complex)
    t[0, -1, 0, 0] = 0
    with pytest.raises(ValueError, match="endpoint"):
        r.errors(t, t, np.zeros((19, 1, 18, 8)))
