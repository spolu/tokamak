import numpy as np
import pytest
from results.E5.shaping import comparison as compare
from results.E5.shaping import overview, profiles, scores


@pytest.mark.parametrize("end", [520, 999, 1000, 1001, 1047])
def test_match_by_frame_not_final_window(end):
    start = end - 199
    target, sl = compare.align(end)
    t = np.arange(start, end + 1)
    np.testing.assert_array_equal(t[sl], np.arange(target - 99, target + 1))
    assert target == min(end, 1000)


def test_radial_median_keeps_negative_flux_and_missing_support():
    x = np.broadcast_to(np.arange(-150.0, 70.0)[:, None], (220, 34)).copy()
    x[0, 1] = np.nan
    a, b = overview.median_range(x)
    assert a[0] == b[0] == -40.5
    assert a[1] == -40.5 and b[1] == -39.5
    x[:110, 1] = np.nan
    with pytest.raises(ValueError, match="Unbounded"):
        overview.median_range(x)


def test_radial_bounds_include_all_missing_cases():
    perfect = np.ones(34)
    with_gap = perfect.copy()
    with_gap[33] = np.nan
    assert scores.errors(perfect, with_gap) is None
    assert scores.errors(perfect, -perfect) == 2
    assert scores.bounds([1, 2, 8, None]) == (1.5, 5)
    assert scores.bounds([None, 1, None, 2]) == (0.5, None)
    assert scores.bounds([None, None]) == (0, None)
    with pytest.raises(ValueError, match="Incomplete acquisition"):
        scores.profile({12: [0]}, 0)


def test_fixed_window_excludes_failed_frame():
    z = {"valid": 999, "fixed_end": 1000}
    assert compare.prediction(z, "fixed", 1000) == {}
    with pytest.raises(ValueError, match="window"):
        compare.prediction(z, "fixed", 999)
    z["fixed_values"] = np.zeros((15, 34))
    with pytest.raises(ValueError, match="past failed"):
        compare.prediction(z, "fixed", 1000)


def test_shape_units_flags_and_missing_radius():
    values = np.ones((15, 34))
    flags = np.zeros((15, 34, 2), dtype=bool)
    invalid = np.zeros((6, 34), dtype=np.int64)
    invalid[1, 26] = 1
    values[:, 26] = np.nan
    flags[0, 0] = True
    values[0, 0] = 3e18
    values[6, 0] = 2e20
    values[14, 0] = -3000
    z = {
        "valid": 1000,
        "fixed_end": 1000,
        "fixed_values": values,
        "fixed_se": np.zeros_like(values),
        "fixed_invalid": invalid,
        "fixed_flags": flags,
    }
    out = compare.prediction(z, "fixed", 1000)
    assert tuple(out) == profiles.RADII
    assert out[1][:2] == [1802, 2000]
    assert out[1][2][0] == [3, 0, 1, 1]
    assert out[1][2][3][0] == 2
    assert out[1][2][5][0] == -3
    assert out[27][2] == [None] * 6
    assert out[28][2][0] is not None
