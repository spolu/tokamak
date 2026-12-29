import numpy as np
import pytest
from results.E5.shaping import dense_summary as summary


def test_paired_power_order_requires_four_supported_values_and_strict_steps():
    a = np.broadcast_to(np.tile([0.0, 1.0, 2.0, 3.0], 255)[:, None, None], (1020, 34, 6)).copy()
    a[0, 11, 0] = np.nan
    a[5, 11, 0] = a[6, 11, 0]
    a[8, 11, 0] = 10.0
    r = list(summary.power_order(a))
    assert r[0]["supported_shapes"] == 254
    assert r[0]["strictly_increasing"] == 252
    assert r[0]["median_5_minus_0.1"] == 3.0
    assert r[1]["strictly_increasing"] == 255
    with pytest.raises(ValueError, match="every separatrix"):
        list(summary.quantiles(a))


def test_density_gaps_grid_failures_and_signed_values_are_separate():
    a = np.ones((1020, 34, 6))
    f = np.zeros((1020, 6), dtype=bool)
    a[0, 12] = np.nan
    a[1, 11, 3] = -1
    a[2, 11, 2] = -2
    f[3, 3] = True
    r = next(summary.summarize(a, f))
    assert r["supported_sep"] == 1020
    assert r["inward_sep_particle"] == r["negative_Ti_radii"] == 1
    assert r["complete_profiles"] == r["whole_grid_passes"] == 1019
    assert len(list(summary.quantiles(a))) == 24
