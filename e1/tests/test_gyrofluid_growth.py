import pytest

from gyrofluid.growth import interval


def test_discrete_brackets_not_zero_growth_time():
    assert interval([0, 2, 4.2, 6], [0, 0.1, 3, 4], 0.1, 2) == pytest.approx((0, 0, 2.2))
    assert interval([0, 2, 4, 6, 8], [0, 1.1, 0.5, 1.3, 3], 1, 2) == (6, 4, 8)
    assert interval([0, 2], [0, 0.1], 0.1, 2) is None
    with pytest.raises(ValueError):
        interval([0, 2, 2], [0, 1, 3], 0.1, 2)
