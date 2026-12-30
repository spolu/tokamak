import numpy as np
import pytest

from gyrofluid.seed import location


def test_preassigned_pair_dipole():
    a = np.ones((4, 24, 16))
    assert location(a)["rank"] is None
    a[:, 0] += 1
    a[:, -1] -= 1
    expected = location(a)
    assert expected["rank"] == 1 and expected["ties"] == 1
    assert expected["seam"] == expected["dipole"] == 1.0
    away = location(np.roll(a, 3, axis=1))
    assert away["rank"] == 4 and not away["seam"] and not away["dipole"]
    assert away["rms"] == pytest.approx(np.sqrt(2 / 24))
    a[0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        location(a)
