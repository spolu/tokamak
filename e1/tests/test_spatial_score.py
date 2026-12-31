from pathlib import Path

import numpy as np
import pytest

from gyrofluid.spatial import score


def test_stopped_stage(tmp_path: Path):
    ny = 24
    f = np.broadcast_to([1.0, 0.0, 1.5, 1.0], (2, *score.shape(ny), 4)).copy()
    f[1, 3, 14, 12, 5, 3] = -0.2
    path = tmp_path / "failure.f64"
    f.tofile(path)
    i = np.ravel_multi_index((3, 14, 12, 5), score.shape(ny))
    msg = f"STOP 32 2 node 1 {i} 1 0 3.4 -0.2"
    fail = score.failure(msg, path, ny, 4, 1000)
    assert (fail["species"], fail["x"], fail["z"], fail["y"], fail["node"]) == ("ion", 3, 14, 12, 5)
    with pytest.raises(AssertionError):
        score.failure(msg.replace("3.4", "3.3"), path, ny, 4, 1000)


@pytest.mark.parametrize("ny,k", [(24, 11), (24, 7), (48, 22)])
def test_growth_and_phase(ny, k):
    y = np.arange(ny) * 2 * np.pi * k / ny
    initial = np.zeros((9, 3, ny, 4, 8))
    initial[0, ..., 0] = 20 + np.cos(y)[None, :, None]
    truth = initial * 32
    final = np.zeros_like(initial)
    final[0, ..., 0] = 50 + 32 * np.sin(y)[None, :, None]
    gain = score.samples("00222", ny, 6, "native", initial, truth, k, final, True)
    np.testing.assert_allclose(gain["initial"], np.sqrt(0.5))
    np.testing.assert_allclose(gain["gain"], 32.0)
    np.testing.assert_allclose(gain["relative_l2"], np.sqrt(2.0))
    assert abs(gain["cosine"]) < 1e-14 and gain["screened_hit"]
    blank = score.samples("00222", ny, 6, "native", initial, truth, k, None, False)
    assert blank["gain"] is None and not blank["screened_hit"]
    assert score.samples("00222", ny, 0, "cold", initial, truth, k, None, False) is None


def test_undefined():
    assert score.ratio(0, 0) is None
    assert score.modal(np.zeros(4), np.zeros(4)) == dict.fromkeys(
        ("relative_l2", "amplitude_ratio", "cosine")
    )
    assert score.targets("00194", 48, 4) == (11, 22)
    assert score.targets("00222", 48, 5) == (22,)
    assert score.targets("00222", 48, 6) == (7,)
