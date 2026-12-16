import numpy as np
import pytest

from e0.moment9 import FIELDS
from e0.noise_loss import compare, loss, scales


def test_standardized_fields_and_binormal_split():
    x = np.zeros((9, 2, 2, 3), dtype="f4")
    y = x.copy()
    y[0] = 2
    y[1, :, 0] = -4
    y[1, :, 1] = 4
    std = np.arange(1, 10)
    r = loss(x, y, std)
    np.testing.assert_array_equal(list(r["field_mse"].values()), [4, 4] + [0] * 7)
    assert r["loss"] == pytest.approx(8 / 9)
    assert r["different_values"] == 24
    assert r["mean_y_loss"] == pytest.approx(4 / 9)
    assert r["fluctuation_loss"] == pytest.approx(4 / 9)
    assert loss(y, x, std) == r
    assert loss(x + 10, y + 10, std) == r
    assert loss(x, (x + y) / 2, std)["loss"] == pytest.approx(r["loss"] / 4)


def test_scales_ignore_targets_and_match_persistence():
    x = np.ones((9, 1, 2, 1), dtype="f4")
    archive = {25: (x, 2 * x), 125: (2 * x, 5 * x), 550: (3 * x, 3 * x)}
    runs = {i: {"A": pair, "B": (pair[0], pair[1] + x)} for i, pair in archive.items()}
    runs[25]["C"] = (x, 4 * x)
    r = compare(archive, runs)
    np.testing.assert_allclose(list(r["std"].values()), np.sqrt(2 / 3))
    assert list(r["std"]) == list(FIELDS)
    assert r["matched_means"]["A/B"]["ratio"] == pytest.approx(0.3)
    assert r["matched_means"]["A/C"]["origins"] == [25]
    assert r["matched_means"]["A/C"]["ratio"] == pytest.approx(4)
    assert r["by_origin"][25]["A/C"]["initial"]["loss"] == 0
    assert "A/C" not in r["by_origin"][125]
    assert r["matched_means"]["A/archive"]["loss"] == 0
    runs[550]["C"] = runs[25].pop("C")
    assert compare(archive, runs)["matched_means"]["A/C"]["ratio"] is None
    with pytest.raises(ValueError):
        compare(archive, runs | {25: {"B": (x, x)}})


def test_zero_or_invalid_scale_and_nonfinite_data():
    x = np.ones((9, 1, 3, 2), dtype="f4")
    for bad in (np.zeros(9), np.ones(8), np.full(9, np.nan), -np.ones(9)):
        with pytest.raises(ValueError):
            loss(x, x, bad)
    with pytest.raises(ValueError):
        scales({25: x, 125: x, 550: x})
    with pytest.raises(ValueError):
        scales({25: x, 125: 2 * x})
    with pytest.raises(ValueError):
        loss(x, x.astype("f8"), np.ones(9))
    x[1, 0, 1, 1] = np.inf
    with pytest.raises(ValueError):
        loss(x, x, np.ones(9))
