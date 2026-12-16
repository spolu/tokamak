import numpy as np
import pytest

from e0.noise_score import check_receipt, difference


def test_native_scales():
    x = np.ones((3, 5, 2, 8))
    y = x.copy()
    y[..., 0] += 0.25
    out = difference(y, x, 0.5 * x)
    assert out["cell_rms"] == pytest.approx(0.25 / np.sqrt(8))
    assert out["relative_cell_rms"] == pytest.approx(0.25)
    assert out["relative_dg_l2"] == pytest.approx(0.25 / np.sqrt(8))
    assert out["fraction_of_step"] == pytest.approx(0.5)
    assert out["different_float32_cells"] == 30
    assert not out["bitwise_dg"]
    assert difference(x, x)["bitwise_dg"]
    assert difference(y, x, x * 0)["fraction_of_step"] is None
    y[..., 0] = 1 + 1e-10
    out = difference(y, x)
    assert 0 < out["relative_cell_rms"] < 2e-10
    assert out["different_float32_cells"] == 0
    assert "fraction_of_step" not in out
    y[..., 1] = np.nan
    with pytest.raises(ValueError, match="DG pair"):
        difference(y, x)
    with pytest.raises(ValueError, match="DG pair"):
        difference(x, x[..., :1])


def test_higher_mode_and_zero_reference():
    x = np.zeros((1, 1, 1, 8))
    y = x.copy()
    y[..., 2] += 1
    out = difference(y, x)
    assert not out["bitwise_dg"] and out["cell_rms"] == 0
    assert out["relative_cell_rms"] is None and out["relative_dg_l2"] is None
    assert difference(x, y)["relative_dg_l2"] == 1


def test_m3_exceeds_float32_but_uses_scaled_storage_units():
    x = np.full((2, 1, 1, 8), 1.2e40)
    out = difference(2 * x, x, storage_unit=1e30)
    assert out["different_float32_cells"] == 2
    assert out["cell_rms"] == pytest.approx(1.2e40 / np.sqrt(8))
    assert out["relative_dg_l2"] == 1
    assert out["float32_storage_unit"] == 1e30


def test_receipt_requires_both_restarts():
    case = {"origin": 25, "sources": {"elc": {"sha256": "a"}, "ion": {"sha256": "b"}}}
    receipt = {
        "case": case,
        "steps": 500,
        "wall_s": 1.0,
        "files": {"gkeyll_tcv_miller_scan_00193-elc_25.gkyl": "a"},
    }
    with pytest.raises(ValueError, match="restart digest"):
        check_receipt(receipt, case)
    receipt["files"]["gkeyll_tcv_miller_scan_00193-ion_25.gkyl"] = "b"
    check_receipt(receipt, case)
    with pytest.raises(ValueError, match="receipt"):
        check_receipt(receipt | {"steps": 0}, case)
    with pytest.raises(ValueError, match="receipt"):
        check_receipt(receipt, case | {"origin": 125})
