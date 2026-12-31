"""Test the supplemental kinetic report calculations."""

import numpy as np
import pytest
from results.E10.gyrofluid.autonomous import bands, gains

from gyrofluid import start
from gyrofluid.kinetic import validity


@pytest.mark.parametrize("ny", (24, 48))
def test_cell_flags(ny):
    a = np.ones((9, 36, ny, 16))
    a[2:4] = 0
    a[8] = -3.25
    assert validity.measure(a)["bad_cells"] == 0
    # Count both species' density failures at one location once in the union.
    # Bad temperature is undefined at n <= 0 and is not counted a second time.
    a[:2, 0, 0, 0] = [-0.25, 0.0]
    a[4:8, 0, 0, 0] = -1.0
    a[2, 0, ny - 1, 15] = 1.0
    a[3, 1, 1, 2] = -2.0
    a[6, 1, 1, 2] = 0.0
    a[7, -1, -1, -1] = -1.0
    before = a.copy()
    row = validity.measure(a)
    assert row["cells"] == 36 * ny * 16
    assert [row[name] for name in validity.FLAGS] == [1] * 6
    assert row["bad_cells"] == 4
    assert row["min_ne_m3"] == -0.25 * start.N0
    assert row["min_ni_m3"] == 0
    assert row["max_abs_phi_V"] == 3.25 * start.T0
    np.testing.assert_array_equal(a, before)
    a[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        validity.measure(a)
    with pytest.raises(ValueError):
        validity.measure(a[:, :, :12])


def test_fine_grid_nyquist_band():
    p = np.zeros(24)
    p[[10, 11, 12, 23]] = [3, 6, 9, 7]
    row = bands.bands(p)
    assert row["rms"] == 5
    assert row["rms_le12"] == 3
    assert row["rms_gt12"] == 4
    assert row["mode"] == 13
    assert row["share_k12"] == 6 / 25
    assert row["share_gt12"] == 16 / 25
    for bad in (p[:12], -p, np.zeros(24), np.full(24, np.nan)):
        with pytest.raises(ValueError):
            bands.bands(bad)


def test_paired_frame_gains():
    trace, onset = [], []
    for sid, k in (("00194", 11), ("00222", 7)):
        for arm, scale in (("base", 10), ("seam", 1)):
            key = {"run": sid, "arm": arm}
            onset.append(key | {"complete": "1", "joint_gate": "1", "expected_k": str(k)})
            for j in (0, 10001, *range(1, 9)):
                trace.append(
                    key
                    | {
                        "field": "ne",
                        "tag": str(j),
                        "us": str(2 * j),
                        f"power_k{k}": str((scale * j) ** 2),
                    }
                )
    rows = list(gains.compare(trace, onset))
    assert len(rows) == 14
    assert [r["k"] for r in rows] == [11] * 7 + [7] * 7
    for r in rows:
        assert r["base_gain"] == r["seam_gain"] == r["to_frame"] / r["from_frame"]
        assert r["base_over_seam_at_end"] == 10
    with pytest.raises(ValueError):
        list(gains.compare(trace[:-1], onset))
    onset[-1]["complete"] = "0"
    with pytest.raises(ValueError):
        list(gains.compare(trace, onset))
