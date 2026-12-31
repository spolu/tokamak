"""No endpoint by substitution, no illicit interpolation and no recovery from an earlier flag."""

import numpy as np
import pytest

from gyrofluid.atlas import audit, overlay, reduce, run
from gyrofluid.kinetic.measure import SCALES


def test_cut_layout_keeps_energy_convention_and_stencil():
    rng = np.random.default_rng(42)
    a = rng.uniform(size=(1, 36, 24, 11))
    x = overlay.plane(a)
    for s in (0, 1):
        for i, k in enumerate((0, 2, 4, 6)):
            values = a[..., 4 * s + i]
            if i == 2:
                values = 2 * (values - a[..., 4 * s + 3])
            if i == 3:
                values = 2 * values
            np.testing.assert_allclose(x[:, k + s, :, :, 8], values * SCALES[k + s])
    np.testing.assert_allclose(x[:, 8, :, :, 7:10], a[..., 8:] * 100)
    assert np.isnan(x[:, :8, :, :, 7]).all()
    assert np.isnan(x[:, 8, :, :, 10]).all()
    with pytest.raises(ValueError):
        overlay.plane(np.repeat(a, 2, axis=0))


@pytest.mark.parametrize("req", run.PANEL)
def test_only_measured_intervals_and_genuine_terminal(req):
    _, _, first, last = req
    for end in (first, first + 1, first + 99, first + 100, last - 1, last):
        spans = list(overlay.spans(first, last, end))
        assert [a for a, b, _ in spans if a == b] == list(range(first + 1, end + 1))
        assert all(first < a <= b <= end and b - a in (0, 99) for a, b, _ in spans)
        assert [b for _, b, label in spans if label == "Terminal mean"] == (
            [last] if end == last else []
        )
        assert len({(a, b) for a, b, _ in spans}) == len(spans)
        if end - first == 100:
            assert spans[-1][:2] == (first + 1, end)
    with pytest.raises(ValueError):
        list(overlay.spans(first, last, last + 1))


def test_stop_clock_is_last_accepted_not_next_proposal():
    clock = [2.0e-6, 4.01e-6, 6.0e-6]
    assert audit.seconds(clock, 1000) == clock[1]
    assert audit.seconds(clock, 1500) == pytest.approx(0.5 * (clock[1] + clock[2]), abs=1.0e-16)
    assert audit.seconds(clock, 2000) == clock[2]
    with pytest.raises(ValueError):
        audit.seconds(clock, 2001)


def test_failed_screen_persists_but_hybrid_is_separate():
    keys = ["stage_corners", "stage_active", "corners", "faces", "active_faces", "active_corners"]
    t = np.zeros(4, dtype=[(k, float) for k in keys])
    t["corners"][1] = 1
    t["stage_active"][3] = 2
    full, active = audit.status(t, ("00194", "cold"))
    np.testing.assert_array_equal(full, [True, False, False, False])
    np.testing.assert_array_equal(active, [True, True, True, False])
    assert not np.any(audit.status(t, ("00222", "radial")))


def test_rejected_node_and_mean_are_distinct(tmp_path):
    raw = np.zeros((2, 36, 16, 24, 8, 4))
    raw[:] = [1.0, 0.0, 2.0, 1.0]
    raw[1, 0, 3, 7, 2] = [1.0, 0.0, 0.5, 1.0]
    path = tmp_path / "rejection"
    raw.tofile(path)
    j = np.ones((36, 16, 8))
    j[0, 3, 2] = 2
    row = audit.footprint(path, {"species": "ion", "x": 0, "z": 3, "y": 7}, j)
    assert row["bad_par"] == row["bad_par_ion_x0"] == 1
    assert row["bad_density"] == row["bad_perp"] == 0
    assert row["cell_Tpar_eV"] == pytest.approx(162.5)
    assert row["weighted_cell_Tpar_eV"] == pytest.approx(400 / 3)


def test_expansion_requires_cold_terminal_match_across_radii():
    v = {
        "kind": "mean",
        "label": "Terminal mean",
        "ref": [[2.0] * 34 for _ in range(6)],
        "model": [[3.0] * 34 for _ in range(6)],
        "physical": True,
    }
    v["model"][3][10] = -4.0
    assert reduce.qualify("cold", v)
    assert not reduce.qualify("radial", v)
    assert not reduce.qualify("cold", None)
    assert not reduce.qualify("cold", v | {"physical": False})
    with pytest.raises(ValueError):
        reduce.qualify("cold", v | {"kind": "snapshot"})
    v["model"][4][11] = -1.0
    assert not reduce.qualify("cold", v)
    v["model"][4][11] = 2.0
    v["ref"][0][1] = None
    assert not reduce.qualify("cold", v)
    assert reduce.compare(v)[0]["support"] == 33
    assert reduce.compare(v)[0]["relative_l1"] is None
    v["ref"][0] = [0.0] * 34
    assert reduce.compare(v)[0]["ratio_x12"] is None
    assert reduce.compare(v)[0]["relative_l1"] is None
    v["ref"][3][11] = 0.0
    assert not reduce.qualify("cold", v)
