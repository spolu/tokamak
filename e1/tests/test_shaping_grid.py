import struct
from collections import Counter

import msgpack
import numpy as np
import pytest

import shaping_grid as g
import shaping_native as m
from forecast import e5_panel


def test_reuse_explicitly_frozen_roster():
    cases = g.grid()
    assert len(cases) == 1020
    assert [c.original for c in cases if c.kind == "pilot"] == [c.sid for c in e5_panel.training()]
    assert len(g.shapes()) == 255 and len(g.pending()) == 800
    assert len({c.shape for c in g.pending()}) == 203
    assert Counter(c.kind for c in cases) == g.EXPECTED
    assert all(c.kind == "pilot" for c in g.shapes() if c.shape in m.CONTROLS)
    assert sum(c.controls[1] == 0 for c in g.pending()) == 60
    assert Counter(c.controls[2] for c in g.pending()) == {0.1: 199, 0.5: 200, 1: 200, 5: 201}
    np.testing.assert_allclose(np.diff(g.KAPPAS), 0.05)
    np.testing.assert_allclose(np.diff(g.DELTAS), 0.075)


@pytest.mark.parametrize("kind", [1, 3])
def test_native_serial_axes(kind):
    meta = msgpack.packb({"frame": 0, "time": 0.0, "basisType": "serendipity", "polyOrder": 1})
    n = np.prod(m.data.GRID)
    h = struct.pack("<5s3Q", b"gkyl0", 1, kind, len(meta)) + meta
    h += struct.pack("<5Q6d2Q", 2, 3, *m.data.GRID, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 3 * 8 * 8, n)
    if kind == 3:
        h += struct.pack("<8Q", 1, 1, 1, 1, *m.data.GRID, n)
    array = np.zeros((*m.data.GRID, 24), dtype="<f8")
    array[3, 7, 9, 16] = np.sqrt(8.0) * 8
    raw = h + array.tobytes()
    _, out = m.modal(raw, 3)
    assert out.shape == (3, 36, 24, 16) and out[2, 3, 7, 9] == 8 and np.count_nonzero(out) == 1
    with pytest.raises(ValueError):
        m.modal(raw[:-1], 3)
    with pytest.raises(ValueError):
        m.modal(raw, 1)


def test_logical_perturbation_aborts_before_inference():
    one = np.ones(m.data.GRID, dtype="<f4")
    zero = np.zeros_like(one)
    g0 = np.stack([one, one, zero, zero, one, one, one, one, zero])
    geo = {
        "bmag": one,
        "jacobgeo": one,
        "b_i": np.stack([one, zero, zero]),
        "gij": np.stack([one, zero, zero, one, zero, one]),
    }
    geo.update({axis: np.arange(n + 1) for axis, n in zip("xyz", m.data.GRID, strict=True)})
    scale = {"fields": {"std": [1] * 9}, "geometry": {"std": [1] * 11}}
    assert not any(m.compare(g0, geo, g0, geo, scale)["peak"])
    bad = g0.copy()
    bad[0, 0, 0, 0] += 0.003
    with pytest.raises(ValueError, match="Anchor mismatch"):
        m.compare(bad, geo, g0, geo, scale)
    bad = g0.copy()
    bad[0] = 0
    with pytest.raises(ValueError, match="Bad G0"):
        m.validate(bad, geo)
