import struct

import msgpack
import numpy as np
import pytest
from e0 import noise

from forecast.data import GRID
from freerun import continuation, twins


def checkpoint():
    meta = msgpack.packb(
        {
            "frame": 900,
            "time": 0.0018,
            "polyOrder": 1,
            "basisType": "gkhybrid",
            "Git_commit_hash": twins.REVISION[:12],
        }
    )
    shape = (4, 6, 4, 12, 8)
    raw = struct.pack("<5sQQQ", b"gkyl0", 1, 3, len(meta)) + meta
    raw += struct.pack("<7Q10d3Q", 2, 5, *shape, *([0] * 5), *([1] * 5), 384, np.prod(shape), 2)
    a = np.zeros((*shape, 48), dtype="<f8")
    a[..., 0] = np.arange(6)[None, :, None, None, None] + 1
    for j in (3, 0):
        part = a[:, j : j + 3]
        raw += (
            struct.pack("<11Q", 1, j + 1, 1, 1, 1, 4, j + 3, 4, 12, 8, part.size // 48)
            + part.tobytes()
        )
    return raw, a


def test_antithetic_and_both_controls():
    raw, a = checkpoint()
    np.testing.assert_array_equal(twins.decode(raw)[1], a)
    pos, mag = twins.perturb(raw, 1)
    neg, mag2 = twins.perturb(raw, -1)
    assert pos == noise.perturb(raw, "B")[0]
    assert 0 < mag == mag2 < 1e-10
    p = twins.decode(pos)[1]
    m = twins.decode(neg)[1]
    np.testing.assert_array_equal(p + m, 2 * a)
    assert np.count_nonzero(p != a) == 2 * 6 * 2 * 12 * 8
    assert np.all(p[[0, -1]] == a[[0, -1]]) and np.all(p[:, :, [0, -1]] == a[:, :, [0, -1]])
    assert list(twins.BRANCHES.values()) == [0, 0, 1, -1]
    with pytest.raises(ValueError):
        twins.decode(pos[:-8])


def test_native_clock_guards():
    for sid, (start, _, _) in twins.STATES.items():
        row = {
            "origin": start,
            "old_origin": start + int(sid == "00225"),
            "revision": twins.REVISION[:12],
            "origin_s": start * 2e-6,
            "observations": list(range(start - 3, start + 1)),
            "targets": list(range(start + 1, start + 17)),
            "targets_s": [(start + i) * 2e-6 for i in range(1, 17)],
        }
        assert len(twins.clocks(sid, row)) == 17
        assert "energy_srcCORE=500000.0" in twins.options(sid)
        assert len(set(twins.members(sid))) == 159
        row["targets_s"][3] += 1e-6
        with pytest.raises(ValueError):
            twins.clocks(sid, row)


def test_clock_and_rk_reconciliation():
    now, capped = continuation.verify_step("TWIN step 1 0.125 0.25 0.125 0.125", 1, 0.0, 0.125)
    assert capped and now == 0.125
    for bad in ["TWIN step 1 0.124 0.25 0.125 0.125", "TWIN step 2 0.125 0.25 0.125 0.125"]:
        with pytest.raises(ValueError):
            continuation.verify_step(bad, 1, 0.0, 0.125)
    # Solver counts each stage-3 retry in both failure counters.
    good = "TWIN frame 901 0.125 710 3222 523 46"
    assert continuation.verify_frame(good, 901, 0.125, 710)["rhs"] == 3222
    with pytest.raises(ValueError):
        continuation.verify_frame(good.replace("3222", "3221"), 901, 0.125, 710)


def test_native_split_is_unmasked():
    x = np.zeros((9, *GRID))
    y = x.copy()
    y[0, 0, 0, 0] = 2
    m = twins.metrics(y, x, np.full(9, 2.0))
    assert m["mse"][0] == 1 / np.prod(GRID)
    assert m["mean"][0] == pytest.approx(m["mse"][0] / 24)
    assert m["fluctuation"][0] == pytest.approx(m["mse"][0] * 23 / 24)
