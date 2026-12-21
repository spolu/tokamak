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


@pytest.mark.parametrize("relative", [True, False])
@pytest.mark.parametrize("single_gpu", [True, False])
def test_branch_publish_paths_and_acknowledgements(tmp_path, monkeypatch, relative, single_gpu):
    """Exercise the subprocess protocol with a synthetic clock, including frame zero."""
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "run"
    if relative:
        root = root.relative_to(tmp_path)
    folder = root / "minus"
    monkeypatch.setenv("EXPECTED_DEVICE", "0" if single_gpu else "3")
    folder.mkdir(parents=True)
    driver = tmp_path / "clock"
    driver.write_text(
        """#!/usr/bin/env python3
import os
from pathlib import Path
if os.environ['CUDA_VISIBLE_DEVICES'] != os.environ['EXPECTED_DEVICE']:
    raise SystemExit(40)
times = list(map(float, Path('targets.txt').read_text().splitlines()))
for i, t in enumerate(times):
    if i:
        dt = t - times[i-1]
        print('TWIN step', i, t, dt, dt, dt)
    print('TWIN frame', 900+i, t, i, 3*i, 0, 0, flush=True)
    if int(input()) != 900+i:
        raise SystemExit(39)
"""
    )
    driver.chmod(0o700)
    times = np.arange(900, 917) * 2e-6
    dg = np.ones((9, *GRID, 1))
    archive = np.broadcast_to(dg, (len(times), *dg.shape))
    monkeypatch.setattr(twins, "clocks", lambda *_: times)
    monkeypatch.setattr(twins, "diagnostics", lambda *_: dg)
    keys = []

    def publish(path):
        assert path.is_file()
        keys.append(path.relative_to(root).as_posix())

    records = continuation.run(
        driver,
        folder,
        "00045",
        {},
        "minus",
        {},
        archive,
        np.ones(9),
        lambda: None,
        publish,
        lambda *args: None,
        single_gpu=single_gpu,
    )
    assert keys == [*(f"minus/{i:02}.npz" for i in range(17)), "minus/solver.log"]
    assert [r["steps"] for r in records] == list(range(17))


def test_native_split_is_unmasked():
    x = np.zeros((9, *GRID))
    y = x.copy()
    y[0, 0, 0, 0] = 2
    m = twins.metrics(y, x, np.full(9, 2.0))
    assert m["mse"][0] == 1 / np.prod(GRID)
    assert m["mean"][0] == pytest.approx(m["mse"][0] / 24)
    assert m["fluctuation"][0] == pytest.approx(m["mse"][0] * 23 / 24)
