"""Synthetic native ledger, clocks and matched-vs-conditional decision tests."""

from collections import defaultdict

import numpy as np
import pytest

from gyrofluid.nativeflux import account, archive, directions, reduce, stages


def test_constant_and_wave():
    ones = np.ones((2, 16, 24, 8))
    y = np.arange(24)
    np.testing.assert_array_equal(stages.harmonic(ones, 2), 0)
    z = ones * np.sqrt(2) * np.cos(11 * np.pi / 12 * y + 0.3)[None, None, :, None]
    np.testing.assert_allclose(stages.harmonic(z, 2), np.exp(0.3j), atol=2.0e-14)


def test_site_weights_and_lower_trace():
    sites = np.ones((96, 24, 4, 24))
    q = stages.split(sites)
    np.testing.assert_array_equal(q[..., 4:], 0)
    # Hold the flux at just one tangential Gauss point; sum over velocity exactly.
    raw = np.zeros_like(q)
    raw[0, 7, :6, 0] = 1
    lift = stages.surface(raw) * stages.start.STEP[0] / np.sqrt(2)
    r = np.sqrt(3)
    np.testing.assert_allclose(lift[0, 7, 0], [-1, -r, 1, 1, r, r, -1, -r])
    np.testing.assert_allclose(lift[1, 7, 0], [1, -r, -1, -1, r, r, 1, -r])
    assert np.count_nonzero(lift) == 16


def test_velocity_resolved_before_sum():
    # A speed wave and equal but opposite jumps cannot be averaged over v first.
    a = np.zeros((96, 24, 4, 24))
    a[0, :, 0, :] = 2 + np.cos(np.arange(24)[:, None] * 11 * np.pi / 12)
    a[1, :, 0, :] = 2
    a[0, :, 1, :] = 1
    a[1, :, 1, :] = -1
    f = stages.split(a)
    np.testing.assert_allclose(f[..., 2], f[..., 3:].sum(-1))
    assert np.linalg.norm(f[..., 4].sum(0)) > 1 and not np.any(f[..., 5])
    with pytest.raises(ValueError):
        a[1, :, 0, :] = -1
        stages.split(a)


def test_charge_and_weighted_lift():
    rng = np.random.default_rng(42)
    u = rng.normal(size=(2, 2, 16, 8))
    w = account.multi(u)
    np.testing.assert_array_equal(w[2], u[1] - u[0])
    np.testing.assert_array_equal(account.joint(u)[0], account.joint(u[0]))
    a = np.zeros((2, 16, 22, 8), complex)
    for i, j in [(0, 1), (2, 4), (3, 5), (6, 7)]:
        h = rng.normal(size=(16, 4))
        a[0, :, 18:, i] = h
        a[1, :, 18:, i] = -h
        a[:, :, 18:, j] = np.sqrt(3) * h
    np.testing.assert_array_equal(account.lifts(a), 0)
    for k in range(18, 22):
        np.testing.assert_allclose(account.assembled(a[:, :, k, :]), 0, atol=1.0e-14)
    a[0, 0, 20, 5] = 3
    assert np.any(account.lifts(a))


def fake_run(folder, n=33):
    rng = np.random.default_rng(44)
    dt = 2.0e-6 / n
    begin = 8.0e-6
    times = begin + np.arange(n + 1) * dt
    clocks = np.column_stack(
        (np.arange(1, n + 1), times[1:], np.full(n, dt), np.full(n, dt), [5] * (n - 1) + [6])
    )
    clocks = np.vstack(([1, 6e-6, 1.0e-9, 1.0e-9, 4], [2, begin, 1.0e-9, 1.0e-9, 5], clocks))
    clocks[2:, 0] += 2
    raw = np.zeros((n, 15))
    raw[:, 0] = np.arange(n) + 3
    raw[:, 1] = np.arange(1, n + 1) * 3 + 5
    raw[:, 2:4] = 1
    raw[:, 4] = times[1:]
    raw[:, 5] = dt
    raw[:, 6:] = dt
    raw[:, 6] = times[:-1]
    raw[:, 9] = times[:-1] + dt
    raw[:, 12] = times[:-1] + dt * 0.5
    np.savetxt(folder / "accepted.txt", raw, fmt="%.17g")
    text = f"OBS_ARM 3 {begin:.17g} 7\nOBS_BLOCK 32 101\nOBS_END {n} {3 * n + 5} 1 1\nNumber of forward-Euler calls {3 * n + 12}\n"
    values = np.zeros((n, 3), stages.DTYPE)
    values["test"][..., 1::2] = 1
    jac = np.full((2, 16, 24, 8), 2.0)
    jac.tofile(folder / "jac.f64")
    base = rng.normal(size=(2, 2, 16, 24, 8))
    amp = stages.harmonic(base, 3)
    poses = np.arange(n)[:, None] + np.array([0.0, 1.0, 0.5])
    u = values["mode"]
    u[..., 0, :] = (1 + poses[..., None, None, None, None] / n) * amp
    for k in (1, 2, 8):
        u[..., k, :] = amp / (n * dt)
    u[..., 16:, :] = u[..., stages.JINDEX, :] * 2
    for i in range(2):
        raw = np.zeros((2, 16, 24, 22, 8))
        raw[..., 0, :] = base[i]
        for k in (1, 2, 8):
            raw[..., k, :] = base[i] / (n * dt)
        sites = rng.random((96, 24, 4, 24))
        sites[:, :, 3] = sites[:, :, 2] + sites[:, :, 0] * sites[:, :, 1]
        sites.tofile(folder / f"sites{i}.f64")
        f = stages.surface(stages.split(sites)) / 2
        for k, a in enumerate((4, 11, 12, 13, 14, 15)):
            raw[:, 8, :, a, :] = f[:, :, k]
            u[0, 0, i, :, :, a, :] = stages.harmonic(raw[..., a, :], 2)
        raw[..., 16:, :] = 2 * raw[..., stages.JINDEX, :]
        raw.tofile(folder / f"origin{i}.f64")
        text += f"OBS_SCALE {i} 1.0e-27 1 {np.sqrt(8) * 1.0e-27 * 2.0e19 / np.pi:.17g}\n"
    u[..., 16:, :] = u[..., stages.JINDEX, :] * 2
    values[:32].tofile(folder / "block00.f64")
    values[32:].tofile(folder / "block01.f64")
    packets = {4: (times[0], base.swapaxes(2, 3)), 5: (times[-1], 2 * base.swapaxes(2, 3))}
    return text, clocks, times, packets


def test_full_observation(tmp_path):
    text, clocks, times, snaps = fake_run(tmp_path)
    grid, dt, rec = stages.interval(tmp_path, text, clocks, [times[0], times[-1]])
    assert rec["calls"] == 104 and rec["discard_three"] == rec["discard_two"] == 1
    tables = defaultdict(list)
    result = account.check_blocks(
        tmp_path, grid, dt, snaps, text, tables, analyze=directions.kinetic
    )
    assert len(tables["directions"]) == 48 and len(tables["velocity"]) == 12
    assert len(tables["history"]) == 33
    for row in tables["history"]:
        assert abs(row["joint_gain"] - (1 + (row["tick"] * 33 // 10) / 33)) < 1.0e-12
    for row in tables["directions"]:
        if row["term"] in ("rhs", "x_volume"):
            for key in ("k11", "joint", "vector", "joint_vector"):
                assert abs(row[key] - 1) < 1.0e-12
    for row in tables["velocity"]:
        assert abs(row["gap_us"]) < 1.0e-12
    assert all(result[k] for k in ("growth_positive", "linear_pass", "flux_pass", "power_pass"))
    assert len(tables["bins"]) == 33 and max(r["lift_rel"] for r in tables["witness"]) < 1.0e-10
    for r in tables["closure"]:
        assert abs(r["growth_over_start"] - 3) < 1.0e-12 and r["closure_relative"] < 1.0e-12
    assert max(abs(r["power_gap"]) for r in tables["bins"]) < 1.0e-12
    with pytest.raises(ValueError):
        stages.interval(
            tmp_path,
            text.replace("OBS_END 33 104", "OBS_END 33 103"),
            clocks,
            [times[0], times[-1]],
        )
    with (tmp_path / "block01.f64").open("ab") as out:
        out.write(b"a")
    with pytest.raises(ValueError):
        list(stages.read_blocks(tmp_path, len(dt)))


@pytest.mark.parametrize("column", [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14])
def test_bad_accepted_clock(tmp_path, column):
    text, clocks, times, _ = fake_run(tmp_path)
    path = tmp_path / "accepted.txt"
    rows = np.loadtxt(path)
    rows[12, column] += 1
    np.savetxt(path, rows, fmt="%.17g")
    with pytest.raises((ValueError, AssertionError)):
        stages.interval(tmp_path, text, clocks, [times[0], times[-1]])


def test_disjoint_terms():
    v = np.arange(60, dtype=float)
    v[-1] = v[:-1].sum()
    r = directions.route(v, True)
    assert r["wall"] == 56 and r["other"] == 115 and r["jump"] == 13
    assert r["first"] == r["central"] + r["jump"] == sum(range(8, 16))
    assert r["residual"] == 0
    q = np.arange(22, dtype=float)
    r = directions.route(account.derivatives(np.broadcast_to(q[:, None], (22, 8))), False)
    np.testing.assert_array_equal(r["residual"], 0)
    np.testing.assert_array_equal(r["other"], 1 - sum(range(3, 11)))


def test_native_inline_layout():
    row = "OBS_LAYOUT 0 180288"
    prefix = "Taking time-step at t = 0 mus ..."
    for line in (row, prefix + row):
        assert archive.observer_lines(line, 0) == [row]
    for line in (row + "\n" + row, "noise" + row, "OBS_LAYOUT 1 180288"):
        with pytest.raises(ValueError):
            archive.observer_lines(line, 0)


def test_malformed_steps():
    for text in ("", "STEP 0 1 1 1 1", "STEP 1 1 nan 1 1", "STEP 1 1 1 1"):
        with pytest.raises(ValueError):
            archive.steps(text)


def test_no_replay_credit():
    data = {
        "growth_positive": 1,
        "linear_pass": 1,
        "flux_pass": 1,
        "power_pass": 1,
        "archive_clock_pass": 1,
        "archive_wave_pass": 1,
        "resolved": 1,
        "background": 0.1,
    }
    assert reduce.decision(True, data)["primary"] == "positive"
    assert reduce.decision(True, data | {"background": -0.1})["primary"] == "negative"
    stricter = reduce.decision(False, data)
    assert stricter["observed_path"] == "positive" and stricter["primary"] == "unresolved"
    for field in ("growth_positive", "linear_pass", "flux_pass", "power_pass"):
        assert reduce.decision(True, data | {field: 0})["observed_path"] == "unresolved"
    assert len(archive.roster(857)) == 57
    for n in (0, 1537):
        with pytest.raises(ValueError):
            archive.roster(n)
