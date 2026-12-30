"""Autonomous four-moment state, polarization, budgets and upstream counters."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.upstream import evaluate


def chart():
    g = {k: np.arange(n + 1) * d for k, n, d in zip("xyz", start.GRID, start.STEP, strict=True)}
    a = np.ones(start.GRID)
    g.update(
        jacobgeo=a,
        bmag=a,
        b_i=np.array([0 * a, 0 * a, a]),
        gij=np.array([a, 0 * a, 0 * a, a, 0 * a, a]),
    )
    return g


def test_axisymmetric_perpendicular_metric_and_sources():
    g = chart()
    base = start.chart(g)
    g["gij"][2, 34, 2, 0] = 2e-9
    np.testing.assert_array_equal(start.chart(g), base)
    g["gij"][1, 34, 2, 0] = 2e-9
    with pytest.raises(AssertionError):
        start.chart(g)
    assert base.shape == (20, 36, 16)
    np.testing.assert_allclose(base[-3:].sum(axis=(1, 2)) * 24 * np.prod(start.STEP), 1.0)
    np.testing.assert_allclose(base[6:14], 0, atol=1e-12)
    assert base[17].argmax() > base[18].argmax()
    assert np.unravel_index(base[-1].argmax(), (36, 16))[1] == 15


def test_cold_state_units_and_wire_layout():
    rng = np.random.default_rng(42)
    n, u, tp, tx = rng.uniform(0.25, 1.3, size=(4, 2, *start.GRID))
    fields = np.stack([n, n * u, n * (0.5 * (u**2 + tp) + tx), n * tx], axis=1)
    x = start.denormalize(fields, np.zeros(start.GRID))
    np.testing.assert_allclose(start.normalize(x), fields, rtol=3e-15)
    wire = np.frombuffer(start.pack(start.chart(chart()), fields), dtype="<f8")[20 * 36 * 16 :]
    np.testing.assert_array_equal(wire.reshape(2, 36, 16, 24, 4), fields.transpose(0, 2, 4, 3, 1))
    x[4, 0, 0, 0] = 0
    with pytest.raises(ValueError, match="Non-realizable"):
        start.normalize(x)
    with pytest.raises(ValueError, match="Outside"):
        start.case_input(Path("not-opened"), "00008")


def test_detect_extra_splitrk_full_step():
    log = (
        "Using a timestep 5.000000e-07\n0.000e+00 1 1 0.6\n"
        "1.000e-05 61 401 42\n2.000e-05 64 421 43\n"
    )
    count, clock, ok = evaluate.split_steps(log, 5e-7)
    assert count == [20, 21] and ok.tolist() == [True, False]
    np.testing.assert_allclose(clock, [1.0e-5, 2.05e-5])
    with pytest.raises(ValueError, match="Inconsistent"):
        evaluate.split_steps(log.replace("421", "401"), 5e-7)


def test_cpp_moments_field_and_budget(tmp_path):
    if not shutil.which("c++"):
        pytest.skip("C++17 required")
    body = Path(start.__file__).with_name("check.cpp")
    exe = tmp_path / "check"
    subprocess.run(
        ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", body, "-o", exe], check=True
    )
    assert b"budget checks passed" in subprocess.check_output([exe])
