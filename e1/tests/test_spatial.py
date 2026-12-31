"""End-to-end deterministic packet checks, quadrature and exact attempt admission."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.spatial import cases, panel, run


def test_roster():
    all_jobs = run.expected()
    jobs = [[*k, 2.0e-6] for k in all_jobs if not run.reject(k[0], k[3])]
    assert len(all_jobs) == 48 and len(jobs) == 40
    assert len({run.stem(j) for j in jobs}) == 12
    assert len(run.roster(jobs)) == 40
    with pytest.raises(ValueError):
        run.roster(jobs[1:] + jobs[-1:])
    jobs[0][-1] = 1.999e-6
    with pytest.raises(ValueError):
        run.roster(jobs)


@pytest.mark.parametrize("ny", [24, 48])
def test_zonal_charge(ny):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(9, 36, ny, 16, 8))
    b = panel.contrast(a)
    np.testing.assert_array_equal(b[..., 0], a[..., 0])
    np.testing.assert_allclose(b[1] - b[0], a[1] - a[0], atol=2.0e-15)
    np.testing.assert_allclose(
        np.fft.rfft(b, axis=2)[:, :, 1:], np.fft.rfft(a, axis=2)[:, :, 1:], atol=1.0e-13
    )
    np.testing.assert_allclose(b[2:8, ..., 1:].mean(axis=2), 0.0, atol=1.0e-15)
    np.testing.assert_allclose(b[:2, ..., 1:].mean(axis=(0, 2)), 0.0, atol=1.0e-15)
    np.testing.assert_array_equal(b[8], a[8])


def test_weak_balance(tmp_path):
    chart = np.zeros((20, 36, 16))
    chart[:3] = 1
    chart[5] = 0.001
    chart[14] = chart[16] = 3.0e-6
    chart[17:] = 1 / (np.prod(start.GRID) * np.prod(start.STEP))
    m = np.zeros((9, *start.GRID, 8))
    m[:2, ..., 0] = 1.0
    m[4:6, ..., 0] = 1
    m[6:8, ..., 0] = 2
    m[1, 2, 4, 0, 2] = 0.001
    m[0, 2, 8, 7, 5] = 0.0001
    f = tmp_path / "test.bin"
    f.write_bytes(cases.packet(chart, m))
    src = Path(cases.__file__).parent
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-DGF_TEST",
            "-DGF_DRIVE_Y=24",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            src / "check.cpp",
            "-o",
            tmp_path / "check",
        ],
        check=True,
    )
    subprocess.run([tmp_path / "check", f], check=True)
