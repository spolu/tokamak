"""Lock both ends, the two distinct shifts, and the isolated four-microsecond roster."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import inputs, start
from gyrofluid.geometric import reference
from gyrofluid.twist import run, static
from gyrofluid.twist.reference import corners, remap, shift


def test_roster():
    assert len(run.PANEL) == len(set(map(run.name, run.PANEL))) == 196
    assert len(run.STARTS) == 18 and len({p for j in run.PANEL for p in run.paths(j)}) == 38
    assert sum(2 * j[-1] for j in run.PANEL) == 532000
    for sid, k in (("00194", 11), ("00222", 7)):
        for scheme in "CTFZORN":
            jobs = [j for j in run.PANEL if j[0] == sid and j[3] == scheme]
            assert {j[-1] for j in jobs if j[1] == "cold"} == {1000, 2000}
            assert {(*run.PROBES[j[:3]], j[-1]) for j in jobs if j[1] != "cold"} == {
                (i, f, s, n)
                for i in (4, k)
                for f, n in [(1, 1000), (2, 1000), (1, 2000)]
                for s in ["plus", "minus"]
            }


def test_timing_and_evidence():
    good = b"0\n2.002e-6\n4.003e-6\n"
    assert run.clocks(run.PANEL[0], good)[-1] == 4.003e-6
    for other in (good + b"6.004e-6\n", good[2:], good.replace(b"2.002", b"1.0")):
        with pytest.raises(ValueError):
            run.clocks(run.PANEL[0], other)
    for code, extra in [(0, set()), (3, {"failure.f64"}), (4, {"timeout.f64"})]:
        assert run.outputs(code, 2) == extra | {
            "origin.f64",
            "fields.f64",
            "quarters.f64",
            "trace.csv",
            "cuts.f64",
            "density.f64",
            "edge.f64",
            "run.log",
            "modes.csv",
        }


def test_reverse_is_transpose_not_inverse():
    rng = np.random.default_rng(42)
    a, b = rng.standard_normal((2, 24))
    delta = shift(3.5)
    np.testing.assert_allclose(
        np.dot(a, remap(b, delta)), np.dot(remap(a, -delta), b), atol=1.0e-12
    )
    assert np.linalg.norm(remap(remap(a, delta), -delta) - a) > 0.1
    v = rng.standard_normal((36, 16, 24, 8))
    np.testing.assert_array_equal(corners(v, "C"), corners(v, "T"))
    np.testing.assert_array_equal(corners(v, "F"), corners(v, "Z"))
    for arm in run.ARMS:
        b = corners(v, arm)
        np.testing.assert_array_equal(v[12:], b[12:])
        np.testing.assert_array_equal(v[:, 1:-1], b[:, 1:-1])
        for z, sl in [(0, slice(4)), (-1, slice(4, 8))]:
            np.testing.assert_allclose(
                b[:12, z, :, sl].mean(axis=1), v[:12, -1, :, 4:].mean(axis=1), atol=1.0e-14
            )
    with pytest.raises(ValueError):
        corners(v, "?")


def test_native_maps(tmp_path):
    if not shutil.which("c++"):
        pytest.skip("C++17 required")
    src = Path(start.__file__).parent / "twist/check.cpp"
    inputs.guard(tmp_path, src.parent)
    exe = tmp_path / "check"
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
            src,
            "-o",
            exe,
        ],
        check=True,
    )
    base = np.zeros((36, 16, 20))
    base[..., 0:3] = 1
    base[..., 17:] = 1 / (0.12 * 0.18426927174562848 * (2 * np.pi - 1.0e-10))
    nodal = np.broadcast_to(base[:, :, None], (36, 16, 8, 20)).copy()
    metric = np.broadcast_to([1.0, -0.1, 1.3], (36, 17, 3))
    packet = tmp_path / "packet"
    geo = tmp_path / "geometry"
    packet.write_bytes(base.tobytes() + bytes(2 * 36 * 16 * 24 * 8 * 6 * 8))
    geo.write_bytes(base.tobytes() + nodal.tobytes() + metric.tobytes())
    rng = np.random.default_rng(77)
    rho = rng.standard_normal((2, 36, 16, 24, 8))
    rho[1] = rho[1, :, :, :1]
    planes = np.stack(
        [reference.real_corners(nodal[..., 0], metric, r, free_ends=True) for r in rho]
    )
    for arm in run.ARMS:
        row = static.check(exe, packet, geo, arm, rho, planes)
        assert row["edges"] == (288 if arm in ("T", "Z") else 576)
        assert row["mixed_rel"] < 1.0e-11 and row["zonal_rel"] < 1.0e-11
