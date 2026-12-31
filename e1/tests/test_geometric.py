"""Static coefficients, CLI binding, source normalization and flux identities."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.geometric import chart
from gyrofluid.limiter import drop, run


def synthetic():
    a = np.zeros((20, 36, 16))
    x, z = np.indices((36, 16))
    t = (z + 0.5) * np.pi / 8
    a[0] = (2 + x * 0.03) * (1 + 0.12 * np.cos(t))
    a[1] = 1.7 + 0.13 * np.cos(t) + 0.0001 * x
    a[2] = 1.0
    a[3] = (0.1 + x * 0.001) * (z - 7.5) * 0.003
    a[4] = 0.002 * (1 + 0.1 * np.cos(t) + 0.012 * x)
    a[5] = 0.003 * (1 - 0.02 * np.cos(t))
    a[14] = 1e-5 * (2 + 0.1 * np.cos(t))
    a[15] = 1e-7 * (z - 7.5)
    a[16] = 1.2e-5
    a[17:] = 1 / (np.sum(a[0]) * 24 * np.prod(start.STEP))
    return a


def test_chart():
    g = synthetic()
    v = chart.nodal(g)
    metric = chart.polarization(g)
    assert v.shape == (36, 16, 8, 20)
    assert np.all(v[..., :3] > 0)
    np.testing.assert_array_equal(v[..., [0, 1, 4, 5], :], v[..., [2, 3, 6, 7], :])
    np.testing.assert_allclose(v[..., 0].mean(-1), g[0], rtol=1.0e-14)
    np.testing.assert_allclose(
        v[..., 2] * v[..., 1] * v[..., 5], start.RHO * v[..., 0], rtol=1.0e-14
    )
    ell = np.stack((v[..., 12], np.zeros_like(v[..., 12]), v[..., 13]), axis=-1)
    np.testing.assert_allclose(np.cross(v[..., 3:6], ell), v[..., 9:12], rtol=1e-14)
    np.testing.assert_allclose((v[..., 9:12] * ell).sum(-1), 0.0, atol=2.0e-15)
    np.testing.assert_allclose(metric[:, :, 0], drop.periodic(g[14]))
    assert np.all(metric[..., 0] * metric[..., 2] > metric[..., 1] ** 2)
    for k in range(17, 20):
        np.testing.assert_allclose(
            np.sum(v[..., k] * v[..., 0]) * 24 * np.prod(start.STEP) / 8, 1.0
        )
    np.testing.assert_allclose(v[:, 0, 0, 3], -v[:, -1, 4, 3], atol=1e-16)
    assert np.max(abs(v[:, 0, 0, 3])) > 0.001


def test_zero_gradients():
    g = synthetic()
    for i in [0, 1, 3, 4, 5]:
        g[i] = g[i, 0, 0]
    v = chart.nodal(g)
    np.testing.assert_allclose(v[..., 6:14], 0.0, atol=2 * np.finfo(float).eps / start.STEP[0])
    assert chart.packet(g).startswith(g.transpose(1, 2, 0).astype("<f8").tobytes())


def test_ellipticity_reject():
    g = synthetic()
    g[15] = 1.0
    with pytest.raises(ValueError):
        chart.polarization(g)
    g = synthetic()
    g[5] = 0
    with pytest.raises(ValueError):
        chart.nodal(g)


@pytest.mark.parametrize("ny", [24, 48])
def test_field_transport_budget(ny, tmp_path):
    from gyrofluid.spatial import cases

    g = synthetic()
    f = np.zeros((9, 36, ny, 16, 8))
    f[:2, ..., 0] = f[4:6, ..., 0] = 1.0
    f[6:8, ..., 0] = 2.0
    f[0, 11, 0, 0, 3] = 0.002
    f[1, 10, 1, 15, 2] = 0.005
    f[2, 12, 2, 15, 1] = 0.003
    f[5, 0, 4, 15, 5] = 0.001
    packet = tmp_path / "input"
    geometry = tmp_path / "geometry"
    packet.write_bytes(cases.packet(g, f))
    geometry.write_bytes(chart.packet(g))
    target = tmp_path / "check"
    src = Path(chart.__file__).parent
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-DGF_TEST",
            f"-DGF_DRIVE_Y={ny}",
            "-O2",
            "-Wall",
            "-Werror",
            "-Wextra",
            src / "check.cpp",
            "-o",
            target,
        ],
        check=True,
    )
    subprocess.run([target, packet, geometry], check=True)
    assert np.frombuffer(geometry.read_bytes(), "<f8").size == 36 * 16 * 9 * 20 + 36 * 17 * 3


def test_worker_geometry_identity(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OUT", str(tmp_path / "out"))
    job = ["00222", 24, 6, "wet", 6, 1000, 2.0e-6]
    for name in ("input", "geometry", "out"):
        (tmp_path / name).mkdir()
    packet = tmp_path / "input" / (run.stem(job) + ".bin")
    packet.write_bytes(b"input")
    static = tmp_path / "geometry/00222.bin"
    static.write_bytes(b"chart")
    exe = tmp_path / "evolve24"
    exe.write_bytes(b"exe")

    def fake(cmd, *, cwd, stdout, stderr, check):
        assert cmd == [exe, packet, "6", "1000", "2e-06", "pressure", static]
        stdout.write(b"log")
        for k, n in [
            ("trace.csv", 1),
            ("modes.csv", 1),
            ("origin.f64", 884736),
            ("failure.f64", 10616832),
        ]:
            with (cwd / k).open("xb") as f:
                f.truncate(n)
        return subprocess.CompletedProcess(cmd, 3)

    monkeypatch.setattr(run.subprocess, "run", fake)
    assert run.solve(job, geometric=True) == 3
    r = json.loads((tmp_path / "out" / run.name(job) / "receipt.json").read_bytes())
    assert r["geometry"] == run.digest(static)
