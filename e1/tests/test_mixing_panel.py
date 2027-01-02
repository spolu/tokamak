"""Synthetic controls for first-face products, frozen speeds and lift signs."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.mixing import reference, run
from gyrofluid.projected import penalty, sign


def test_frozen_mixing_panel():
    assert len(run.PANEL) == len(set(run.PANEL)) == 40
    assert sum(r[-1] * (1 if r[:3] == run.RADIAL else 2) for r in run.PANEL) == 100000
    for arm in "NPXM":
        assert run.field(arm) == ("N" if arm == "N" else "P")
        for req in run.old.PANEL:
            if req[3] != "N":
                continue
            j = (*req[:3], arm, req[-1])
            assert j in run.PANEL
            assert ("powers.f64" in run.layout(j)(0, 2)) == (req[:3] == run.RADIAL)
    with pytest.raises(ValueError):
        run.clocks(("00194", "radial", 4, "Y", 1000), b"")
    with pytest.raises(ValueError):
        run.field("Z")


def test_channel_deletion():
    rng = np.random.default_rng(42)
    s = rng.uniform(0, 4, (16, 24, 4))
    d = rng.normal(size=s.shape) + 2
    orig, _, bg, top, x = np.moveaxis(reference.products("X", s, d), -1, 0)
    m = reference.products("M", s, d)[..., -1]
    np.testing.assert_array_equal(top, m)
    np.testing.assert_allclose(orig - bg, x, atol=1.0e-14)
    np.testing.assert_allclose(x.mean(1), orig.mean(1))
    wave = d - d.mean(1, keepdims=True)
    np.testing.assert_allclose(reference.products("X", s, wave)[..., -1], s * wave, atol=1.0e-14)
    assert (x * d < 0).any() and np.all((x * d).sum(1) >= 0) and np.all((x * wave).sum(1) >= 0)
    assert np.all(m * d >= orig * d)
    assert (np.conj(penalty.spectrum(d)) * penalty.spectrum(m)).real.min() > -1e-14


def test_conservative_lift():
    rng = np.random.default_rng(4666)
    geo = rng.uniform(0.4, 2.0, (2, 16, 8, 20))
    j = geo[..., 0]
    v = rng.normal(size=(16, 4)) + 1j * rng.normal(size=(16, 4))
    h = reference.lift(geo, v)
    assert sign.identity(h, j) < 1.0e-14
    nodal = h @ reference.reference.BASIS * j
    np.testing.assert_allclose(nodal.sum(0).reshape(16, 4, 2).sum(2), 0, atol=2.0e-12)
    np.testing.assert_allclose(nodal[1].reshape(16, 4, 2).sum(2), v / start.STEP[0], atol=1e-12)


def test_frozen_spectrum():
    # Independently differentiate the conservative radial flux using complex steps.
    rng = np.random.default_rng(908)
    g = rng.normal(size=(2, 16, 8, 20))
    state = rng.uniform(0.5, 2.0, (2, 2, 16, 24, 8, 4))
    state[..., 1] -= 1.25
    state[..., 2] += 4
    phi = rng.normal(size=(2, 16, 24, 8)) * 0.001
    radius = reference.radius(g, state, phi)
    for i in np.ndindex(2, 4):
        x, j = i
        z, y, l = 3 * j, 5 * j, j * 2 + x
        site = g[x, z, l]
        U = state[0, x, z, y, l]
        v = phi[x, z, y]
        a = np.cross(
            site[3:6],
            [
                (v[l | k] - v[l & ~k]) * np.sqrt(3) / dx
                for k, dx in zip((1, 2, 4), start.STEP, strict=True)
            ],
        )[0]

        def flux(w, a=a, site=site):
            n, m, e, p = w
            u = m / n
            h = p / n
            t = 2 * (e - p) / n - u * u
            v2 = u * u + t
            v3 = u**3 + 3 * u * t
            v4 = u**4 + 6 * u * u * t + 3 * t * t
            return (
                a * w
                - n * site[6] * np.array([v2, v3, v4 / 2 + v2 * h, v2 * h])
                - n * site[9] * np.array([h, u * h, v2 * h / 2 + 2 * h * h, 2 * h * h])
            )

        jac = np.stack([flux(U + 1e-25j * direction).imag / 1e-25 for direction in np.eye(4)])
        assert radius[x, z, y, l] == pytest.approx(abs(np.linalg.eigvals(jac)).max(), rel=1e-11)
    assert (radius.reshape(2, 16, 24, 4, 2).max((0, 4)) <= penalty.speeds(g, state, phi)[0]).all()


def test_cpp_face_products(tmp_path):
    path = tmp_path / "check.cpp"
    exe = tmp_path / "check"
    path.write_text("""
#include "mixing/face.hpp"
#include <iostream>
#include <iomanip>
int main(){
 using namespace mixing;
 Line s{},d{};
 for(double &v:s)std::cin>>v;
 for(double &v:d)std::cin>>v;
 Split p(s,d);
 for(char arm:std::string("NPXM")){
  std::cout<<width(arm)<<' ';
  for(int y=0;y<Y;++y)for(double v:p.products(s[y],d[y],arm))std::cout<<std::setprecision(17)<<v<<' ';
 }
}
""")
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-DGF_TEST",
            "-DGF_DRIVE_Y=24",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I" + str(Path(reference.__file__).parents[1]),
            path,
            "-o",
            exe,
        ],
        check=True,
    )
    rng = np.random.default_rng(7)
    s = rng.uniform(0.05, 1.0, 24)
    d = rng.normal(size=24)
    result = subprocess.check_output([exe], input=" ".join(map(str, np.r_[s, d])), text=True)
    data = np.fromstring(result, sep=" ").reshape(4, -1)
    np.testing.assert_array_equal(data[:, 0], [0, 0, 1, 4])
    for arm, row in zip("NPXM", data, strict=True):
        a, b = [np.broadcast_to(v[None, :, None], (16, 24, 4)) for v in (s, d)]
        np.testing.assert_allclose(
            row[1:].reshape(24, 5), reference.products(arm, a, b)[0, :, 0], atol=1e-14
        )
