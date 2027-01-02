"""Fixed doses, clocks, output retention and the Fourier symbol of mean transport."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.drift import operator, run
from gyrofluid.flux import origin


def test_roster():
    assert len(set(run.PANEL)) == len(run.PANEL) == 16
    assert run.ARMS == tuple("NZCSLHRT")
    assert sum(q[-1] for q in run.PANEL) == 24000
    t = "".join(f"{i * 2e-6}\n" for i in range(4, 17)).encode()
    for q in run.PANEL:
        assert q[:3] == ("00194", "radial", 4)
        assert run.clocks(q, t) == [8e-6, 5 * 2e-6]
    for q in [("00222", "radial", 6), ("00194", "cold", 0), ("00194", "radial", 4, "I", 1000)]:
        with pytest.raises(ValueError):
            run.clocks(q, t)
    for code, n in [(0, 2), (3, 1), (4, 1)]:
        files = run.outputs(code, n)
        assert {"origin.f64", "budget.f64", "flow.f64", "density.f64"} <= files
        assert ("handoff.f64" in files) == (code == 0)


def test_scales(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("needs C++17")
    source = tmp_path / "test.cpp"
    source.write_text(r"""
#include "drift/mean.hpp"
#include <iostream>
int main() {
    using namespace advection;
    for(char m : std::string("NZCSLHRT")) {
        auto k=scales(m);
        std::cout << m << ' ' << k.common << ' ' << k.shear << ' ' << k.second
                  << ' ' << shift(7.,-3.,k)+7. << ' ' << shift(-3.,7.,k)-3. << '\n';
    }
    try { scales('X'); return 1; } catch(const std::runtime_error &) {}
}
""")
    exe = tmp_path / "verify"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-DGF_TEST",
            "-DGF_DRIVE_Y=24",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(Path(run.__file__).resolve().parents[1]),
            str(source),
            "-o",
            str(exe),
        ],
        check=True,
    )
    lines = subprocess.check_output([exe], text=True).splitlines()
    for key, line in zip(run.ARMS, lines, strict=True):
        arm, *values = line.split()
        assert key == arm
        a, b, r = run.SCALES[key]
        np.testing.assert_allclose(np.array(values, float), [a, b, r, 2 * a + 5 * b, 2 * a - 5 * b])


@pytest.mark.parametrize("arm", run.ARMS)
def test_symbol_against_faces(arm):
    rng = np.random.default_rng(2027)
    v = rng.normal(size=(2, 16, 8))
    n = 2 + rng.normal(size=(2, 16, 24, 8))
    a, b, _ = run.SCALES[arm]
    flow = (a * v.mean(0) + b * (v - v.mean(0)))[:, :, None] * n
    face = (origin.trace(flow, 1, 1) + np.roll(origin.trace(flow, 1, -1), -1, axis=2)).mean(-1) / 2
    rate = (np.roll(face, 1, axis=2) - face) / start.STEP[1]
    direct = rate @ np.exp(-1j * operator.THETA * np.arange(24)) * np.sqrt(2) / 24
    parts = operator.coefficients(v, n, arm)
    np.testing.assert_allclose(parts.sum(-1), direct, atol=2.0e-12)
    if a == 0:
        assert not parts[..., :2].any()
    if b == 0:
        assert not parts[..., 2:].any()


def test_mean_shear_mixes_opposite_into_common():
    v = np.ones((2, 16, 8))
    v[1] *= -1
    n = np.broadcast_to(
        np.cos(np.arange(24) * operator.THETA)[None, None, :, None], (2, 16, 24, 8)
    ).copy()
    n[1] *= -1
    y = operator.coefficients(v, n)
    np.testing.assert_allclose(y[0], y[1])
    assert not y[..., [0, 1, 3]].any()
    np.testing.assert_allclose(
        y[..., 2], -1j * np.sin(operator.THETA) / start.STEP[1] / np.sqrt(2), atol=1.0e-12
    )
