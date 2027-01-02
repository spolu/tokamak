"""The intervention must change only a known odd term at a fixed state."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.flux import origin
from gyrofluid.slope import ledger, run


def test_roster():
    assert tuple(run.ARMS) == tuple("NADIOVXYZ")
    assert len(set(run.PANEL)) == len(run.PANEL) == 18
    assert sum(r[-1] for r in run.PANEL) == 27000
    t = "".join(f"{i * 2e-6}\n" for i in range(4, 17)).encode()
    for i, r in enumerate(run.PANEL):
        assert r[:3] == ("00194", "radial", 4) and r[-1] == (2000 if i < 9 else 1000)
        assert run.clocks(r, t) == [8e-6, 5 * 2e-6]
    for r in [("00222", "radial", 6), ("00194", "cold", 0), ("00194", "radial", 4, "S", 2000)]:
        with pytest.raises(ValueError):
            run.clocks(r, t)
    for code, n in [(0, 2), (3, 1), (4, 1)]:
        files = run.outputs(code, n)
        assert {"origin.f64", "slope.f64", "density.f64"} <= files
        assert ("handoff.f64" in files) == (code == 0)


def test_indices_and_accepted_bins(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++17")
    source = tmp_path / "check.cpp"
    source.write_text(r"""
#include "slope/odd.hpp"
#include <iostream>
int main() {
    for (char arm: std::string("NADIOVXYZ")) {
        std::cout << arm;
        for (int j=0;j<odd::cols;++j) {
            odd::Rates r{};r[j]=1;
            if (odd::selected(r,arm)) std::cout << ' ' << j;
        }
        std::cout << '\n';
    }
    auto &b=odd::bank;
    b.steps=1000;
    try {b.commit(0,1.); return 1;} catch(const std::runtime_error &) {}
    for(int step=0;step<101;++step) {
        b.phases=3;
        b.pending[8+2][1]=6;
        b.pending[8][1]=-6;
        b.commit(step,.25);
    }
    b.phases=1;b.pending[8][1]=24;
    b.write();
}
""")
    exe = tmp_path / "check"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-DGF_TEST",
            "-DGF_DRIVE_Y=24",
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
    lines = subprocess.check_output([exe], cwd=tmp_path, text=True).splitlines()
    for k, line in zip(run.ARMS, lines[:-1], strict=True):
        name, *terms = line.split()
        assert name == k and tuple(map(int, terms)) == run.CUTS[k]
    a = np.fromfile(tmp_path / "slope.f64", "<c16").reshape(ledger.SHAPE)
    assert lines[-1].startswith("SLOPE 101 1 ") and np.count_nonzero(a) == 2
    np.testing.assert_allclose(
        a[1:3, 0, 0, 1, 1], np.array([25.0, 0.25]) * np.sqrt(2) / 24 * np.exp(-2j * np.pi * 11 / 24)
    )


def test_physical_symbol_and_linear_null():
    rng = np.random.default_rng(42)
    for continuous in (False, True):
        values = rng.normal(size=(2, 16, 24, 8))
        low = ledger.LOW
        if continuous:
            l = values[..., low].copy()
            r = np.roll(l, -1, axis=2)
            avg = (l + r) / 2
            slope = (r - l) / (2 * np.sqrt(3))
            values[..., low] = avg - slope
            values[..., low + 2] = avg + slope
        a = ledger.harmonic(values)
        actual = ledger.symbol(
            (a[..., low] + a[..., low + 2]) / 2, (a[..., low + 2] - a[..., low]) / 2
        )
        face = (origin.trace(values, 1, 1) + np.roll(origin.trace(values, 1, -1), -1, axis=2)) / 2
        direct = (
            (values[..., low] + values[..., low + 2] - face - np.roll(face, 1, axis=2))
            * np.sqrt(3)
            / start.STEP[1]
        )
        np.testing.assert_allclose(actual, ledger.harmonic(direct), atol=2e-12)
        if continuous:
            np.testing.assert_allclose(actual, 0, atol=2e-12)


@pytest.mark.parametrize("scheme", run.ARMS)
def test_forbid_wrong_transfer(scheme):
    v = np.zeros(ledger.SHAPE, complex)
    for k in run.CUTS[scheme]:
        v[1, 1, :, 1:, k] = 0.4 + 0.3j
    v[1, 1, :, 1:, 58] = -0.1 * v[1, 1, :, 1:, :58].sum(-1)
    v[..., 59] = v[..., :59].sum(-1)
    ledger.check(v, scheme)
    v[1, 0, 0, 1, 58:] += 1
    with pytest.raises(AssertionError):
        ledger.check(v, scheme)


def test_parallel_mass():
    l, r, w = ledger.faces(2)
    for side in (l, r):
        np.testing.assert_allclose(np.bincount(side, weights=w), np.ones(768))
    assert np.all(l // 384 == r // 384)
