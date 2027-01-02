"""Check a nonconstant projected field, all 256 couplings, and the two output layouts."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid.geometric.reference import HATS
from gyrofluid.projected import reference, run
from gyrofluid.slope import connection
from gyrofluid.twist import reference as previous


def test_frozen_panel():
    assert len(run.STARTS) == 6 and len(set(run.PANEL)) == len(run.PANEL) == 20
    assert sum(r[-1] * (1 if r[:3] == run.RADIAL else 2) for r in run.PANEL) == 50000
    assert [r[-1] for r in run.PANEL] == [2000] * 8 + [1000] * 12
    assert run.ARMS == ("N", "P")
    for r in run.PANEL:
        radial = r[:3] == run.RADIAL
        times = range(4, 17) if radial else range(3)
        content = "".join(f"{i * 2e-6}\n" for i in times).encode()
        assert len(run.clocks(r, content)) == (2 if radial else 3)
        for code, count in ((3, 1), (4, 1), (0, 2 if radial else 3)):
            names = run.layout(r)(code, count)
            assert ("coupling.f64" in names) == ("polynomial.f64" in names) == radial
            assert ("fields.f64" in names) == ("quarters.f64" in names) == (not radial)
            assert ("final.f64" in names) == (radial and not code)
    with pytest.raises(ValueError):
        run.clocks(("00194", "k4_2_minus", 0, "P", 2000), content)
    with pytest.raises(ValueError):
        run.layout(("00222", "cold", 0, "N", 1000))
    with pytest.raises(ValueError):
        run.clocks(run.RADIAL, content)


def test_corner_identity():
    raw = np.random.default_rng(42).standard_normal((36, 16, 24, 8))
    u = reference.corners(raw, "P")
    np.testing.assert_array_equal(u[12:], raw[12:])
    np.testing.assert_array_equal(u[:, 1:], raw[:, 1:])
    np.testing.assert_array_equal(u[:12, 0, :, 4:], raw[:12, 0, :, 4:])
    np.testing.assert_array_equal(reference.corners(raw, "N"), previous.corners(raw, "N"))
    with pytest.raises(ValueError):
        reference.corners(raw, "C")


def test_cpp_overlap_and_integration(tmp_path):
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("requires C++17")
    src = tmp_path / "check.cpp"
    src.write_text(r"""
#include "projected/modes.hpp"
#include <iomanip>
int main(){
    using namespace projected;
    std::cout << std::setprecision(17);
    for (int x=0;x<gf::LCFS;++x) {
        double l[Y],r[Y],dest[8]={};
        for(int j=0;j<Y;++j){l[j]=3.1;r[j]=-1.5;}
        lower(x,7,l,r,dest);
        if(dest[0]!=l[0] || dest[1]!=r[0] || dest[2]!=l[0] || dest[3]!=r[0])return 1;
        for(int j=0;j<Y;++j)std::cin>>l[j]>>r[j];
        for(int j=0;j<Y;++j){
            lower(x,j,l,r,dest);
            for(int k=0;k<4;++k)std::cout<<dest[k]<<' ';
        }
    }
    odd::Block v(odd::fields);
    for(auto &a:v)std::cin>>a[7];
    snapshot(v,1);
    dump("polynomial.f64",polynomial);
    return std::cin.fail();
}
""")
    exe = tmp_path / "test"
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-DGF_TEST",
            "-DGF_DRIVE_Y=24",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(Path(run.__file__).resolve().parents[1]),
            str(src),
            "-o",
            str(exe),
        ],
        check=True,
    )
    rng = np.random.default_rng(2027)
    top = rng.standard_normal((12, 24, 2))
    raw = np.zeros((36, 16, 24, 8))
    raw[:12, -1, :, 4:6] = top
    raw[:12, -1, :, 6:] = np.roll(top, -1, axis=1)
    raw[:12, 0, :, 4:] = rng.standard_normal((12, 24, 4))
    rates = rng.standard_normal((2, 16, 24, 8))
    values = np.concatenate((top.ravel(), rates.ravel()))
    result = subprocess.check_output(
        [exe], input=" ".join(map(str, values)), cwd=tmp_path, text=True
    )
    mapped = reference.corners(raw, "P")
    np.testing.assert_allclose(
        np.fromstring(result, sep=" ").reshape(12, 24, 4),
        mapped[:12, 0, :, :4],
        rtol=0.0,
        atol=2e-13,
    )
    np.testing.assert_allclose(
        (mapped @ HATS)[:2], connection.remapped(raw @ HATS, "P")[:2], atol=1.0e-13
    )
    poly = np.fromfile(tmp_path / "polynomial.f64", "<c16").reshape(reference.POLYNOMIAL)
    expected = np.fft.rfft(rates @ reference.BASIS.T / 8, axis=2, norm="forward")[
        :, :, 11
    ] * np.sqrt(2)
    np.testing.assert_allclose(poly[1, ..., 7], expected, atol=1.0e-14)
    assert np.count_nonzero(poly) == expected.size


def test_mode_selection():
    rng = np.random.default_rng(42)
    geo = np.ones((2, 16, 8, 20))
    geo[..., 3] = 0
    phi = np.broadcast_to(reference.BASIS[1], (2, 16, 24, 8)).copy()
    phi[1] *= -1
    density = rng.standard_normal((1, 16, 24, 1)) * reference.BASIS[1]
    density = np.repeat(density, 2, axis=0)
    actions = reference.transport(geo, density, phi)
    assert abs(actions[:, 1, 4, 0, 1]).max() > 1.0
    actions[:, 1, [1, 4], 0, 1] = 0
    np.testing.assert_allclose(actions, 0, atol=1.0e-9)


def test_reject_incomplete_matrix():
    full = np.zeros(reference.POLYNOMIAL, complex)
    split = np.zeros(reference.COUPLING, complex)
    checks = np.zeros((11, 2, 16, 5, 60), complex)
    assert reference.check(full, split, checks) == 0.0
    split[4, 3, 1, 1, 0, 4] = 2j
    with pytest.raises(AssertionError):
        reference.check(full, split, checks)
    full[..., 58] = 1
    with pytest.raises(ValueError):
        reference.check(full, split, checks)
