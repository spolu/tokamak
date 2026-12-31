"""Balance and trace tests for both native resolutions, no archived data."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.limiter import panel
from gyrofluid.spatial import cases


@pytest.mark.parametrize("ny", [24, 48])
def test_local_weak_form_and_switch(ny, tmp_path: Path):
    # Nonuniform Jacobian and oblique metric; perturbations straddle the
    # closed/open cut, both sides of the scheme switch and the twist.
    chart = np.zeros((20, 36, 16))
    chart[0] = 1 + np.arange(36)[:, None] / 36
    chart[1] = 1.4
    chart[2] = 1.0
    chart[3:6] = np.array([0.002, 0.004, 0.001])[:, None, None]
    chart[6:12] = 0.001
    chart[12:14] = 0.01
    chart[14:17] = np.array([3.0e-6, 1.0e-7, 4.0e-6])[:, None, None]
    chart[17:] = 1 / (np.sum(chart[0]) * 24 * np.prod(start.STEP))
    m = np.zeros((9, 36, ny, 16, 8))
    m[:2, ..., 0] = 1.0
    m[4:6, ..., 0] = 1
    m[6:8, ..., 0] = 2
    m[1, 10, 3, 0, 2] = 0.001
    m[0, 11, 7, 15, 3] = 0.002
    m[0, 12, 8, 7, 5] = 0.0001
    m[2, 12, 1, 0, 4] = 0.03
    m[3, 35, 0, 15, 6] = -0.04
    m[5, 34, 7, 15, 1] = 0.055
    f = tmp_path / "test.bin"
    f.write_bytes(cases.packet(chart, m))
    src = Path(panel.__file__).parent
    flags = [
        "c++",
        "-std=c++17",
        "-DGF_TEST",
        f"-DGF_DRIVE_Y={ny}",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
    ]
    subprocess.run([*flags, src / "check.cpp", "-o", tmp_path / "check"], check=True)
    subprocess.run([tmp_path / "check", f], check=True)
    # Separate actual hybrid traces from extrapolations never used for fluxes.
    test = tmp_path / "screen.cpp"
    test.write_text("""
#define GF_EVOLVE_LIBRARY
#include "spatial/evolve.cpp"
int main() {
 using namespace spatial;
 auto v=ladder::inject<2>(1.);
 Grid<2> f(2*nodes,v),z(2*nodes,Row<2>{1.,0.,1.,1.});
 auto set=[&](int cell,int bit) {
    std::fill(f.begin(),f.end(),v);
    for(int j=0;j<8;j++)f[cell*8+j][0]=(j&bit)?1.9:.1;
    return screen<2>(f,z);
 };
 auto collar=set(at(11,0,0),4), core=set(at(10,0,0),1), y=set(at(12,0,0),2);
 if(collar.actual_faces||collar.actual_corners||!collar.faces||!collar.corners)return 1;
 if(core.faces!=core.actual_faces||core.corners!=core.actual_corners||!core.faces)return 2;
 if(y.actual_faces!=y.faces||y.corners!=y.actual_corners||!y.faces)return 3;
 return 0;
}
""")
    subprocess.run([*flags, "-I", src.parent, test, "-o", tmp_path / "screen"], check=True)
    subprocess.run([tmp_path / "screen"], check=True)
