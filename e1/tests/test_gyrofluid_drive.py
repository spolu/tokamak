import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import drive, penalty, start


def test_independent_response_panel():
    roster = drive.roster()
    assert len({drive.name(row) for row in roster}) == len(roster) == 68
    for sid in ("00194", "00222"):
        assert [row[1] for row in roster if row[0] == sid and row[5] == 0] == [0]
        for k in (2, 7, 11):
            assert {row[2] for row in roster if row[:2] == (sid, k)} == set(drive.TESTS)


@pytest.mark.parametrize("ny", [24, 48, 96])
def test_probe_seed_and_source(tmp_path, ny):
    if not shutil.which("c++"):
        pytest.skip("C++17 required")
    g = np.zeros((20, 36, 16))
    g[0:3] = 1
    g[7] = 0.002
    g[10] = -0.003
    g[14] = g[16] = 2.0e-6
    g[17:] = 1 / (np.prod(start.STEP) * np.prod(start.GRID))
    q = np.ones((2, 4, *start.GRID))
    q[:, 1] = 0
    q[:, 2] = 1.5
    (tmp_path / "test.bin").write_bytes(start.pack(g, q))
    source = tmp_path / "test.cpp"
    source.write_text(r"""
#define GF_DRIVE_TEST
#include "drive.cpp"
int main(){
    Geo g(M);Field f(2*N),rhs(2*N);
    for(bool flow:{false,true}){
        load("test.bin",g,f,11,1.e-6,flow);
        shift(g);
        for(int s=0;s<2;s++){
            double norm=0;
            for(const auto& m:g)norm+=m.core[s]*m.j*Y*volume;
            if(std::abs(norm-1)>1.e-12||g[4*Z].core[s]<=g[0].core[s])return 3;
        }
        for(int i=0;i<2*N;i++){
            V v=primitive(f[i]);
            if(std::abs(v.h-1)>1.e-12||v.p!=1||f[i%N].n!=f[i%N+N].n)return 4;
        }
        Model m(g,.5,1.,true,true);
        m.sealed_inner=true;
        auto budget=m.rhs(f,rhs);
        double actual=0;
        for(int i=0;i<N;i++)actual+=(rhs[i].h+rhs[N+i].h)*volume;
        if(std::abs(actual-budget.energy)>1.e-9||budget.heating[0]!=m.input)return 5;
        Projection spectral;
        spectral.sample(std::cout,m,f,flow?1:0);
        if(!flow){
            m.penalty[1]=.25;
            Field weak(2*N);
            m.rhs(f,weak);
            std::ofstream out("projected.txt");
            for(int s=0;s<2;s++){
                double num=0,den=0;
                for(int i=s*N;i<(s+1)*N;i++){
                    const double q=f[i].n-1;
                    num+=q*(rhs[i].n-weak[i].n);
                    den+=q*q;
                }
                out<<std::setprecision(16)<<-num/den*cs*1.e-6/.75<<std::endl;
            }
        }
    }
}
""")
    exe = tmp_path / "check"
    subprocess.run(
        [
            "c++",
            "-O1",
            "-std=c++17",
            f"-DGF_DRIVE_Y={ny}",
            "-I",
            Path(drive.__file__).parent,
            source,
            "-o",
            exe,
        ],
        check=True,
    )
    with (tmp_path / "s.csv").open("xb") as output:
        subprocess.run([exe], cwd=tmp_path, check=True, stdout=output)
    np.testing.assert_allclose(
        np.loadtxt(tmp_path / "projected.txt"), penalty.rates(g, q, ny, 11), rtol=1.0e-7
    )
    density, flow = np.split(np.loadtxt(tmp_path / "s.csv", delimiter=","), 2)
    envelope = np.exp(-0.5 * ((np.arange(36) + 0.5) * start.STEP[0] / 0.0036) ** 2)
    expected = 1.0e-6 * np.sqrt(np.mean(envelope**2) / 2)
    for arr, col in ((density, 2), (flow, 8)):
        assert arr.shape == (ny // 2, 14)
        np.testing.assert_allclose(arr[10, col], expected, rtol=1.0e-5)
        assert np.max(np.delete(arr[:, col], 10)) < 1.0e-15
        np.testing.assert_array_equal(arr[:, 11:], 0.0)
    np.testing.assert_array_equal(density[:, 2], density[:, 5])
    np.testing.assert_array_equal(flow[:, 2:8], 0.0)
