"""One-interval face assignment, independent algebra and three-stage accounting."""

import shutil
import subprocess
from pathlib import Path

import pytest

from gyrofluid.flux import run


def test_roster():
    assert len(set(run.PANEL)) == len(run.PANEL) == 16
    assert {q[-2] for q in run.PANEL} == set("NIOXYMDB")
    assert sum(q[-1] for q in run.PANEL) == 24000
    t = "".join(f"{i * 2e-6}\n" for i in range(4, 17)).encode()
    for q in run.PANEL:
        assert q[:3] == ("00194", "radial", 4)
        assert run.clocks(q, t) == [8e-6, 5 * 2e-6]
    for q in [("00222", "radial", 6), ("00194", "cold", 0), ("00194", "radial", 4, "N", 1500)]:
        with pytest.raises(ValueError):
            run.clocks(q, t)
    with pytest.raises(ValueError):
        run.clocks(run.STARTS[0], b"8e-6\n10e-6\n")


def test_evidence():
    for code, n, fn in [(0, 2, "final.f64"), (3, 1, "failure.f64"), (4, 1, "timeout.f64")]:
        files = run.outputs(code, n)
        assert {"origin.f64", "budget.f64", "density.f64", fn} <= files
        assert ("handoff.f64" in files) == (code == 0)


def test_trace_and_stages(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("needs C++17")
    source = tmp_path / "test.cpp"
    source.write_text(r"""
#include "flux/budget.hpp"
#include <cassert>
#include <random>
int main() {
    using namespace flux;
    for(char m:std::string("NIOXYMDB")) {
        for(int x=0;x<36;x++) for(int k=0;k<3;k++) {
            auto f=rule(m,k,x);
            std::string chosen=x>1 || k==2 ? "" : k==1 ? "YM" : x==0 ? "IXM" : "OXM";
            assert(f.product==(chosen.find(m)!=std::string::npos));
            assert(f.penalty==((x<2 && ((m=='D' && k==0)||(m=='B' && k==1)))?.5:1.));
        }
    }
    std::mt19937 engine(42);
    std::uniform_real_distribution<double> draw(-3.,3.);
    auto t=[](double u,double v) {return near_weight*u+far_weight*v;};
    for(int i=0;i<1000;i++){
        double a=draw(engine), b=draw(engine),u=draw(engine),v=draw(engine);
        assert(std::abs(t(a,b)*t(u,v)-t(a*u,b*v)-product_delta(a,b,u,v))<2.e-14);
        assert(product_delta(a,a,u,v)==0 && product_delta(a,b,u,u)==0);
    }
    Budget bank;
    bank.steps=1000;
    bank.phases=3;
    bank.pending[4][7]=15;
    bank.commit(0,2.);
    assert(bank.saved[cells+4][7]==5 && bank.pending[4][7]==0 && bank.count==1 && !bank.phases);
    try {bank.commit(1,.1);return 1;} catch(const std::runtime_error &) {}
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
    subprocess.run([str(exe)], check=True)
