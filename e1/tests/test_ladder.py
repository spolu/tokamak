"""Independent tests of all four truncations, packet order, and rejected inputs."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial import hermite_e, laguerre

from gyrofluid import start
from gyrofluid.ladder import cases, run

HERE = Path(cases.__file__).parent
FLAGS = ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2"]


def test_packet_and_control(tmp_path):
    a = np.zeros((13, *start.GRID))
    a[:2] = start.N0
    speed = start.SPEED[:, None, None, None]
    a[4:6] = a[:2] * speed**2
    a[6:8] = 2 * a[4:6]
    a[9:13:2] = a[:2] * speed**3 * 0.04
    a[10:13:2] = a[:2] * speed**3 * 0.06
    a[8] = 154.2
    a[9, 15, 19, 3] *= -1
    g = np.zeros((20, 36, 16))
    g[:3] = 1.0
    g[14] = g[16] = 3e-6
    g[17:] = 1 / (np.prod(start.GRID) * np.prod(start.STEP))
    content = cases.packet(g, a)
    data = np.frombuffer(content, "<f8", offset=g.nbytes).reshape(2, 36, 16, 24, 6)
    np.testing.assert_allclose(data[0, 15, 3, 19], [1, 0, 1.5, 1, -0.04, 0.03])
    np.testing.assert_allclose(data[1, 15, 3, 19], [1, 0, 1.5, 1, 0.04, 0.03])
    a[8] *= -2
    assert content == cases.packet(g, a)
    a[0, 0, 0, 0] = -1
    with pytest.raises(ValueError, match="nonphysical"):
        cases.packet(g, a)
    path = tmp_path / "origin.bin"
    path.write_bytes(content)
    subprocess.run([*FLAGS, HERE / "check.cpp", "-o", tmp_path / "check"], check=True)
    subprocess.run([tmp_path / "check", path], check=True)


@pytest.fixture(scope="module")
def poly(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ladder")
    source = tmp / "rule.cpp"
    source.write_text(r"""
#include "basis.hpp"
#include <iomanip>
template<int D> void one() {
    ladder::Row<D> f;
    for (auto &v:f) std::cin >> v;
    for (double v:ladder::complete<D>(ladder::decompose<D>(f)))
        std::cout << std::setprecision(17) << v << ' ';
}
int main(){ one<2>();one<3>();one<4>();one<5>();return !std::cin; }
""")
    subprocess.run([*FLAGS, "-I", HERE, source, "-o", tmp / "rule"], check=True)
    return tmp / "rule"


def test_degree_closure_against_product_quadrature(poly):
    # Independent quadrature, nonzero skew and every retained mixed basis coefficient.
    x, a = hermite_e.hermegauss(10)
    y, b = laguerre.laggauss(7)
    weights = 1.37 * np.outer(a, b) / np.sqrt(2 * np.pi)
    v = (-0.41 + 1.3 * x)[:, None]
    w = (0.82 * y)[None, :]
    modes = [(d - 2 * j, j) for d in range(8) for j in range(d // 2 + 1)]
    inp, expected = [], []
    for d, order in zip(range(2, 6), cases.ORDERS, strict=True):
        dist = weights.copy()
        for i, (p, j) in enumerate(modes[4:order]):
            h = hermite_e.hermeval(x, [0.0] * p + [1.0])
            l = laguerre.lagval(y, [0.0] * j + [1.0])
            dist += weights * np.outer(h, l) * 0.0004 * (i + 1)
        raw = [np.sum(v**p * w**j * dist) for p, j in modes if p + 2 * j <= d + 2]
        expected.extend(raw)
        raw[2] = 0.5 * raw[2] + raw[3]
        inp.extend(raw[:order])
    result = subprocess.check_output([poly], input=" ".join(map(str, inp)), text=True)
    np.testing.assert_allclose(np.fromstring(result, sep=" "), expected, atol=1.0e-12, rtol=2.0e-12)


def test_roster_and_sequence():
    jobs = [
        [sid + "_" + name, k, sub, 8 if name == "cold" else 1, 2e-6]
        for sid in cases.MODES
        for name in ("cold", "growth", "early")
        for k in cases.ORDERS
        for sub in cases.STEPS
    ]
    assert len(run.roster(json.loads(json.dumps(jobs)))) == 48
    with pytest.raises(ValueError):
        run.roster(jobs[1:] + jobs[-1:])
    jobs[0][-1] = 0.0
    with pytest.raises(ValueError):
        run.roster(jobs)
    with pytest.raises(ValueError):
        cases.interval((None, [0.0, 1.0, 2.0], ["a", "a", "b"]), 1)
