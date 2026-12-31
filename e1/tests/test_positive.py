"""C++ cell operator compared with the analytic moment and linear-program oracles."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import inputs
from gyrofluid.positive import oracle, static


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not shutil.which("c++"):
        pytest.skip("C++17 required")
    f = Path(static.__file__).parent / "check.cpp"
    target = tmp_path_factory.mktemp("positive") / "check"
    inputs.guard(f.parent, target.parent)
    subprocess.run(
        ["c++", "-std=c++17", "-DGF_TEST", "-Wall", "-Werror", "-Wextra", "-O2", f, "-o", target],
        check=True,
    )
    return target


def gas():
    return np.tile([1.0, 0.0, 1.5, 1.0, 0.0, 0.0], (8, 1))


def test_hierarchy(exe):
    j = np.ones(8)
    a = gas()
    b = a.copy()
    b[[0, 2], 2] = 0.86
    c = a.copy()
    c[::2, 2] = 0.9
    d = a.copy()
    d[::2, 3] = 0.1
    e = a.copy()
    e[:, 3] = 1.7
    f = a.copy()
    f[:, 2] = 0
    cases = [(u, j) for u in [a, b, c, d, e, f]]
    tiers = []
    for (u, j), (domain, t, beta, v) in zip(cases, static.probes(exe, cases), strict=True):
        tiers.append(t)
        if t == 5:
            continue
        static.check(u, j, domain, t, v)
    assert tiers == [0, 1, 2, 3, 4, 5]


def test_domains_and_charge(exe):
    j = np.repeat(np.array([1.0, 1.1]), 4)
    a = gas()
    a[::2] *= 0.1
    b = gas()
    b[[0, 1, 4, 5]] *= 0.1
    a[0, 2] = 0.08
    b[4, 2] = 0.05
    cases = [(a, j), (b, j)]
    result = list(static.probes(exe, cases))
    assert [r[0] for r in result] == [2, 0]
    for (u, j), (domain, t, beta, v) in zip(cases, result, strict=True):
        static.check(u, j, domain, t, v)


def test_drift_and_thermal_contractions(exe):
    rng = np.random.default_rng(7633)
    cases = []
    for _ in range(120):
        u = gas()
        u[:, 0] += rng.uniform(-0.13, 0.13, 8)
        u[:, 1] += rng.uniform(-0.4, 0.4, 8)
        u[:, 2] += rng.uniform(-0.55, 0.55, 8)
        u[:, 3] += rng.uniform(-0.2, 0.2, 8)
        u[:, 4:] = rng.normal(size=(8, 2))
        j = np.tile(rng.uniform(0.8, 1.2, (2, 1, 2)), (1, 2, 1)).reshape(8)
        cases.append((u, j))
    for (u, j), (domain, t, beta, v) in zip(cases, static.probes(exe, cases), strict=True):
        static.check(u, j, domain, t, v)
        assert np.all(oracle.ellipse(v) <= 1 + 1e-10)


def test_project_raw_thirds_about_moving_frame(exe):
    a = gas()
    a[:, 1] = 0.5
    a[:, 2] += 0.125
    a[:, 4:] = [4.625, 4.5]
    ((kind, tier, beta, v),) = static.probes(exe, [(a, np.ones(8))])
    assert (kind, tier, beta) == (7, 0, 1)
    np.testing.assert_array_equal(v[:, :4], a[:, :4])
    np.testing.assert_allclose(oracle.ellipse(v), 0.99**2)
    np.testing.assert_allclose((v[:, 4] - 1.625) / 3, (v[:, 5] - 0.5) / 4)
