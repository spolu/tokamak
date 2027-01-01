"""Native radial operator vs an independent analytic implementation."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import inputs
from gyrofluid.geometric.reference import HATS
from gyrofluid.inner import static


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not shutil.which("c++"):
        pytest.skip("C++17 required")
    f = Path(static.__file__).parent / "check.cpp"
    target = tmp_path_factory.mktemp("inner") / "check"
    inputs.guard(f.parent, target.parent)
    subprocess.run(
        ["c++", "-std=c++17", "-DGF_TEST", "-Wall", "-Werror", "-Wextra", "-O2", f, "-o", target],
        check=True,
    )
    return target


@pytest.mark.parametrize("vertex", [False, True])
def test_radial_invariants(exe, vertex):
    rng = np.random.default_rng(42)
    rows = []
    for i in range(256):
        a = np.tile([1.5, 0.0, 4.0, 1.0], (2, 8, 1)) + rng.uniform(-0.1, 0.1, (2, 8, 4))
        s = (i // 4) % 2
        k = 2 * rng.integers(4)
        match i % 4:
            case 1:
                a[s, k, 2] = 0.75
            case 2:
                a[s, k, 3] = -0.2
            case 3:
                if vertex:
                    a[s, k, 0] = -0.1
                    a[s, k, 1] = 0.3
                else:
                    a[s, k : k + 2, 1] = [-4.0, 4.0]
        rows.append(HATS @ a if vertex else a)
    weights = rng.uniform(1, 1.15, (len(rows), 4))[:, [0, 1, 0, 1, 2, 3, 2, 3]]
    for i, (before, w, (log, after)) in enumerate(
        zip(rows, weights, static.evaluate(exe, rows, weights, vertex), strict=True)
    ):
        static.check(before, after, w, vertex)
        assert tuple(log[:4]) == (
            int(i % 4 != 0),
            int(vertex and i % 4 == 3),
            int(i % 4 == 1),
            int(i % 4 >= 2),
        )
        assert np.max(log[-3:]) < 1e-12


def test_rejections(exe):
    a = np.tile([1.0, 0.0, 3.0, 1.0], (2, 8, 1))
    b = a.copy()
    b[1, :2, 1] = 4.0
    c = a.copy()
    c[0, :2, 0] = [-0.1, 1.0]
    c[1, :2, 0] = [1.0, -0.1]
    a[0, 0, 0] = 0
    for cell, reason in [(a, "input"), (HATS @ b, "line_total"), (HATS @ c, "shared_mass")]:
        with pytest.raises(ValueError, match=reason):
            list(static.evaluate(exe, [cell], [np.ones(8)], True))
