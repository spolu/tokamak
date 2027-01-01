"""Zero is a valid pressure contraction only when an anchor actually acted."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import inputs
from gyrofluid.geometric.reference import HATS
from gyrofluid.inner import ledgers, static
from gyrofluid.positive.oracle import positive


def test_anchor_only(tmp_path):
    if not shutil.which("c++"):
        pytest.skip("C++17 required")
    source = Path(static.__file__).with_name("check.cpp")
    exe = tmp_path / "cells"
    inputs.guard(tmp_path, source)
    subprocess.run(["c++", "-std=c++17", "-DGF_TEST", "-O2", source, "-o", exe], check=True)
    # Zero velocity. The total parallel reserve is 2^-41 per line; at
    # either end its half is smaller than the first possible positive
    # retention (2^-42) times the ~2-unit deviation from the anchor.
    v = np.tile([1.0, 0.0, 3.0, 1.0], (2, 8, 1))
    v[0, ::2, 2] = -1.0
    v[0, 1::2, 2] = 3.0 + 2.0**-41
    raw = HATS @ v
    ((log, out),) = static.evaluate(exe, [raw], [np.ones(8)], 2)
    assert tuple(log[:6]) == (4, 0, 4, 0, 4, 0)
    assert positive(out).all() and positive(static.E @ out).all()
    np.testing.assert_allclose(out.sum(axis=1), raw.sum(axis=1), rtol=1.0e-14)
    np.testing.assert_array_equal(out[..., 0], raw[..., 0])
    assert max(log[6:]) < 1.0e-12


def test_ledger_zero_requires_pressure():
    row = ledgers.parse("RADIAL 1 1 384 1 1 0 1 0 0 0 1 0 0 0 0 1 1 0 0 0.1 0")
    ledgers.validate(row, "B", 1)
    for change in ({"beta": -1.0e-20}, {"beta": 1.01}, {"energy": 0, "shared": 1}):
        with pytest.raises(ValueError, match="retained fraction"):
            ledgers.validate(row | change, "B", 1)
