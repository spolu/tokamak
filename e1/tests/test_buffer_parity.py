"""Symmetry in y is not the same as parity under reversal of the applied seed."""

import numpy as np
import pytest

from gyrofluid.buffer import parity


def test_half_turn():
    def wave(k):
        return np.broadcast_to(np.cos(k * 2 * np.pi * np.arange(24)[:, None] / 24), (36, 24, 16))

    base = np.ones_like(wave(4))
    # A nonlinear term even in the sign has no effect on the difference.
    drive = [base + wave(4), base - wave(4)]
    pair = [base + wave(7) + 0.1 * wave(14), base - wave(7) + 0.1 * wave(14)]
    r = parity.calculate(pair, drive, 7)
    assert r["swap_rms"] < 1.0e-14 and r["even_k_share"] < 1.0e-25
    assert r["k4_projected"] is None
    disturbed = [pair[0] + 0.5 * wave(4), pair[1] - 0.5 * wave(4)]
    v = parity.calculate(disturbed, drive, 7)
    assert v["dominant_leak"] == 4 and v["k4_projected"] == pytest.approx(1)
    assert v["k4_leak_share"] == pytest.approx(1)
    assert v["even_k_share"] == pytest.approx(0.2)
