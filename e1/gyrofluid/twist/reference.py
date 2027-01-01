"""End traces from independent real-space plane solves; no data from the C++ field."""

import numpy as np

from gyrofluid import start
from gyrofluid.geometric.reference import LCFS
from gyrofluid.spatial.score import require
from gyrofluid.twist import run


def shift(a):
    radius = 0.23018279736
    return 36 * (1.2 + 1.4 * (1 + (a * start.STEP[0] - 0.04) / radius) ** 2)


def remap(ring, delta):
    """Sample y+delta using the periodic linear interpolant, including for negative shifts."""
    return np.interp(np.arange(24) + delta, np.arange(24), ring, period=24)


def corners(raw, arm):
    require(arm in run.ARMS and raw.shape == (36, 16, 24, 8), "endpoint array")
    result = raw.copy()
    for x in range(LCFS):
        for i in range(4):
            lo = raw[x, 0, :, i]
            hi = raw[x, -1, :, i + 4]
            if arm in ("O", "R"):
                result[x, 0, :, i] = lo - lo.mean() + hi.mean()
                if arm == "R":
                    result[x, -1, :, i + 4] = remap(lo - lo.mean(), -shift(x + 0.5)) + hi.mean()
            elif arm in ("F", "Z"):
                result[x, 0, :, i] = hi
            else:
                result[x, 0, :, i] = remap(hi, shift(x + ((i & 1) if arm == "N" else 0.5)))
    return result


def seam_jump(values, upper=False):
    """Right radial endpoint minus next cell's left endpoint, at y− and the chosen end."""
    z, j = (-1, 4) if upper else (0, 0)
    return values[: LCFS - 1, z, :, j + 1] - values[1:LCFS, z, :, j]
