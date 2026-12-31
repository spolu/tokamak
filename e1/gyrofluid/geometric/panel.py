"""Reuse the frozen limiter roster and packets verbatim. Append one chart per shape."""

from pathlib import Path

import numpy as np

from gyrofluid import inputs
from gyrofluid.geometric import chart
from gyrofluid.limiter import panel, run


def prepare(root):
    inputs.guard(root, Path(__file__).parent)
    files = panel.prepare(root)
    for sid, ny in run.GRIDS:
        src = files[f"input/{sid}_{ny}_0_cold.bin"]
        g = np.frombuffer(src, "<f8", count=36 * 16 * 20).reshape(36, 16, 20).transpose(2, 0, 1)
        material = chart.packet(g)
        if files.setdefault(f"geometry/{sid}.bin", material) != material:
            raise ValueError("resolution-specific chart")
    return files
