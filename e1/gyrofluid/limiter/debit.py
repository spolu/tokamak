"""Post hoc one-term sensitivity, not a trajectory or a new evolution operator."""

import csv
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response, start
from gyrofluid.limiter import drop, run
from gyrofluid.spatial import cases, score


def penalty(moments, phi, g, ny):
    """Instantaneous z penalty contribution *only* to the electric work."""
    # x12, y0, upper z cell. Pair local nodes 0 and 4 (nearest wall).
    u = moments[::2, 12, 0, 15] @ cases._basis()
    n, m, r, h = u[:, [0, 4]]
    flow = m / n
    t = r / n - flow**2
    perp = h / (2 * n)
    j = g[0, 12, 15]
    l = g[2, 12, 15] / np.sqrt(start.MU)
    dx, dy, dz = start.STEP
    gx = np.sqrt(3) / dx * (phi[[1, 5]] - phi[[0, 4]])
    gy = np.sqrt(3) / (dy * 24 / ny) * (phi[[2, 6]] - phi[[0, 4]])
    ex, ey = g[3:5, 12, 15]
    a = ex * gy - ey * gx
    c, b = g[8, 12, 15], g[11, 12, 15]
    wave = np.max(
        np.abs(a)
        + abs(l) * (np.abs(flow) + 2.3344142183389773 * np.sqrt(t))
        + abs(c) * (flow**2 + 6 * t + 4 * np.abs(flow) * np.sqrt(t))
        + 3.5 * abs(b) * perp
    )
    jump = phi[4] - phi[0]
    # Number transfer Q to wall-side node; for electrons its electric
    # work is +Q Δφ. Half share in H and factor 2/n for T_parallel.
    rate = -wave * (n[1] - n[0]) / dz / j
    p = n * t
    frac = 2 * p[1] / p.sum()
    return rate * jump / n[1] * start.CS * 1.0e-7, frac


def measure(root, folder, thermal, dest):
    inputs.guard(root, folder, thermal, dest, Path(__file__).parent)
    with thermal.open() as f:
        data = list(csv.DictReader(f))
    out = []
    for sid, ny in run.GRIDS:
        if sid != "00222":
            continue
        g, snaps = cases.load(root, sid, ny)
        for tag in run.frames(sid, ny)[1:]:
            dg = snaps[tag][1]
            path = folder / run.name((sid, ny, tag, "native", 6, 2000))
            inputs.guard(path)
            phi = score.phi(path / "origin.f64", ny)
            upper = phi[12, 0, 15] @ cases._basis()
            effect, frac = penalty(dg[:8], upper, g, ny)
            projected = [
                drop.values(drop.planes(g, dg[1] - dg[0], k), 15, 0)[0]
                for k in ("executed", "periodic_both")
            ]
            shift = (projected[1] - projected[0]) / (100 * (upper[4] - upper[0]))
            r = {
                (int(x["weighted"]), x["component"]): float(x["rate_per_us"]) * 0.1
                for x in data
                if x["ny"] == str(ny)
                and x["frame"] == str(tag)
                and x["side"] == "1"
                and x["moments"] == "6"
            }
            np.testing.assert_allclose(
                effect * (frac - 1), r[1, "z_penalty"] - r[0, "z_penalty"], atol=2.0e-10
            )
            out.append(
                {
                    "run": sid,
                    "ny": ny,
                    "frame": tag,
                    "drop_V": projected[0],
                    "reconstructed_V": projected[1],
                    "equal_penalty_work": effect,
                    "pressure_share": frac * 0.5,
                    "pressure_penalty_work": effect * frac,
                    "equal_rate": r[0, "total"],
                    "single_term_change": effect * shift,
                    "rate_if_only_penalty_changed": r[0, "total"] + effect * shift,
                    "pressure_rate": r[1, "total"],
                }
            )
    response.output(dest, {"debit": out})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
