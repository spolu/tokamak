"""Post hoc z-projection diagnostic, not an autonomous or energy-compatible field closure."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

from gyrofluid import inputs, response
from gyrofluid.kinetic import panel, readout
from gyrofluid.ladder import bilinear, cases, slope


def axial(q, *, consistent):
    """Continuous linear projection along z. Last indices: 1,x,y,xy, z,xz,yz,xyz."""
    n = q.shape[2]
    load = np.zeros((*q.shape[:2], n + 1, 4))
    a, b = q[..., :4], q[..., 4:] / np.sqrt(3)
    load[:, :, 1:] += 0.5 * (a + b)
    load[:, :, :-1] += 0.5 * (a - b)
    if not consistent:
        load[:, :, [0, -1]] *= 2
        return load
    mass = np.ones((3, n + 1)) / 6
    mass[1] = 2 / 3
    mass[1, [0, -1]] = 1 / 3
    rhs = load.transpose(2, 0, 1, 3)
    result = solve_banded((1, 1), mass, rhs.reshape(n + 1, -1))
    return result.reshape(rhs.shape).transpose(1, 2, 0, 3)


def weighted(j, coeffs):
    """Project J times charge using approximate x, z, xz slopes of the known Jacobian."""
    if np.min(j) <= 0 or j.shape != coeffs.shape[::2]:
        raise ValueError("invalid chart")
    # At tensor two-point Gauss nodes, the odd orthonormal factor is ±1.
    # Multiplication by a basis monomial acts by XOR on bit-coded modes.
    x, z = [f / (2 * np.sqrt(3)) for f in np.gradient(j, edge_order=2)]
    xz = np.gradient(x, axis=1, edge_order=2) / (2 * np.sqrt(3))
    return sum(
        a[:, None, :, None] * coeffs[..., np.arange(8) ^ i]
        for i, a in ((0, j), (1, x), (4, z), (5, xz))
    )


CONTROLS = ("post_shift", "mass", "all8", "jac8", "linear", "plane_z", "estimate_z")


def projected(g, charge, kind):
    nx, ny, nz, dx, _ = bilinear.mesh(charge.shape[1])
    if charge.shape != (nx, ny, nz, 8) or kind not in CONTROLS:
        raise ValueError("wrong parallel control")
    q = charge[..., [0, 1, 2, 4, 3, 5, 6, 7]]
    if kind in ("post_shift", "mass"):
        q[..., 4:] = 0
    elif kind == "linear":
        q[..., [3, 5, 6, 7]] = 0
    elif kind == "plane_z":
        q[..., 5:] = 0
    elif kind == "estimate_z":
        q[..., 4:] = np.gradient(q[..., :4], axis=2, edge_order=2) / (2 * np.sqrt(3))
    q = weighted(g[0], q) if kind == "jac8" else q * g[0, :, None, :, None]
    faces = bilinear.planes(g, axial(q, consistent=kind != "post_shift"))
    for i in range(12):
        r = 0.23018279736 + (i + 0.5) * dx - 0.04
        cells = 1.5 * (1.2 + 1.4 * (r / 0.23018279736) ** 2) * ny
        d = int(cells)
        frac = cells - d
        top = faces[i, :, -1]
        faces[i, :, 0] = (1 - frac) * np.roll(top, -d) + frac * np.roll(top, -d - 1)
    return 0.5 * (faces[:, :, :-1] + faces[:, :, 1:])


def assess(g, dg, k):
    ny = dg.shape[2]
    coeff = slope.factors(k, ny)["continuous"]
    target = slope.mode(dg[8, ..., 2], k)
    charge = dg[1] - dg[0]
    for name in ("shared", *CONTROLS):
        if name == "shared":
            phi = bilinear.perpendicular(g, charge[..., [0, 1, 2, 4]])
        else:
            phi = projected(g, charge, name)
        pred = coeff * slope.mode(phi, k)
        err = abs(pred - target) ** 2
        power = abs(target) ** 2
        yield {
            "control": name,
            **slope.compare(target, pred),
            "end_fraction": err[:, [0, -1]].sum() / err.sum(),
            "target_end_fraction": power[:, [0, -1]].sum() / power.sum(),
            "all_modes_l2": slope.compare(dg[8, ..., 0], phi)["relative_l2"],
        }


def run(root, packets, report_sha):
    inputs.guard(root, packets, Path(__file__).parent)
    report = json.loads(readout.read_checked(packets / "report.json", report_sha, 2**20))
    runtime = json.loads(readout.read_checked(packets / "runtime.json", report["runtime"], 2**20))
    if runtime["sha256"] != panel.PINS:
        raise ValueError("Gkeyll build")
    for sid, k in cases.MODES.items():
        g, *_ = cases.verify(root, sid)
        for arm, ny in (("base", 24), ("y48", 48)):
            name = sid + "-" + arm
            lane = report["lanes"][name]
            if not lane["complete"] or tuple(r["tag"] for r in lane["samples"]) != panel.TAGS:
                raise ValueError("incomplete diagnostic control")
            pairs = (
                ((cases.origin(sid, "growth"), k), (8, k))
                if ny == 24
                else ((5 if sid == "00194" else 6, 22), (8, 3 if sid == "00194" else 7))
            )
            for frame, m in pairs:
                (info,) = [r for r in lane["samples"] if r["tag"] == frame]
                raw = readout.read_checked(
                    packets / name / f"{frame:05}.tar", info["sha256"], 18 * 2**20
                )
                dg = readout.decode_packet(raw, frame, info["time_s"], ny)
                key = {"run": sid, "ny": ny, "frame": frame, "k": m, "us": info["time_s"] * 1.0e6}
                for row in assess(g, dg, m):
                    yield key | row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("packets", type=Path)
    p.add_argument("report_sha")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    response.output(args.out, {"parallel": list(run(args.root, args.packets, args.report_sha))})
