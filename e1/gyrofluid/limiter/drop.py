"""Zonal electric potential at the limiter, with no measured field as input."""

import argparse
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response, start
from gyrofluid.ladder import parallel
from gyrofluid.limiter import panel, run
from gyrofluid.spatial import cases


def periodic(x):
    """Infer continuous z nodes from cell means; set unknown Nyquist to zero."""
    spec = np.fft.rfft(x, axis=1)
    freq = 2 * np.pi * np.arange(8) / 16
    spec[:, :-1] *= 2 / (1 + np.exp(1j * freq))
    spec[:, -1] = 0
    z = np.fft.irfft(spec, n=16, axis=1)
    return np.concatenate([z, z[:, :1]], axis=1)


def zonal(j, q):
    # Recover the z slope and use a centered derivative in x.
    jz = np.diff(periodic(j), axis=1) / (2 * np.sqrt(3))
    jx = np.gradient(j, axis=0, edge_order=2) / (2 * np.sqrt(3))
    jxz = np.gradient(jz, axis=0, edge_order=2) / (2 * np.sqrt(3))
    return sum(
        a[:, None, :, None] * q[..., np.arange(8) ^ i]
        for i, a in ((0, j), (1, jx), (4, jz), (5, jxz))
    )


def planes(g, density, geometry):
    """Independent real, k_y=0, Q1 weak assembly. No y-odd contribution."""
    xx = g[14]
    q = density.mean(axis=1, keepdims=True)[..., [0, 1, 2, 4, 3, 5, 6, 7]]
    if geometry in ("jacobian", "both"):
        q = parallel.weighted(g[0], q)
    elif geometry in ("periodic_load", "periodic_both"):
        q = zonal(g[0], q)
    else:
        q = q * g[0, :, None, :, None]
    # Assemble the two z-face loads directly, including xz integration.
    right = 0.5 * (q[:, 0, :, :2] + q[:, 0, :, 4:6] / np.sqrt(3))
    left = 0.5 * (q[:, 0, :, :2] - q[:, 0, :, 4:6] / np.sqrt(3))
    B = np.zeros((36, 17, 2))
    B[:, 1:] += right
    B[:, :-1] += left
    M = np.zeros((17, 17))
    for z in range(16):
        M[z : z + 2, z : z + 2] += np.array([[2, 1], [1, 2]]) / 6
    m = np.linalg.solve(M, B.transpose(1, 0, 2).reshape(17, -1)).reshape(17, 36, 2)
    a = np.pad(xx, ((0, 0), (1, 1)), mode="edge")
    coeff = 0.5 * (a[:, 1:] + a[:, :-1])
    if geometry in ("metric", "both"):
        coeff[:, 0] = xx[:, 0] - 0.5 * np.gradient(xx, axis=1, edge_order=2)[:, 0]
        coeff[:, -1] = xx[:, -1] + 0.5 * np.gradient(xx, axis=1, edge_order=2)[:, -1]
    if geometry in ("periodic_metric", "periodic_both"):
        coeff = periodic(xx)
    if np.min(coeff) <= 0:
        raise ValueError("invalid polarization metric")
    result = np.zeros((37, 17))
    for z in range(17):
        matrix = np.zeros((37, 37))
        rhs = np.zeros(37)
        for x in range(36):
            matrix[x : x + 2, x : x + 2] += (
                np.array([[1, -1], [-1, 1]]) * coeff[x, z] / start.STEP[0] ** 2
            )
            rhs[x : x + 2] += 0.5 * (m[z, x, 0] + np.array([-1, 1]) * m[z, x, 1] / np.sqrt(3))
        free = np.arange(1, 36)
        if z in (0, 16):
            free = free[free != 12]
        result[free, z] = np.linalg.solve(matrix[np.ix_(free, free)], rhs[free])
    return result * 100


def values(phi, z, b):
    # Cell x12. Choose the radial Gauss point; average over the y ring.
    w = 0.5 * (1 + (-1 if not b else 1) / np.sqrt(3))
    line = (1 - w) * phi[12] + w * phi[13]
    interface = line[0 if z == 0 else -1]
    return np.array([(interface - line[1 if z == 0 else -2]) / np.sqrt(3), interface])


def measure(root, out, folder=None):
    inputs.guard(root, out, Path(__file__).parent)
    record = []
    for key, (g, _, _, dg, _, _) in panel.origins(root):
        sid, ny, tag, arm = key
        if arm != "native":
            continue
        solves = {
            kind: planes(g, dg[1] - dg[0], kind)
            for kind in (
                "executed",
                "jacobian",
                "metric",
                "both",
                "periodic_load",
                "periodic_metric",
                "periodic_both",
            )
        }
        if folder:
            inputs.guard(folder)
            name = run.name((sid, ny, tag, "radial", 6, 2000))
            file = folder / name / "origin.f64"
            inputs.guard(file)
            v = np.fromfile(file, "<f8").reshape(36, 16, ny, 8).mean(axis=2) * 100
        for z in [0, 15]:
            for bx in [0, 1]:
                i = bx + (4 if z else 0)
                gauss = dg[8, 12, :, z, :].mean(axis=0) @ cases._basis() * 100
                face = dg[8, 12, :, z, :].mean(axis=0) @ cases._basis(4) * 100
                target = np.array([gauss[i] - gauss[i ^ 4], face[i]])
                for kind, u in solves.items():
                    ans = values(u, z, bx)
                    if folder and kind == "executed":
                        near, far = v[12, z, [i, i ^ 4]]
                        np.testing.assert_allclose(
                            ans,
                            [near - far, 0.5 * (near + far + np.sqrt(3) * (near - far))],
                            atol=5.0e-9,
                        )
                    record.append(
                        {
                            "run": sid,
                            "ny": ny,
                            "frame": tag,
                            "z": z,
                            "bx": bx,
                            "geometry": kind,
                            "drop_V": ans[0],
                            "reference_drop_V": target[0],
                            "face_V": ans[1],
                            "reference_face_V": target[1],
                        }
                    )
    response.output(out, {"drop": record})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path)
    a = p.parse_args()
    measure(a.root, a.out, a.folder)
