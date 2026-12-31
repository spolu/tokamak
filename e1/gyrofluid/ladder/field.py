"""Post hoc check of the cell-mean polarization map at matched native initial states."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

from gyrofluid import inputs, response, start
from gyrofluid.kinetic import panel, readout
from gyrofluid.ladder import bilinear, cases


def solve(geometry, delta):
    """Independent banded solve for the same finite-volume operator as four.hpp. Returns phi / 100 V."""
    nx, ny, nz = start.GRID
    if (
        delta.shape != (nx, ny, nz)
        or geometry.shape != (20, nx, nz)
        or not np.isfinite(delta).all()
    ):
        raise ValueError("invalid polarization input")
    dx, dy, _ = start.STEP
    g = geometry
    a = 0.5 * g[0, :, None, :] * delta
    v = np.zeros((nx, ny, nz + 1))
    v[:, :, :-1] += a
    v[:, :, 1:] += a
    v[12:, :, 0] *= 2
    v[12:, :, -1] *= 2

    def shift(x, i, adjoint):
        radius = 0.23018279736 + (i + 0.5) * dx - 0.04
        t = 1.5 * (1.2 + 1.4 * (radius / 0.23018279736) ** 2) * ny
        d = int(t)
        sign = 1 if adjoint else -1
        return (1 - t + d) * np.roll(x, d * sign) + (t - d) * np.roll(x, (d + 1) * sign)

    for i in range(12):
        v[i, :, -1] += shift(v[i, :, 0], i, True)
        v[i, :, 0] = 0.0
    p = np.fft.rfft(v, axis=1)
    bands = np.zeros((3, nx), complex)
    for k in range(ny // 2 + 1):
        angle = 2 * np.pi * k / ny
        wave = np.sin(angle) / dy
        lap = 4 * (np.sin(angle / 2) / dy) ** 2
        for iz in range(nz + 1):
            a, b, c = 0.5 * (g[14:17, :, max(0, iz - 1)] + g[14:17, :, min(nz - 1, iz)])
            # Add Dirichlet couplings independently, one interval per subdomain.
            bands[:] = 0
            bands[1] = lap * c
            for lo, hi in ((0, 12), (12, nx)) if iz in (0, nz) else ((0, nx),):
                bands[1, lo] += 2 * a[lo] / dx**2
                bands[1, hi - 1] += 2 * a[hi - 1] / dx**2
                for j in range(lo, hi - 1):
                    value = 0.5 * (a[j] + a[j + 1]) / dx**2
                    bands[1, j : j + 2] += value
                    bands[0, j + 1] = -value - 1j * wave * (b[j] + b[j + 1]) / (2 * dx)
                    bands[2, j] = np.conj(bands[0, j + 1])
            p[:, k, iz] = solve_banded((1, 1), bands, p[:, k, iz])
    out = np.fft.irfft(p, axis=1)
    for i in range(12):
        out[i, :, 0] = shift(out[i, :, -1], i, False)
    return 0.5 * (out[:, :, :-1] + out[:, :, 1:])


def metrics(model, reference, k):
    def channels(x):
        q = x - x.mean(axis=1, keepdims=True)
        return x, q, np.fft.rfft(q, axis=1)[:, k, :]

    for name, y, t in zip(
        ("total", "fluct", f"k{k}"), channels(model), channels(reference), strict=True
    ):
        denom = np.linalg.norm(t)
        norm = np.linalg.norm(y)
        if not (denom > 0 and norm > 0):
            raise ValueError("unresolved potential")
        yield {
            "band": name,
            "rel_l2": np.linalg.norm(y - t) / denom,
            "amplitude_ratio": norm / denom,
            "cosine": np.vdot(t, y).real / (norm * denom),
        }


def run(root, packets, report_sha):
    inputs.guard(root, packets, Path(__file__).parent)
    report = json.loads(readout.read_checked(packets / "report.json", report_sha, 2**20))
    runtime = json.loads(readout.read_checked(packets / "runtime.json", report["runtime"], 2**20))
    if runtime["sha256"] != panel.PINS:
        raise ValueError("unverified Gkeyll executable")
    for sid, k in cases.MODES.items():
        chart, clock, snap, _ = cases.verify(root, sid)
        name = sid + "-base"
        lane = report["lanes"][name]
        if not lane["complete"] or tuple(r["tag"] for r in lane["samples"]) != panel.TAGS:
            raise ValueError("need complete native base case")
        for label in ("growth", "early"):
            frame = cases.origin(sid, label)
            native = snap(frame)
            measured = native[8] / start.T0
            archive = solve(chart, native[1] / start.N0 - native[0] / start.N0)
            (info,) = [r for r in lane["samples"] if r["tag"] == frame]
            path = packets / name / f"{frame:05}.tar"
            inputs.guard(path)
            raw = readout.read_checked(path, info["sha256"], 18 * 2**20)
            dg = readout.decode_packet(raw, frame, info["time_s"], 24)
            data = dg[..., 0]
            charge = (dg[1] - dg[0])[..., [0, 1, 2, 4]]
            cell = charge.copy()
            cell[..., 1:] = 0
            direct = solve(chart, data[1] - data[0])
            higher = bilinear.perpendicular(chart, charge)
            # Controlled removal of *charge* slopes, not a reconstruction from phi.
            zeroth = bilinear.perpendicular(chart, cell)
            split = []
            for j in (1, 2, 3):
                isolated = cell.copy()
                isolated[..., j] = charge[..., j]
                split.append(bilinear.perpendicular(chart, isolated))
            np.testing.assert_allclose(sum(split) - 2 * zeroth, higher, atol=3.0e-12, rtol=1.0e-10)
            rounded = (data[:2] * start.N0).astype(np.float32).astype(float) / start.N0
            quantized = solve(chart, rounded[1] - rounded[0])
            for source, model, target, time in (
                ("archive", archive, measured, clock[1][frame]),
                ("gpu", direct, data[8], info["time_s"]),
                ("gpu_round_density", quantized, data[8], info["time_s"]),
                ("rounding_only", quantized, direct, info["time_s"]),
                ("bilinear_mean", zeroth, data[8], info["time_s"]),
                ("bilinear_x", split[0], data[8], info["time_s"]),
                ("bilinear_y", split[1], data[8], info["time_s"]),
                ("bilinear_xy", split[2], data[8], info["time_s"]),
                ("bilinear_full", higher, data[8], info["time_s"]),
            ):
                for row in metrics(model, target, k):
                    yield {"run": sid, "frame": frame, "us": time * 1.0e6, "source": source, **row}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("packets", type=Path)
    parser.add_argument("report_sha")
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    response.output(args.dest, {"field": list(run(args.root, args.packets, args.report_sha))})
