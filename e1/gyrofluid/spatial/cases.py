"""Verified native P1 diagnostics and the four-measured-moment spatial input packet."""

import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs
from gyrofluid.kinetic import panel, readout
from gyrofluid.ladder import cases as ladder


def load(root, sid, ny):
    """Return the axisymmetric chart and native frame -> (seconds, normalized P1 fields)."""
    if sid not in ladder.MODES or ny not in (24, 48):
        raise ValueError("outside the spatial pilot grids")
    receipt = root / "gf30g/w01/results.json"
    packets = root / "gf30g/post/packets"
    inputs.guard(receipt, packets, Path(__file__).parent)
    if receipt.is_symlink():
        raise ValueError("invalid panel receipt")
    sha = json.loads(receipt.read_bytes())["objects"]["report.json"]["sha256"]
    report = json.loads(readout.read_checked(packets / "report.json", sha, 2**20))
    runtime = json.loads(readout.read_checked(packets / "runtime.json", report["runtime"], 2**20))
    if runtime["sha256"] != panel.PINS:
        raise ValueError("unverified Gkeyll executable")
    name = panel.lane(sid, "base" if ny == 24 else "y48")
    lane = report["lanes"][name]
    if (
        not (lane["complete"] and lane["resident"])
        or tuple(r["tag"] for r in lane["samples"]) != panel.TAGS
    ):
        raise ValueError("incomplete native trajectory")
    chart, *_ = ladder.verify(root, sid)
    frames = {}
    for r in lane["samples"]:
        frame, time = r["tag"], r["time_s"]
        if frame not in range(9):  # Exclude first-step probes.
            continue
        raw = readout.read_checked(packets / name / f"{frame:05}.tar", r["sha256"], 18 * 2**20)
        # decode_packet already divides all eight coefficients by sqrt(8) and channel scales.
        dg = readout.decode_packet(raw, frame, time, ny)
        if not np.isfinite(dg).all():
            raise ValueError("nonfinite native diagnostic")
        frames[frame] = time, dg
    return chart, frames


def _basis(boundary_axes=0):
    # Coordinates multiplied by sqrt(3): ±1 at Gauss points, ±sqrt(3) on the boundary.
    bits = np.array([1, 2, 4])[:, None]
    signs = np.where(np.arange(8) & bits, 1.0, -1.0)
    x, y, z = signs * np.where(boundary_axes & bits, np.sqrt(3.0), 1.0)
    return np.stack((np.ones(8), x, y, z, x * y, x * z, y * z, x * y * z))


def _moments(dg):
    if dg.shape not in ((9, 36, 24, 16, 8), (9, 36, 48, 16, 8)) or not np.isfinite(dg).all():
        raise ValueError("invalid spatial fields")
    return dg[:8]


def _bad(values):
    n, m, parallel, perp = np.split(values, 4)
    return ((n <= 0) | (n * parallel <= m * m) | (perp <= 0)).any(axis=0)


def check(dg):
    """Count bad points once across species; bad_faces counts distinct one-sided faces."""
    a = _moments(dg)
    counts = {
        "mean": int(_bad(a[..., 0]).sum()),
        "gauss": int(_bad(a @ _basis()).sum()),
        "corner": int(_bad(a @ _basis(7)).sum()),
        "bad_faces": 0,
    }
    for axis, bit in zip("xyz", (1, 2, 4), strict=True):
        bad = _bad(a @ _basis(bit))
        counts[f"face_{axis}"] = int(bad.sum())
        for side in (0, bit):
            points = (np.arange(8) & bit) == side
            counts["bad_faces"] += int(bad[..., points].any(axis=-1).sum())
    return counts


def packet(chart, dg):
    """Little-endian f64 chart[x,z,c], then state[species,x,z,y,node,component]."""
    if chart.shape != (20, 36, 16) or not np.isfinite(chart).all():
        raise ValueError("invalid spatial chart")
    a = _moments(dg)
    if _bad(a[..., 0]).any():
        raise ValueError("nonphysical cell mean")
    nodes = a @ _basis()
    if _bad(nodes).any():
        raise ValueError("nonphysical Gauss node")
    n, m, parallel, perp = np.split(nodes, 4)
    u = m / n
    t = parallel / n - u**2
    p = 0.5 * perp
    # Both central third moments vanish at each node, not the raw third moments.
    state = np.stack((n, m, 0.5 * (parallel + perp), p, n * u * (u**2 + 3 * t), p * u), axis=-1)
    if not np.isfinite(state).all():
        raise ValueError("nonfinite spatial packet")
    return (
        chart.transpose(1, 2, 0).astype("<f8").tobytes()
        + state.transpose(0, 1, 3, 2, 4, 5).astype("<f8").tobytes()
    )
