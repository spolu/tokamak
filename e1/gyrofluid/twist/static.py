"""Verify all connection maps with the actual charts and independent broad-band loads."""

import io
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.geometric import chart, reference
from gyrofluid.ladder.cases import verify
from gyrofluid.spatial.score import require
from gyrofluid.twist import panel, run
from gyrofluid.twist.reference import corners, seam_jump, shift


def edges(raw, straight):
    """Build the lower-receiver rows; the C++ edges are ordered by upper donor."""
    i, j, w = np.loadtxt(io.BytesIO(raw)).T
    l, r = i.astype(int), j.astype(int)
    require(np.array_equal(i, l) and np.array_equal(j, r) and (w > 0).all(), "edge ID or weight")
    internal = (l // 24) % 16 != 15
    cells = np.arange(36 * 16 * 24)
    np.testing.assert_array_equal(l[internal], cells[cells // 24 % 16 != 15])
    np.testing.assert_array_equal(r[internal], l[internal] + 24)
    require((w[internal] == 1).all(), "interior z edges")
    a, b, w = l[~internal], r[~internal], w[~internal]
    require(
        len(w) == 12 * 24 * (1 if straight else 2)
        and (a // 384 < 12).all()
        and (a // 384 == b // 384).all()
        and (b // 24 % 16 == 0).all(),
        "seam support",
    )
    matrix = np.zeros((12, 24, 24))
    np.add.at(matrix, (a // 384, b % 24, a % 24), w)
    np.testing.assert_allclose(matrix.sum(1), 1, atol=5.0e-14, rtol=0.0)
    np.testing.assert_allclose(matrix.sum(2), 1, atol=5.0e-14, rtol=0.0)
    u = np.arange(24)
    delta = 0.0 if straight else shift(np.arange(12)[:, None, None] + 0.5)
    distance = (u[:, None] - u[None, :] + delta + 12) % 24 - 12
    expected = np.maximum(1.0 - np.abs(distance), 0.0)
    err = abs(matrix - expected).max()
    require(err < 1.0e-12, "fractional shift")
    return len(w), err


def check(exe, packet, geometry, arm, rho, planes):
    inputs.guard(exe.parent, packet, geometry)
    out = subprocess.check_output([exe, packet, geometry, arm], input=rho.tobytes(), timeout=30)
    count, err = edges(out[: -rho.nbytes], arm in ("T", "Z"))
    phi = np.frombuffer(out[-rho.nbytes :], "<f8").reshape(rho.shape)
    expected = np.stack([corners(v, arm) for v in planes])
    target = expected @ reference.HATS
    rel = np.linalg.norm((phi - target).reshape(2, -1), axis=1) / np.linalg.norm(
        target.reshape(2, -1), axis=1
    )
    actual = phi @ np.linalg.inv(reference.HATS)
    scale = np.max(abs(planes))
    peak = np.max(abs(actual - expected)) / scale
    open_err = np.max(abs(actual[:, 12:] - planes[:, 12:])) / scale
    mean_err = (
        max(
            np.max(abs(actual[:, :12, z, :, b : b + 4].mean(2) - planes[:, :12, -1, :, 4:].mean(2)))
            for z, b in [(0, 0), (-1, 4)]
        )
        / scale
    )
    require(max(rel.max(), peak, open_err, mean_err) < 1.0e-10, "field mismatch")
    low, high = [np.max(abs(seam_jump(actual[0], top))) / scale for top in (False, True)]
    require(
        (low > 1.0e-8) == (arm in ("C", "T")) and (high > 1.0e-8) == (arm == "R"),
        "unexpected radial discontinuity",
    )
    return {
        "arm": arm,
        "edges": count,
        "weight_error": err,
        "mixed_rel": rel[0],
        "zonal_rel": rel[1],
        "corners_rel": peak,
        "open_rel": open_err,
        "mean_rel": mean_err,
        "low_jump": low,
        "high_jump": high,
    }


def measure(root, prior, inner, buffer, exe, dest):
    inputs.guard(root, prior, inner, buffer, exe, dest, Path(__file__).parent)
    data = panel.prepare(root, prior, inner, buffer)
    rows = []
    with tempfile.TemporaryDirectory() as work:
        packet = Path(work) / "cold.bin"
        geo = Path(work) / "geo.bin"
        inputs.guard(packet, geo)
        for sid in run.TARGET:
            origin, geometry, _ = run.paths((sid, "cold", 0))
            packet.write_bytes(data[str(origin)])
            geo.write_bytes(data[str(geometry)])
            g = verify(root, sid)[0]
            jac, metric = chart.nodal(g)[..., 0], chart.polarization(g)
            rng = np.random.default_rng(int(sid))
            rho = rng.standard_normal((2, 36, 16, 24, 8))
            rho[1] = rho[1, :, :, :1]
            planes = np.stack([reference.real_corners(jac, metric, q, free_ends=True) for q in rho])
            for arm in run.ARMS:
                inputs.guard(dest, packet, geo)
                rows.append({"run": sid} | check(exe, packet, geo, arm, rho, planes))
    response.output(dest, {"static": rows})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
