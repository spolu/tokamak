"""Snapshot-only coupled geometry checks before evolution."""

import csv
import io
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gyrofluid import inputs, response, start
from gyrofluid.geometric import chart, reference
from gyrofluid.ladder import parallel
from gyrofluid.limiter import drop, panel, run
from gyrofluid.spatial import cases, score


def thermal(g, x, key, packets, binaries):
    sid, ny, tag, arm = key
    origin = packets / "input" / (run.stem(key) + ".bin")
    geometry = packets / "geometry" / (sid + ".bin")
    inputs.guard(origin, geometry, binaries)
    if origin.read_bytes() != cases.packet(g, x) or geometry.read_bytes() != chart.packet(g):
        raise ValueError("thermal inputs")
    raw = subprocess.check_output(
        [binaries / f"thermal{ny}", origin, geometry], text=True, timeout=60
    )
    data = list(csv.DictReader(io.StringIO(raw)))
    for kind in ("legacy", "field", "transport", "coupled"):
        for side in ("-1", "1"):
            for weighted in ("0", "1"):
                low = []
                for width in ("4", "6"):
                    rows = [
                        r
                        for r in data
                        if (r["variant"], r["side"], r["weighted"], r["moments"])
                        == (kind, side, weighted, width)
                    ]
                    if len(rows) != 10:
                        raise ValueError("incomplete thermal check")
                    (total,) = [r for r in rows if r["component"] == "total"]
                    values = np.array(
                        [
                            [float(r[k]) for k in ("energy", "flow", "density", "rate_per_us")]
                            for r in rows
                        ]
                    )
                    np.testing.assert_allclose(values[:, :3].sum(1), values[:, 3], atol=2e-10)
                    np.testing.assert_allclose(
                        values[:, 3].sum(), 2 * float(total["rate_per_us"]), atol=2e-10
                    )
                    low.append(values)
                np.testing.assert_allclose(*low, atol=3e-10)
    return [dict(run=sid, ny=ny, frame=tag, arm=arm, **r) for r in data]


def cpp(g, q, binaries):
    ny = q.shape[1]
    inputs.guard(binaries)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        inputs.guard(folder)
        args = [binaries / f"check_field{ny}"]
        for k, a in enumerate(
            (
                g.transpose(1, 2, 0),
                chart.nodal(g),
                chart.polarization(g),
                (q @ cases._basis()).swapaxes(1, 2),
            )
        ):
            p = folder / f"{k}.bin"
            a.astype("<f8", copy=False).tofile(p)
            args.append(p)
        dest = folder / "potential"
        subprocess.run([*args, dest], check=True)
        v = np.fromfile(dest, "<f8").reshape((36, 16, ny, 8)).swapaxes(1, 2)
        return v @ cases._basis().T / 8


def compare(g, dg, binaries, key):
    sid, ny, tag, arm = key
    q = dg[1] - dg[0]
    computed = cpp(g, q, binaries)
    ref = reference.projected(g, q)
    error = np.max(abs(computed - ref)) * 100
    np.testing.assert_allclose(computed, ref, atol=1.0e-10, rtol=1.0e-10)
    zonal = drop.planes(g, q, "periodic_both")
    for z in [0, 15]:
        for bx in [0, 1]:
            i = bx + (4 if z else 0)
            ring = computed[12, :, z].mean(axis=0) * 100
            gauss = ring @ cases._basis()
            np.testing.assert_allclose(
                [gauss[i] - gauss[i ^ 4], (ring @ cases._basis(4))[i]],
                drop.values(zonal, z, bx),
                atol=1.0e-8,
            )
    base = parallel.projected(g, q, "all8")
    for k in score.targets(sid, ny, tag):
        actual = score.mode(dg[8, ..., 2], k)
        new = score.mode(computed[..., 2], k)
        old = 1j * np.tan(np.pi * k / ny) / np.sqrt(3) * score.mode(base, k)
        yield dict(
            run=sid,
            ny=ny,
            frame=tag,
            arm=arm,
            k=k,
            assembly_max_V=error,
            legacy_identity_error=score.modal(old, actual)["relative_l2"],
            **score.modal(new, actual),
        )


def measure(root, packets, binaries, dest):
    inputs.guard(root, packets, binaries, dest, Path(__file__).parent)
    record = []
    modes = []
    info = []
    for key, (g, _, _, dg, _, _) in panel.origins(root):
        sid, ny, _tag, arm = key
        if arm == "cold" and ny == 24:
            a = chart.nodal(g)
            xx, xy, yy = [drop.periodic(t) for t in g[14:17]]
            m = chart.polarization(g)
            B = a[..., 1]
            L = a[..., 2]
            lb = L * B
            ratio = lb.transpose(0, 2, 1)[:, [0, 1, 4, 5]].reshape(36, 2, 2, 16)
            info.append(
                {
                    "run": sid,
                    "j_min": a[..., 0].min(),
                    "j_max": a[..., 0].max(),
                    "b_min": B.min(),
                    "l_min": L.min(),
                    "j_mean_error": np.max(abs(a[..., 0].mean(-1) - g[0])),
                    "lbe_error": np.max(abs(L * B * a[..., 5] - start.RHO * a[..., 0])),
                    "lb_spread": np.max(np.ptp(ratio, axis=(1, 3)) / ratio.mean((1, 3))),
                    "direct_min_det": np.min(xx * yy - xy**2),
                    "min_det": np.min(m[..., 0] * m[..., 2] - m[..., 1] ** 2),
                }
            )
        if arm == "native":
            modes.extend(compare(g, dg, binaries, key))
            if sid == "00222":
                record.extend(thermal(g, dg, key, packets, binaries))
    response.output(dest, {"initial": record, "geometry": info, "gradient": modes})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
