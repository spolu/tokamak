"""E10-C8-P: independent real interpolation and a no-history-overlap control."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import c8
from . import c8_head_report as prior
from . import c8_heads as hd
from . import c8_phase as ph
from . import c8_phase_law as law
from . import c8_phase_report as report
from . import c8_stencil as st
from .c8 import require

NAMES = ("stationary", "physical", "reverse", "mean", "pilot_speed")


def reference(phi, grid):
    p = phi.astype(float)
    padded = np.pad(p, ((0, 0), (1, 1), (0, 0)), mode="wrap")
    gx = np.empty_like(p)
    gx[1:-1] = (p[2:] - p[:-2]) / (2 * grid.dx)
    gx[0] = (p[1] - p[0]) / grid.dx
    gx[-1] = (p[-1] - p[-2]) / grid.dx
    gy = (padded[:, 2:] - padded[:, :-2]) / (2 * grid.dy)
    u = grid.factor * np.stack((-gy / grid.dx, gx / grid.dy)) * 1e-6
    return sum(u[:, i::2, j::2, k::2] for i in range(2) for j in range(2) for k in range(2)) / 8


def direct(z, d):
    """Dirichlet interpolation with half weight on the two Nyquist endpoints."""
    nx, ny, _ = hd.GRID
    x, y, k = np.indices(hd.GRID)
    u = x - d[0]
    lo = np.floor(u).astype(int)
    lo[lo < 0] = 0
    lo[lo > nx - 2] = nx - 2
    dy = y - d[1]
    a = (dy[..., None] - np.arange(ny)) * 2 * np.pi / ny
    coeff = (1 + np.cos(ny // 2 * a) + 2 * sum(np.cos(m * a) for m in range(1, ny // 2))) / ny
    by_y = z.transpose(0, 2, 1)
    left = (by_y[lo, k] * coeff).sum(-1)
    right = (by_y[lo + 1, k] * coeff).sum(-1)
    return (lo + 1 - u) * left + (u - lo) * right


def score(z, label, advected):
    target_angle = np.angle(label) - np.angle(z)
    trial_angle = np.angle(advected) - np.angle(z)
    return ph_loss(abs(label) * abs(z) * (1 - np.cos(target_angle - trial_angle)))


def ph_loss(a):
    return np.array([a[sl].sum() for sl in ph.REGIONS.values()])


def single(model, axes, frame, p, scales, static):
    args = (
        torch.from_numpy(scales.fields.apply(frame[p : p + 1], 1)[None]).to(static[0].device),
        *static,
    )
    packed = {}
    with hd.hooks(model, packed, {}):
        c8.shortened(model, args, 1)
    value = packed[st.LAYER].chunk(3, -1)[2][..., st.SL].reshape(hd.PATCHES, st.WIDTH)
    return axes.coordinates(value.cpu().double().numpy())


@torch.inference_mode()
def run(root, weights, folder, device):
    out = folder / "disjoint"

    def check():
        ph.guard(root, out)

    check()
    model, scales, markers, files = hd.prepare(root, weights, device)
    axes = ph.Axes.load(model, folder.parent / "values/pilot")
    calibrated = law.selection(law.read(folder, "pilot"))
    original = law.read(folder, "heads")["loss"]
    samples = iter(hd.records(folder / "heads", "heads", ph.POSITIONS))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = {}
    for i, (item, _, _) in enumerate(hd.histories(root, "heads", scales, markers, files, check)):
        grid, _ = ph.geometry(root, item)
        static = ph.conditioning(item, scales, device)
        for j, p in enumerate(ph.POSITIONS):
            check()
            case, pos, r = next(samples)
            require(case == item.case and pos == p, "History mismatch")
            d = reference(item.fields[p, 8], grid)
            np.testing.assert_allclose(d, r["velocity"], rtol=1e-11, atol=1e-12)
            z = r["now"][0]
            label = r["label"][0]
            mean = np.broadcast_to(d.mean(axis=2, keepdims=True), d.shape)
            shifts = (d, -d, mean, calibrated * d)

            def losses(before, after, moves=shifts):
                return np.stack(
                    [
                        score(before, after, x)
                        for x in (before, *(direct(before, u) for u in moves))
                    ],
                    axis=1,
                )

            expected = original[i, j, :, :, 0, 0][
                :, [law.TESTS.index(k) for k in (*NAMES[:-1], f"speed_{calibrated:g}")]
            ]
            measured = losses(z, label)
            np.testing.assert_allclose(measured, expected, rtol=1e-10)
            now = single(model, axes, item.fields, p, scales, static)
            future = single(model, axes, item.fields, p + 1, scales, static)
            name = f"{case.sid}-{p}.npz"
            manifest[name] = hd.persist(
                out, name, loss=losses(now, future), error=np.max(abs(measured / expected - 1))
            )
        print(item.case.sid, "verified", flush=True)
    check()
    hd.save(out, "heads", device, manifest, axes=ph.PILOT, speed=calibrated, variants=NAMES)


def reduce(folder, out):
    meta, r = report.load(folder, "disjoint", ph.POSITIONS)
    require(
        tuple(meta["variants"]) == NAMES
        and meta["speed"] == law.selection(law.read(folder, "pilot")),
        "Control mismatch",
    )
    loss = r["loss"].sum(1)
    skill = 1 - loss / loss[:, :, :1]
    rows = [
        {
            "region": region,
            "rule": name,
            **report.describe("phase", skill[:, i, k]),
            "wins": int((skill[:, i, k] > 0).sum()),
        }
        for i, region in enumerate(ph.REGIONS)
        for k, name in enumerate(NAMES)
    ]
    prior.dump(out, "disjoint", rows)
    with (out / "verification.json").open("x") as f:
        json.dump(
            {
                "max_relative_error": float(r["error"].max()),
                "comparisons": int(r["error"].size) * len(NAMES) * len(ph.REGIONS),
            },
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report is not None:
        reduce(args.folder, args.report)
    else:
        run(args.root, args.weights, args.folder, args.device)
