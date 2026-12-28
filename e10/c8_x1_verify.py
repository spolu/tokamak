"""Independent scalar cross-check of X1 against the prescribed ±5% gradient and raw DG cells."""

import argparse
import cmath
import csv
import json
import math
from pathlib import Path

import numpy as np
from forecast.exports import digest

from e0.physics import CHARGE, MASS

from . import c8_boundary as b
from .c8 import require

MODES = (3, 4, 5)
GAMMA = {"elc": 0.5, "ion": -0.6854928432463464}


def coefficient(dg, i, j, k):
    """Combine the two species and four native x,z cells before the y transform."""
    line = dg[:2, i : i + 2, :, j : j + 2, 0].mean(axis=(0, 1, 3)) * (2e-19 / math.sqrt(8 * 24))
    return sum(value * cmath.exp(-2j * math.pi * k * y / 24) for y, value in enumerate(line))


def rotation(pair, i, j, k):
    start, end = (coefficient(frame, i, j, k) for frame in pair)
    require(abs(start) * abs(end) > 0, "Undefined phase")
    return cmath.phase(end / start), abs(start) * abs(end)


def forecast(base, grid, species, i, j, k, dt):
    # Use the *prescription* 1.05 - 0.95 and the unchanged GPU start instead of
    # either kinetic overlay's measured pressure or the main reference arrays.
    s = int(species == "ion")
    terms = []
    for a in range(i, i + 2):
        for c in range(j, j + 2):

            def ring(ch, r, c=c):
                return math.fsum(base[ch, r, :, c, 0]) / 24

            slope = (ring(6 + s, a + 1) - ring(6 + s, a - 1)) / (2 * grid.dx)
            terms.append(math.fsum(grid.factor[a, :, c]) / 24 * slope / ring(s, a))
    dv = 0.1 * MASS[species] / (2 * CHARGE[species]) * math.fsum(terms) / 4
    return -2 * math.pi * k * dt / (24 * grid.dy) * GAMMA[species] * dv


def scalar(rows):
    a, p, r, w = np.asarray(rows).T

    def loss(b):
        return 0.5 * math.fsum(
            q * abs(cmath.exp(1j * u) - cmath.exp(1j * b * v)) ** 2
            for u, v, q in zip(a, p, w, strict=True)
        )

    def rms(v):
        return math.degrees(math.sqrt(math.fsum(w * v * v) / math.fsum(w)))

    l0, l1, l2 = map(loss, (0, 1, -1))
    proj = math.fsum(a * p * w) / math.fsum(p * p * w)
    seen = rms(a) > 5 * rms(r)
    return {
        "terms": len(a),
        "weight": math.fsum(w),
        "observed_deg": rms(a),
        "predicted_deg": rms(p),
        "repeat_deg": rms(r),
        "projection": proj,
        "loss_zero": l0,
        "loss_rule": l1,
        "loss_reverse": l2,
        "same_sign": int((a * p > 0).sum()),
        "above_repeat": int(seen),
        "amplitude": int(seen and l1 < l0 and l1 < l2),
        "direction": int(seen and proj > 0 and l1 < l2),
    }


def contrasts(control, plus, minus, grid, species, dt):
    groups = {str(k): [] for k in MODES}
    for k in MODES:
        for i in (4, 6):
            for j in range(2, 14, 2):
                (a0, u), (a1, v), (pos, _), (neg, _) = [
                    rotation(pair, i, j, k) for pair in (*control, plus, minus)
                ]
                groups[str(k)].append(
                    (
                        math.remainder(pos - neg, math.tau),
                        forecast(control[0][0], grid, species, i, j, k, dt),
                        math.remainder(a0 - a1, math.tau),
                        math.sqrt(u * v),
                    )
                )
    groups["pooled"] = [r for rows in groups.values() for r in rows]
    return {name: scalar(rows) for name, rows in groups.items()}


def source_pair(side, species, plus, minus):
    """Descriptive scaling after inspecting the near-zero initial source norms."""
    out = []
    for i, sp in enumerate(("elc", "ion")):
        for j, q in ((0, "density"), (2, "hamiltonian")):
            u, v = plus[:, i, j], minus[:, i, j]

            def size(a):
                return math.sqrt(np.vdot(a, a))

            initial = (size(u[0]) + size(v[0])) / 2
            final = (size(u[1]) + size(v[1])) / 2
            require(final > 0 and initial > 0, "Missing source")
            out.append(
                {
                    "side": side,
                    "species": species,
                    "source": sp,
                    "quantity": q,
                    "initial_norm": initial,
                    "final_norm": final,
                    "endpoint_relative": size(u[1] - v[1]) / final,
                }
            )
    return out


def read(path, marker, key):
    obj = path / key
    require(
        not obj.is_symlink() and digest(obj) == marker["files"][key]["sha256"],
        "Changed observation",
    )
    with np.load(obj, allow_pickle=False) as rec:
        return rec["dg"], rec.get("source", None)


def verify(root, folder, tables, out):
    b.guard(root, out, folder, folder / "w01", tables, root / "inspect-c8/x1")
    data = folder / "w01"
    receipt = json.loads((data / "results.json").read_bytes())
    marker = b.pinned(data / "complete.json", receipt["sha256"])
    require(
        marker["status"] == "complete" and marker["frames"] == 24 and receipt["branches"] == 8,
        "Incomplete run",
    )
    pairs = b.pinned(root / "sepphase/verified.json", b.VERIFIED)
    with (tables / "response.csv").open() as f:
        published = {(r["side"], r["species"], r["mode"]): r for r in csv.DictReader(f)}
    require(len(published) == 16, "Incomplete table")
    errors = []
    projections = []
    sources = []
    for side in ("nt", "pt"):
        _, clock, grid, _, _ = b.materials(root, side)
        control = []
        for branch in ("d0", "d1"):
            info = pairs[f"{side}-{branch}"]
            c = Path(info["folder"])
            ref = b.pinned(c / "complete.json", info["pin"])
            control.append([read(c, ref, f"{branch}/{i:02}.npz")[0] for i in (0, 1)])
        for sp in GAMMA:
            measurements = []
            source = []
            for sign in "pm":
                name = f"{side}-{sp[0]}{sign}"
                arms = [
                    read(data, marker, name + "/" + label + ".npz")
                    for label in ("check", "origin", "target")
                ]
                require(
                    all((dg[[0, 1, 6, 7], :12, ..., 0] > 0).all() for dg, _ in arms),
                    "Closed-region invalid sample",
                )
                measurements.append([dg for dg, _ in arms[1:]])
                source.append(np.stack([s for _, s in arms[1:]]))
            sources.extend(source_pair(side, sp, *source))
            for mode, row in contrasts(
                control, *measurements, grid, sp, clock[1] - clock[0]
            ).items():
                line = published[side, sp, mode]
                for key, value in row.items():
                    expected = float(line[key])
                    if key.startswith("loss_"):
                        errors.append(abs(value - expected) / expected)
                    if key == "projection":
                        projections.append(abs(value - expected))
                    if isinstance(value, int):
                        require(value == expected, "Integer mismatch")
                    else:
                        np.testing.assert_allclose(value, expected, rtol=2e-9, atol=2e-12)
    require(
        len(errors) == 48 and max(errors) < 2e-9 and max(projections) < 1e-10, "Cross-check failed"
    )
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    b.dump(out, "source-endpoints", sources)
    b.src.write_json(
        out,
        "verification.json",
        {
            "loss_sums": len(errors),
            "max_relative_loss_error": max(errors),
            "projections": len(projections),
            "max_absolute_projection_error": max(projections),
            "closed_nonpositive_density_or_perp_pressure": 0,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "tables", "out"):
        parser.add_argument(name, type=Path)
    verify(**vars(parser.parse_args()))
