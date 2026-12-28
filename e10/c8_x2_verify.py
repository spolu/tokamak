"""Independent X2 check: native DG stencils, direct harmonics and phasor distances."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from e0.physics import CHARGE, MASS

from . import c8_boundary as b
from . import c8_x1_verify as x1
from .c8 import require

SITES = [(i, j) for i in (4, 6) for j in range(2, 14, 2)]
SPANS = {"first": (1, 1), "early": (2, 4), "middle": (5, 8), "late": (9, 16)}


def native(dg, grid, i, j):
    """Four native cells. Pressure ratio cancels DG normalization; potential does not."""
    electric = []
    drift = [[], []]
    for a in (i, i + 1):
        for c in (j, j + 1):
            f = grid.factor[a, :, c]
            rings = dg[:, a - 1 : a + 2, :, c, 0]
            electric.append(math.fsum(f * (rings[8, 2] - rings[8, 0])) / math.sqrt(8))
            for s, sp in enumerate(("elc", "ion")):
                slope = math.fsum(rings[6 + s, 2] - rings[6 + s, 0])
                ratio = slope / math.fsum(rings[s, 1])
                drift[s].append(math.fsum(f) * ratio * MASS[sp] / (2 * CHARGE[sp]))
    return np.array([math.fsum(v) for v in (electric, *drift)]) / (4 * 24 * 2 * grid.dx)


def extract(dg, grid):
    z = [[x1.coefficient(dg, i, j, k) for k in x1.MODES] for i, j in SITES]
    u = [native(dg, grid, i, j) for i, j in SITES]
    return np.asarray(z), np.asarray(u)


def principal(a):
    return np.arctan2(np.sin(a), np.cos(a))


def interval(z, u, grid, times, species, kind, j):
    """Order A0, A1, +, −. Express rotation as a ratio instead of a cross spectrum."""
    start = j - 1 if kind == "step" else 0
    phase = np.angle(z[:, j] / z[:, start])
    a = principal(phase[2] - phase[3])
    r = principal(phase[0] - phase[1])
    w = np.sqrt(np.prod(np.abs(z[:2, j]) * np.abs(z[:2, start]), axis=0))
    # Independent quadrature: time-weight each branch *before* differencing the two.
    if kind == "net_initial":
        path = (times[j] - times[0]) * u[:, 0]
    else:
        require(kind in ("step", "net_path"), "Unknown integration")
        path = sum((times[t + 1] - times[t]) * u[:, t] for t in range(start, j))
    freq = -math.tau * np.array(x1.MODES) / (24 * grid.dy)
    sp = 1 if species == "elc" else 2
    e = (path[2, :, 0] - path[3, :, 0])[:, None] * freq
    p = (path[2, :, sp] - path[3, :, sp])[:, None] * freq * x1.GAMMA[species]
    control = (path[0, :, sp] - path[1, :, sp])[:, None] * freq * x1.GAMMA[species]
    return np.stack((a, r, w, e, p, control))


def evaluate(values):
    a, r, w, e, p, control = values.reshape(6, -1)
    total = math.fsum(w)
    require(total > 0 and np.isfinite(values).all() and (w > 0).all(), "Invalid support")

    def avg(v):
        return math.fsum(w * v) / total

    def rms(v):
        return math.degrees(math.sqrt(avg(principal(v) ** 2)))

    def distance(b):
        error = (np.cos(a) - np.cos(b)) ** 2 + (np.sin(a) - np.sin(b)) ** 2
        return math.fsum(w * error) / 2

    zero, electric, rule, reverse = map(distance, (0, e, e + p, e - p))
    residual = principal(a - e)
    drive = principal(p)
    base = avg(drive**2)
    proj = avg(drive * residual) / base if base else "undefined"
    obs = rms(a) > 5 * rms(r)
    press = rms(p) > 5 * rms(control)
    passed = obs and press
    return {
        "terms": len(w),
        "weight": total,
        "observed_deg": rms(a),
        "repeat_deg": rms(r),
        "pressure_deg": rms(p),
        "pressure_repeat_deg": rms(control),
        "electric_deg": rms(e),
        "predicted_deg": rms(e + p),
        "residual_deg": rms(residual),
        "pair_cos": avg(np.cos(a)),
        "repeat_cos": avg(np.cos(r)),
        "projection": proj,
        "same_sign": int((residual * drive > 0).sum()),
        "loss_zero": zero,
        "loss_E": electric,
        "loss_rule": rule,
        "loss_reverse": reverse,
        "observed_above_repeat": int(obs),
        "pressure_above_repeat": int(press),
        "resolved": int(passed),
        "direction": int(passed and rule < reverse and base > 0 and proj > 0),
        "amplitude": int(passed and rule < electric and rule < reverse),
    }


def verify(root, folder, tables, out):
    data = folder / "w01"

    def guard():
        b.guard(
            root,
            out,
            folder,
            data,
            tables,
            root / "inspect-c8/x2",
            b.exports.SPLIT.parent / "results/E10/c8/x2",
        )

    guard()
    receipt = json.loads((data / "results.json").read_bytes())
    marker = b.pinned(data / "complete.json", receipt["sha256"])
    require(
        marker["status"] == "complete" and marker["frames"] == 216 and receipt["branches"] == 12,
        "Partial panel",
    )
    old = b.pinned(root / "sepphase/verified.json", b.VERIFIED)

    def table(name, keys, count):
        with (tables / f"{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
        index = {tuple(r[k] for k in keys.split()): r for r in rows}
        require(len(index) == len(rows) == count, "Missing or duplicate comparisons")
        return index

    primary = table("response", "side species kind window mode", 832)
    first = table("replication", "side species weights mode", 32)
    errors, projections = [], []
    invalid = 0

    def compare(target, actual):
        for field, measured in actual.items():
            if isinstance(measured, str):
                require(target[field] == measured, "Undefined comparison")
                continue
            expected = float(target[field])
            if isinstance(measured, int):
                require(measured == expected, "Changed count or decision: " + field)
                continue
            if field.startswith("loss_"):
                errors.append(abs(measured / expected - 1) if expected else abs(measured))
            if field == "projection":
                projections.append(abs(measured - expected))
            require(
                math.isclose(measured, expected, rel_tol=2e-8, abs_tol=2e-10), "Mismatch: " + field
            )

    for side in ("nt", "pt"):
        guard()
        _, times, grid, _, _ = b.materials(root, side)
        historic = []
        for arm in ("d0", "d1"):
            q = old[side + "-" + arm]
            path = Path(q["folder"])
            manifest = b.pinned(path / "complete.json", q["pin"])
            historic.append([x1.read(path, manifest, f"{arm}/{j:02}.npz")[0] for j in (0, 1)])
        starts, features = {}, {}
        for arm in ("a0", "a1", "ep", "em", "ip", "im"):
            guard()
            starts[arm], features[arm] = [], []
            for j in range(17):
                dg, _ = x1.read(data, marker, f"{side}-{arm}/{j:02}.npz")
                invalid += int((dg[[0, 1, 6, 7], :12, ..., 0] <= 0).sum())
                if j < 2:
                    starts[arm].append(dg)
                features[arm].append(extract(dg, grid))
        for sp in x1.GAMMA:
            plus, minus = sp[0] + "p", sp[0] + "m"
            for label, controls in (("new", [starts["a0"], starts["a1"]]), ("X1", historic)):
                checked = x1.contrasts(
                    controls, starts[plus], starts[minus], grid, sp, times[1] - times[0]
                )
                for mode, row in checked.items():
                    compare(first.pop((side, sp, label, mode)), row)
            arms = [features[a] for a in ("a0", "a1", plus, minus)]
            z, u = (np.asarray([[f[i] for f in arm] for arm in arms]) for i in (0, 1))
            for kind in ("step", "net_initial", "net_path"):
                values = [interval(z, u, grid, times, sp, kind, j) for j in range(1, 17)]
                spans = {f"j{j:02}": (j, j) for j in range(1, 17)}
                if kind == "step":
                    spans.update(SPANS)
                for name, (lo, hi) in spans.items():
                    block = np.concatenate(values[lo - 1 : hi], axis=1)
                    for mode in ("3", "4", "5", "pooled"):
                        part = block if mode == "pooled" else block[..., int(mode) - 3]
                        compare(primary.pop((side, sp, kind, name, mode)), evaluate(part))

    require(
        not first and not primary and len(errors) == 3424 and len(projections) == 864, "Coverage"
    )
    require(max(errors) < 2e-8 and max(projections) < 2e-8, "Independent replay failed")
    guard()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    b.src.write_json(
        out,
        "verification.json",
        {
            "loss_sums": len(errors),
            "max_relative_loss_error": max(errors),
            "projections": len(projections),
            "max_absolute_projection_error": max(projections),
            "closed_nonpositive_density_or_perp_pressure_evolution": invalid,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "tables", "out"):
        parser.add_argument(name, type=Path)
    verify(**vars(parser.parse_args()))
