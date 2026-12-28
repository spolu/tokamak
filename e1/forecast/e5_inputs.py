"""Train220 only: fix reference statistics, global draws and the shared host cache."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
from e0 import floor, moment9, reference, review

from freerun import diagnostics, rules

from . import data, e5_panel, exports, startup, stats
from .fit import write_json


def require(ok, message):
    if not ok:
        raise ValueError(message)


def serial(sizes, plan):
    """Fingerprint each complete recovery interval, including each rank's ordered slice."""
    require(len(sizes) == e5_panel.TRAIN and min(sizes) >= 48, "Wrong train220 lengths")
    require(
        plan.batch in (4, 8) and plan.horizon == 1 and not plan.updates % plan.recover_every,
        "Schedule",
    )
    rng, extra = startup.streams(plan)
    history = getattr(plan, "history", 4)
    seen = [np.zeros(n, dtype=np.int64) for n in sizes]
    checkpoints = {}
    stream = hashlib.sha256()
    for end in range(plan.recover_every, plan.updates + 1, plan.recover_every):
        draws = np.empty((plan.recover_every, 2, plan.batch), dtype="<i8")
        for i in range(len(draws)):
            ids, targets = startup.draw_batch(rng, sizes, plan.batch, extra=extra)
            draws[i] = ids, targets
            for j, t in zip(ids, targets, strict=True):
                seen[j][t] += 1
        stream.update(draws.tobytes())
        checkpoints[str(end)] = {
            "interval": hashlib.sha256(draws.tobytes()).hexdigest(),
            "draw_sha256": stream.hexdigest(),
            "sampler": hashlib.sha256(
                json.dumps(startup.sampler_state(rng, extra), sort_keys=True).encode()
            ).hexdigest(),
            "unique": sum(int(np.count_nonzero(s)) for s in seen),
            "padded_by_target": np.stack([s[1:history] for s in seen]).sum(0).tolist(),
            "padded_unique": sum(int(np.count_nonzero(s[1:history])) for s in seen),
            **(
                {
                    "age_bands": [
                        int(sum(s[a:b].sum() for s in seen))
                        for a, b in ((1, 21), (21, 101), (101, None))
                    ],
                    "g0_visible": int(sum(s[1 : history + 1].sum() for s in seen)),
                }
                if hasattr(plan, "startup_mix")
                else {}
            ),
            "targets_4_to_31": sum(int(s[4:32].sum()) for s in seen),
            "per_run": [[int(s.sum()), int(np.count_nonzero(s))] for s in seen],
        }
    return checkpoints


def calibrate(rows):
    """The E3 recipe, before scoring validation. E3's original limits stay frozen."""
    ids = tuple(c.sid for c in e5_panel.training())
    require(tuple(rows) == ids and all(str(rows[i]["id"]) == i for i in ids), "Training roster")
    count = int(sum(r["m9_cell_count"] for r in rows.values()))
    mu = sum(r["m9_total"] for r in rows.values()) / count
    sd = np.sqrt(sum(r["m9_squares"] for r in rows.values()) / count - mu**2)
    require(np.isfinite(sd).all() and (sd > 0).all(), "Bad train220 scales")
    cuts = {i: floor.moment_run(r) for i, r in rows.items()}
    limits = {}
    for key in floor.SIGNALS:
        powers = [
            floor.average(floor.centered(r[key][:100], r["weight"]) ** 2, r["weight"])
            for r in cuts.values()
        ]
        limits[key] = (3 * np.median(np.sqrt(powers), axis=0)).tolist()
    pairs = {k: floor.pair(r, limits) for k, r in cuts.items()}
    for sid, pair in pairs.items():
        review.check_transport(cuts[sid], pair)
    flux, tolerance = {}, {}
    for loc in reference.LOCATIONS:
        sample = [p[loc] for p in pairs.values()]
        flux[loc] = {k: float(np.median([abs(r["A"][k]) for r in sample])) for k in rules.FLUX}
        tolerance[loc] = {
            k: float(np.quantile([rules.power_error(r, k) for r in sample], 0.9))
            for k in rules.POWER
        }
    worst = np.max([r["m9_nonpositive"] / r["m9_cell_count"] for r in rows.values()], axis=0)
    plane = [
        moment9.nonpositive(x).sum(axis=(0, 2, 3))
        for r in rows.values()
        for x in np.split(r["moment9"], 2)
    ]
    return {
        "field_mean": mu.tolist(),
        "field_std": sd.tolist(),
        "cells": count,
        "thresholds": limits,
        "flux_scale": flux,
        "power_log_tolerance": tolerance,
        "grid_fraction_limit": (rules.GRID_MARGIN * worst).tolist(),
        "plane_count_limit": np.max(plane, axis=0).tolist(),
        "reference": floor.aggregate(pairs, ids=ids),
    }


def restore_scales(info):
    def transform(name):
        return stats.Transform(**{k: np.asarray(v) for k, v in info[name].items()})

    return stats.Scales(
        "train220",
        tuple(info["markers"]),
        *(transform(k) for k in ("fields", "geometry", "controls")),
    )


def receipt(root, case, pins):
    folder = root / case.prefix
    marker = (folder / exports.MARKER).read_bytes()
    blobs = [(folder / k / "index.json").read_bytes() for k in ("core", "extended")]
    row = e5_panel.inspect(case, marker, pins[case.prefix]["sha256"], *blobs)
    require(row.input_bytes == pins[case.prefix]["bytes"], "Unmatched byte count")
    return row, json.loads(marker)["objects"], [json.loads(b) for b in blobs]


def pack(root, dest, pins, calibration, guard, *, workers=8, note=print, extras=None):
    """Read each run once. Rebuild training scales independently; never store padded frames."""
    train = e5_panel.training()
    valid = exports.cohort("validation")
    require(set(pins) == {c.prefix for c in train + valid}, "Wrong input scope")
    info = {c: receipt(root, c, pins) for c in train + valid}
    sizes, validation = e5_panel.lengths([info[c][0] for c in train], [info[c][0] for c in valid])
    require(
        sum(sizes) == 181003 and sum(sizes) * np.prod(data.GRID) == calibration["cells"],
        "Training support",
    )
    dest.mkdir(mode=0o700)
    mean, std = map(np.array, (calibration["field_mean"], calibration["field_std"]))
    dynamic = stats.Transform(mean, std, np.zeros(9, dtype=bool))
    base = {}
    for label, cases, lengths in (("train220", train, sizes), ("validation", valid, validation)):
        folder = dest / label
        folder.mkdir()
        frames = np.lib.format.open_memmap(
            folder / "frames.npy", mode="w+", dtype="<f4", shape=(sum(lengths), 9, *data.GRID)
        )
        starts = np.cumsum([0, *lengths[:-1]])
        if extras is not None:
            extras.begin(folder, lengths)

        def one(i, cases=cases, starts=starts, frames=frames, label=label):
            guard()
            c = cases[i]
            p = root / c.prefix
            _, objects, (a, b) = info[c]
            for k in (
                "core/fields.npy",
                "extended/fields.npy",
                "core/geometry.npz",
                exports.REFERENCE,
            ):
                exports.verify_file(p / k, objects[k])
            if extras is not None:
                extras.add(p, b, starts[i], len(a["frame"]))
            geo = data.geometry(p / "core/geometry.npz")
            ctrl = np.array([c.kappa, c.delta, c.power], dtype=float)
            x = data.assemble(
                *(
                    np.load(p / k / "fields.npy", mmap_mode="r", allow_pickle=False)
                    for k in ("core", "extended")
                ),
                a,
                b,
            )
            sums, squares, delta8, delta32 = np.zeros((4, 9))
            for j in range(0, len(x), 16):
                guard()
                block = x[j : j + 16].astype("f8")
                sums += block.sum(axis=(0, 2, 3, 4))
                squares += np.square(block).sum(axis=(0, 2, 3, 4))
                frames[starts[i] + j : starts[i] + j + len(block)] = dynamic.apply(block, 1)
                lo = max(8, j)
                diff = np.square(block[lo - j :] - x[lo - 1 : j + len(block) - 1])
                delta8 += diff.sum(axis=(0, 2, 3, 4))
                delta32 += diff[max(0, 32 - lo) :].sum(axis=(0, 2, 3, 4))
            cells = int(np.prod(data.GRID))
            with np.load(p / exports.REFERENCE, allow_pickle=False) as ref:
                require(
                    str(ref["id"]) == c.sid
                    and str(ref["manifest"]) == exports.PIN
                    and tuple(ref["moment9_fields"]) == data.FIELDS
                    and int(ref["m9_cell_count"]) == len(x) * cells
                    and int(ref["m9_forecast_origins"]) == len(x) - 8,
                    "Wrong reference",
                )
                np.testing.assert_allclose(
                    (sums - ref["m9_total"]) / (std * cells * len(x)), 0, atol=1e-10
                )
                np.testing.assert_allclose(squares, ref["m9_squares"], rtol=1e-10)
                np.testing.assert_allclose(delta8, ref["m9_forecast_delta_squared"], rtol=1e-10)
                with np.load(p / "core/geometry.npz", allow_pickle=False) as geometry:
                    ix, iz = reference.midplane(geometry["x"], geometry["z"])
                    np.testing.assert_array_equal(
                        np.take(x[-200:, ..., iz], ix, axis=2), ref["moment9"]
                    )
                    if label == "validation":
                        left, right = [
                            diagnostics.plane(v, geometry) for v in np.split(x[-200:], 2)
                        ]
                        baseline = diagnostics.compare(left, right, calibration["thresholds"])
                        original = floor.pair(
                            floor.moment_run(dict(ref)), calibration["thresholds"]
                        )
                        for loc in reference.LOCATIONS:
                            for side in ("A", "B"):
                                for k in rules.FLUX:
                                    np.testing.assert_allclose(
                                        baseline[loc][side][k],
                                        original[loc][side][k],
                                        rtol=1e-9,
                                        atol=1e-12,
                                    )
            return geo, ctrl, sums, squares, delta32 / ((len(x) - 32) * cells * std**2)

        rows = []
        with ThreadPoolExecutor(workers) as pool:
            for n, row in enumerate(pool.map(one, range(len(cases))), 1):
                rows.append(row)
                if n % 10 == 0 or n == len(cases):
                    note("packed", label, n, "of", len(cases))
        frames.flush()
        del one, frames
        if extras is not None:
            extras.finish(label, cases, lengths, guard, workers)
        if label == "train220":
            new_mean = sum(r[2] for r in rows) / calibration["cells"]
            new_std = np.sqrt(sum(r[3] for r in rows) / calibration["cells"] - new_mean**2)
            np.testing.assert_allclose((new_mean - mean) / std, 0, atol=1e-10)
            np.testing.assert_allclose(new_std, std, rtol=1e-10)
            scales = stats.Scales(
                label,
                tuple(info[c][0].marker_sha256 for c in cases),
                dynamic,
                stats.population((r[0] for r in rows), allow_constant=True),
                stats.population((r[1][:, None] for r in rows), allow_constant=True),
            )
            if extras is None:
                write_json(dest / "scales.json", asdict(scales))
        np.savez(
            folder / "static.npz",
            sizes=lengths,
            geo=np.stack([scales.geometry.apply(r[0], 0) for r in rows]),
            ctrl=np.stack([scales.controls.apply(r[1], 0) for r in rows]),
        )
        base[label] = {
            "mse": float(np.mean([r[4] for r in rows])),
            "targets": sum(lengths) - 32 * len(cases),
            "per_run": {c.sid: r[4].tolist() for c, r in zip(cases, rows, strict=True)},
        }
    if extras is not None:
        write_json(dest / "scales.json", asdict(scales) | {"m3": extras.info})
    write_json(dest / "persistence.json", base)
    return base
