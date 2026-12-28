"""E4-C: verified, exact origin rows; separate immutable maps for M3 and kinetic inputs."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
import torch

from . import data, e5_inputs, e5_panel, exports, fit, moment13, startup, stats
from .e5_inputs import require

WIDTHS = {"m3": 4, "kinetic": 192}
CHANNELS = sum(WIDTHS.values())
SLICES = {"m3": slice(0, 4), "kinetic": slice(4, CHANNELS)}
EXTRA = ("kinetic/index.json", "kinetic/distribution.npy", "kinetic/velocity.npz")
REFERENCE = "5507d3e42705330446df91607d824f517169da50"


def policy():
    return {
        "training_targets": 36_237,
        "sampling": "uniform_run_then_uniform_simultaneous_origin_with_next_frame",
        "history": 8,
        "first_origin": 0,
        "stride": 5,
        "lead": 1,
        "padding": "zero_after_standardization",
        "evaluation_support_history": 32,
        "side_at_origin_only": True,
    }


def draw(rng, sizes):
    ids, ordinal = startup.draw_batch(rng, [(n + 3) // 5 + 1 for n in sizes], 8)
    return ids, [5 * (j - 1) + 1 for j in ordinal]


def serial(sizes, plan):
    require(len(sizes) == 220 and sum(sizes) == 181_003 and plan.batch == 8, "Roster")
    rng = np.random.default_rng(plan.seed)
    stream = hashlib.sha256()
    summary = {}
    seen = [np.zeros(n, dtype=np.int64) for n in sizes]
    for end in range(plan.recover_every, plan.updates + 1, plan.recover_every):
        seq = np.asarray([draw(rng, sizes) for _ in range(plan.recover_every)], dtype="<i8")
        for ids, t in seq:
            for i, j in zip(ids, t, strict=True):
                seen[i][j] += 1
        stream.update(seq.tobytes())
        summary[str(end)] = {
            "interval": hashlib.sha256(seq.tobytes()).hexdigest(),
            "draw_sha256": stream.hexdigest(),
            "sampler": hashlib.sha256(
                json.dumps(rng.bit_generator.state, sort_keys=True).encode()
            ).hexdigest(),
            "unique": sum(int(np.count_nonzero(row)) for row in seen),
            "padded_by_target": np.stack([row[1:8] for row in seen]).sum(0).tolist(),
            "per_run": [[int(row.sum()), int(np.count_nonzero(row))] for row in seen],
        }
    return summary


def check_control(state, info, scales):
    identity = state["identity"]
    encoded = json.dumps(identity, sort_keys=True, allow_nan=False).encode()
    require(
        state["run"] == identity["settings"]["run"] == "xl-c8-base"
        and identity["revision"] == REFERENCE
        and identity["history"] == 8
        and state["step"] == state["scheduler"]["last_epoch"] == 400_000
        and identity["split"] == exports.PIN
        and tuple(identity["field_order"]) == data.FIELDS
        and identity["panel"] == scales["panel"] == "train220"
        and tuple(identity["inputs"]) == tuple(scales["markers"])
        and all(identity["transforms"][k] == scales[k] for k in ("fields", "geometry", "controls"))
        and hashlib.sha256(encoded).hexdigest() == info["identity_sha256"],
        "Frozen continuation identity",
    )


def kinetic_clock(core, ext, kinetic):
    frame, times, revisions = data.clock(core, ext)
    (n,) = startup.lengths([frame])
    t = kinetic["frame"]
    require(
        kinetic["species"] == ["elc", "ion"]
        and all(type(v) is int for v in t)
        and t == list(range(0, n, 5))
        and len(kinetic["time_s"]) == len(t)
        and np.asarray(kinetic["time_s"]).shape == (len(t),)
        and np.allclose(times[t], kinetic["time_s"], rtol=0, atol=1e-12)
        and np.array_equal(revisions[t], kinetic["revision"]),
        "Kinetic synchronization",
    )
    return [v for v in t if v + 1 < n]


def kinetic_layout(values):
    """[t,s,x,y,z,v,mu] to [t,s*v*mu,x,y,z], without a density conversion."""
    require(values.shape[1:] == (2, *data.GRID, 12, 8), "Distribution shape")
    return values.transpose(0, 1, 5, 6, 2, 3, 4).reshape(len(values), 192, *data.GRID)


def blocks(path, positions, total, eligible, guard):
    f = np.load(path / EXTRA[1], mmap_mode="r", allow_pickle=False)
    x = np.load(path / "extended/fields.npy", mmap_mode="r", allow_pickle=False)
    require(f.dtype == x.dtype == np.dtype("<f4") and len(f) == total, "Kinetic payload")
    for j in range(0, len(eligible), 4):
        guard()
        rows = eligible[j : j + 4]
        k = kinetic_layout(f[j : j + len(rows)])
        m = x[np.ix_(rows, positions)]
        require(np.isfinite(m).all() and np.isfinite(k).all(), "Nonfinite snapshot")
        yield j, m, k
    if total > len(eligible):
        require(np.isfinite(f[-1]).all(), "Nonfinite terminal snapshot")


def moments(parts):
    """Channelwise FP64 sufficient statistics. Reject constants across the whole cohort."""
    count = 0
    mean = m2 = 0.0
    for _, m, k in parts:
        a = np.concatenate((m, k), axis=1, dtype=np.float64)
        n = len(a) * int(np.prod(a.shape[2:]))
        avg = a.mean(axis=(0, 2, 3, 4))
        a -= avg[None, :, None, None, None]
        np.square(a, out=a)
        delta = avg - mean
        m2 = m2 + a.sum(axis=(0, 2, 3, 4)) + delta**2 * (count * n / (count + n))
        mean = mean + delta * (n / (count + n))
        count += n
    require(count > 0, "Empty moments")
    return count, mean, m2


def merge(rows):
    cells = sum(n for n, _, _ in rows)
    mu = sum(n * m for n, m, _ in rows) / cells
    sd = np.sqrt(sum(q + n * (m - mu) ** 2 for n, m, q in rows) / cells)
    require(
        mu.shape == sd.shape == (CHANNELS,)
        and np.all(np.isfinite(mu) & np.isfinite(sd) & (sd > 0)),
        "Side scales",
    )
    return {
        key: stats.Transform(mu[sl], sd[sl], np.zeros(WIDTHS[key], dtype=bool))
        for key, sl in SLICES.items()
    }


def pack(root, dest, pin, calibration, guard, *, workers=6, note=print):
    """Build the ordinary nine-field cache and a separate, once-per-origin side cache."""
    pins = pin["runs"]
    control = pin["continuation"]
    e5_inputs.pack(root, dest, pins, calibration, guard, workers=workers, note=note)
    scales = json.loads((dest / "scales.json").read_bytes())
    path = root / "continuation.pt"
    require(exports.digest(path) == control["sha256"], "Wrong continuation")
    check_control(torch.load(path, weights_only=True, map_location="cpu"), control, scales)
    path.rename(dest / "continuation.pt")
    report = {"continuation": control, "policy": policy(), "widths": WIDTHS}
    for label, cases, expected in (
        ("train220", e5_panel.training(), 36_237),
        ("validation", exports.cohort("validation"), 2_536),
    ):
        folder = dest / label
        layouts = []
        for c in cases:
            guard()
            _, objects, (a, b) = e5_inputs.receipt(root, c, pins)
            path = root / c.prefix
            for key in (EXTRA[0], EXTRA[2]):
                exports.verify_file(path / key, objects[key])
            require(objects[EXTRA[2]]["sha256"] == pin["velocity"], "Velocity mapping changed")
            with np.load(path / EXTRA[2], allow_pickle=False) as g:
                for species in ("elc", "ion"):
                    require(
                        g[species + "_map"].shape == (12, 8, 4)
                        and all(
                            np.isfinite(g[species + name]).all()
                            for name in ("_map", "_vpar_edges", "_mu_edges")
                        ),
                        "Velocity map",
                    )
            kinetic = json.loads((path / EXTRA[0]).read_bytes())
            t = kinetic_clock(a, b, kinetic)
            layouts.append((path, moment13.columns(b), len(kinetic["frame"]), t, objects[EXTRA[1]]))
        origins = [row[3] for row in layouts]
        require(sum(map(len, origins)) == expected, "Side support")
        fit.write_json(folder / "origins.json", origins)
        starts = np.cumsum([0, *(len(row) for row in origins[:-1])])

        def scan(row, label=label):
            path, columns, total, t, obj = row
            exports.verify_file(path / EXTRA[1], obj)
            if label == "train220":
                return moments(blocks(path, columns, total, t, guard))

        with ThreadPoolExecutor(workers) as pool:
            measured = list(pool.map(scan, layouts))
        if label == "train220":
            require(
                sum(r[0] for r in measured) == expected * int(np.prod(data.GRID)), "Scale support"
            )
            transforms = merge(measured)
            report["scales"] = {key: asdict(value) for key, value in transforms.items()}
            note("verified training statistics for 196 side channels")
        frames = np.load(folder / "frames.npy", mmap_mode="r", allow_pickle=False)
        output = {
            key: np.lib.format.open_memmap(
                folder / (key + ".npy"), mode="w+", dtype="<f4", shape=(expected, width, *data.GRID)
            )
            for key, width in WIDTHS.items()
        }
        sizes = [
            len(json.loads((row[0] / "core/index.json").read_bytes())["frame"]) for row in layouts
        ]
        base = np.cumsum([0, *sizes[:-1]])

        def write(
            i,
            layouts=layouts,
            starts=starts,
            output=output,
            transforms=transforms,
            base=base,
            frames=frames,
        ):
            path, columns, total, t, _ = layouts[i]
            for j, m, k in blocks(path, columns, total, t, guard):
                sl = slice(starts[i] + j, starts[i] + j + len(m))
                for key, values in (("m3", m), ("kinetic", k)):
                    output[key][sl] = transforms[key].apply(values, 1) / np.float32(
                        np.sqrt(WIDTHS[key])
                    )
            selected = base[i] + np.array([v for v in t if v >= 31])
            delta = frames[selected + 1].astype("f8") - frames[selected]
            return np.square(delta).mean(axis=(0, 2, 3, 4))

        with ThreadPoolExecutor(workers) as pool:
            baseline = []
            for i, values in enumerate(pool.map(write, range(len(cases))), 1):
                baseline.append(values)
                if i % 10 == 0 or i == len(cases):
                    note("packed side inputs", label, i, "of", len(cases))
        for arr in output.values():
            arr.flush()
        report[label] = {
            "origins": expected,
            "reset": sum(sum(t >= 31 for t in row) for row in origins),
            "persistence": float(np.mean(baseline)),
            "per_run": dict(zip((c.sid for c in cases), baseline, strict=True)),
            "index_sha256": exports.digest(folder / "origins.json"),
        }
        del arr, output, frames, write
    fit.write_json(dest / "origin.json", report)
