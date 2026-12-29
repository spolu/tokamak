"""Frozen Deep XL MSE. Train220 autonomous cold-start pilot, no fit or validation data."""

import json
import time

import numpy as np
import torch
from e0 import moment9

import deep_xl
from forecast import data, e5_inputs, e5_panel, e5_repeat, exports
from forecast.e5_inputs import require
from freerun import startup_metrics
from nullstart import replay

WEIGHTS = "5c9c2c0e885f4997e2472397460e2442609f8677624304043fa30e429bdfee5b"
IDENTITY = "fa72c06639920e474ba378c348e3c8d1d694c0480ad169ba7e8e6a9d30492db9"
SCALES = "e5c37cc93d185d24aba3165863673ccf484c268e413b39d6a5d65defccfb6f63"
CALIBRATION = "903336ecd5c38e08f43c0ec14cecc98165200f379a71a7a70cf08fbcbc378adb"
STEPS = 1000
WORLD = 8
SITE_FIELDS = ("ne", "Te", "Ti", "exb_turb", "Qe", "Qi")


def training(rank):
    require(type(rank) is int and rank in range(WORLD), "GPU rank")
    return e5_panel.training()[rank::WORLD]


def windows(end):
    """One-indexed frame numbers, inclusive end. Prediction array index zero means G₁."""
    require(type(end) is int and 520 <= end <= 1047, "Native endpoint")
    target = min(end, STEPS)
    return {
        "matched": target,
        "previous": target - 100,
        "fixed": STEPS,
        "fixed_previous": STEPS - 100,
    }


def inputs(folder, rows):
    cases = e5_panel.training()
    require(set(rows) == {c.sid for c in cases}, "Unexpected roster")
    for key, pin in [("identity", IDENTITY), ("scales", SCALES), ("calibration", CALIBRATION)]:
        require(exports.digest(folder / (key + ".json")) == pin, "Historical evidence mismatch")
    identity = json.loads((folder / "identity.json").read_bytes())
    scales = json.loads((folder / "scales.json").read_bytes())
    require(
        identity["settings"]["run"] == deep_xl.MSE
        and identity["history"] == 8
        and identity["split"] == exports.PIN
        and identity["field_order"] == list(data.FIELDS)
        and identity["settings"]["train_ids"] == [c.sid for c in cases]
        and identity["inputs"] == scales["markers"] == [rows[c.sid]["marker"] for c in cases]
        and identity["transforms"] == {k: scales[k] for k in ("fields", "geometry", "controls")},
        "Not the frozen model",
    )
    ends = [rows[c.sid]["end"] for c in cases]
    require(sum(ends) == 180783 and sum(e >= STEPS for e in ends) == 10, "Native ages")
    for case in cases:
        row = rows[case.sid]
        windows(row["end"])
        require(row["controls"] == [case.kappa, case.delta, case.power], "Controls")
    return e5_inputs.restore_scales(scales), identity


def load(folder, case, row):
    require(
        case in e5_panel.training() and row["controls"] == [case.kappa, case.delta, case.power],
        "Unexpected case",
    )
    f = folder / (case.sid + ".npy")
    g = folder / (row["geometry"] + ".npz")
    require(
        exports.digest(f) == row["file"] and exports.digest(g) == row["geometry"],
        "Unverified initial state",
    )
    z = np.load(f, allow_pickle=False)
    require(
        z.dtype == np.dtype("<f4")
        and z.shape == (9, *data.GRID)
        and np.isfinite(z).all()
        and (z[:2] > 0).all(),
        "Initial state",
    )
    return z, data.geometry(g), np.array(row["controls"], dtype=np.float64)


def restore(folder, identity):
    """One worker per device, single trajectories. Same numerical policy as terminal FP32 replay."""
    require(torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name(0), "Device")
    e5_repeat.configure()
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return restore_cpu(folder, identity).to("cuda")


def check_state(state, identity):
    # The checkpoint stores tuples (e.g. grid, fields, devices). The paired JSON
    # manifest represents all sequences as arrays. Compare complete serialized
    # contracts, including value types, independently of dictionary insertion order.
    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))

    require(
        canonical(state["identity"]) == canonical(identity)
        and state["step"] == state["scheduler"]["last_epoch"] == 400000,
        "Terminal identity",
    )


def restore_cpu(folder, identity):
    """Use the same full checkpoint checks on the controller and every inference rank."""
    path = folder / "terminal.pt"
    require(exports.digest(path) == WEIGHTS, "Terminal checkpoint hash")
    state = torch.load(path, weights_only=True, map_location="cpu")
    check_state(state, identity)
    net = deep_xl.build(deep_xl.SIZE)
    net.load_state_dict(state["model"], strict=True)
    require(
        sum(p.numel() for p in net.parameters()) == 96_005_032
        and all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in net.parameters()),
        "Unexpected network",
    )
    return net.eval()


def rollout(net, scales, raw, steps, guard):
    require(0 < steps <= STEPS and net.history == 8 and not net.training, "Replay contract")
    device = next(net.parameters()).device
    z, g, c = [
        torch.from_numpy(transform.apply(x, 0)).to(device)
        for transform, x in zip((scales.fields, scales.geometry, scales.controls), raw, strict=True)
    ]
    return replay.evolve(net, replay.initial(z, slots=8), g, c, steps, guard)


def estimate(seconds, remaining):
    """Admission uses slowest of eight concurrent FP32 64-step trials, plus explicit overhead."""
    t = np.asarray(seconds)
    require(t.shape == (WORLD,) and np.all(np.isfinite(t) & (t > 0)), "Timing panel")
    rate = 64 / float(t.max())
    cost = 1.30 * STEPS * max(len(training(r)) for r in range(WORLD)) / rate + 1500
    require(cost < remaining, "Not enough protected time for all 220")
    return {"slowest_steps_s": rate, "reserved_s": cost}


def physical(z, scale):
    return z * scale.std[:, None, None, None] + scale.mean[:, None, None, None]


def measurements(z, reason, scale, geo, end, guard):
    valid = len(z) - int(bool(reason))
    require(
        z.dtype == np.float32
        and z.shape[1:] == (9, *data.GRID)
        and 0 < len(z) <= STEPS
        and (reason in ("nonfinite", "runaway") or (not reason and valid == STEPS)),
        "Bad trajectory",
    )
    raw = {}
    for key, stop in windows(end).items():
        raw[key + "_end"] = stop
        if stop <= valid:
            guard()
            info = startup_metrics.profile(physical(z[stop - 100 : stop], scale), geo)
            raw.update({key + "_" + k: v for k, v in info.items()})
    counts = np.empty((valid, 6), dtype=np.int64)
    for first in range(0, valid, 20):
        guard()
        v = physical(z[first : min(first + 20, valid)], scale)
        require(np.isfinite(v).all(), "Invalid valid prefix")
        counts[first : first + len(v)] = moment9.nonpositive(v).sum(axis=(2, 3, 4))
    raw.update(grid=counts, metrics=startup_metrics.METRICS, valid=valid, reason=reason or "")
    return raw


def probe(net, scales, raw, guard):
    a, fail = rollout(net, scales, raw, 8, guard)
    require(not fail, "Warmup stop")
    torch.cuda.synchronize()
    start = time.monotonic()
    z, fail = rollout(net, scales, raw, 64, guard)
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    require(not fail and np.array_equal(a, z[:8]) and len(z) == 64, "Nonrepeatable probe")
    return {"seconds": seconds, "steps": len(z), "peak": torch.cuda.max_memory_allocated()}


def run_one(net, scales, folder, case, row, dest, guard):
    guard()
    start = time.monotonic()
    raw = load(folder, case, row)
    z, reason = rollout(net, scales, raw, STEPS, guard)
    elapsed = time.monotonic() - start
    pred = dest / (case.sid + ".npy")
    with pred.open("xb") as f:
        np.save(f, z, allow_pickle=False)
    trace = exports.digest(pred)
    with np.load(folder / (row["geometry"] + ".npz"), allow_pickle=False) as g:
        info = measurements(z, reason, scales.fields, dict(g), row["end"], guard)
    stats = dest / (case.sid + ".npz")
    with stats.open("xb") as f:
        np.savez(
            f,
            **info,
            sid=case.sid,
            endpoint=row["end"],
            checkpoint=WEIGHTS,
            prediction=trace,
            initial=row["file"],
            marker=row["marker"],
            geometry=row["geometry"],
            elapsed=elapsed,
        )
    return pred, stats
