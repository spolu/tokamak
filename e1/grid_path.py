"""Read-only retrospective FAFT checkpoint replays and whole-state validity diagnostics."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from e0 import floor, moment9, reference
from e0.physics import MASS

from forecast import data, e5, exports, fit, panels, stats, training
from freerun import diagnostics, e5_replay, inputs, radial, rules, runner

MODELS = ("xl-400k", "xl-1.6m", "xxl-1.6m")
STRIDES = (2500, 10000, 10000)
REVISIONS = ("bf8193adb78bb4f449056cbe7c467afe3f9d6140", "67a291814935e8ff35b079238bfafc6062aa5715")
SITES = tuple(reference.LOCATIONS)
CELLS = 100 * int(np.prod(data.GRID))


def order():
    """Coarse to fine, independent of validation outcomes. Index 40 was already evaluated."""
    indices = dict.fromkeys(i for stride in (10, 5, 1) for i in range(stride, 40, stride))
    return {
        f"m{j}_{i:02}": (name, i * STRIDES[j]) for i in indices for j, name in enumerate(MODELS)
    }


def outputs():
    for key in order():
        for c in exports.cohort("validation"):
            yield f"{key}/{c.sid}.npz"
        yield f"{key}/scores.json"


def projection(a, b, c, t):
    """Nearest (n, M1, M2par) in train32 standard-deviation units, without centering.

    Rotation u=(a+c)/sqrt(2), v=(a-c)/sqrt(2) gives u >= hypot(v,t*b).
    For the nontrivial projection, alpha=1/(1+lambda), where lambda is the
    multiplier of (v²+t²b²-u²)/2. The boundary equation increases on [0,1].
    Endpoints give the polar cone (projection zero) and feasible cone (unchanged).
    """
    if not np.isfinite(t) or t <= 0:
        raise ValueError("Invalid moment scales")
    a, b, c = np.broadcast_arrays(*(np.asarray(x, dtype=np.float64) for x in (a, b, c)))
    u, v = (a + c) / np.sqrt(2), (a - c) / np.sqrt(2)
    lo, hi = np.zeros_like(u), np.ones_like(u)
    for _ in range(50):
        mid = (lo + hi) / 2
        d = mid + t**2 * (1 - mid)
        below = (2 * mid - 1) * np.sqrt(v**2 + (t * b / d) ** 2) < u
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    x = (lo + hi) / 2
    x = np.where(u <= -np.hypot(v, b / t), 0.0, x)
    vr, br = x * v, x * b / (x + t**2 * (1 - x))
    ur = np.hypot(vr, t * br)
    valid = u >= np.hypot(v, t * b)
    return tuple(
        np.where(valid, y, z)
        for y, z in ((a, (ur + vr) / np.sqrt(2)), (b, br), (c, (ur - vr) / np.sqrt(2)))
    )


def correction(fields, scale):
    """Sum squared distance to the closed physical set per channel. Never modify inputs."""
    scale = np.asarray(scale, dtype=float)
    if scale.shape != (9,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid train32 scales")
    x = np.asarray(fields, dtype=np.float64)
    if x.shape[1] != 9 or not np.isfinite(x).all():
        raise ValueError("Expected finite physical fields")
    total = np.zeros(9)
    for s in (0, 1):
        n, m, p, q = (x[:, j] for j in (s, s + 2, s + 4, s + 6))
        bad = (n < 0) | (p < 0) | (n * p < m * m)
        if bad.any():
            v = (n[bad] / scale[s], m[bad] / scale[s + 2], p[bad] / scale[s + 4])
            t = np.sqrt(2) * scale[s + 2] / np.sqrt(scale[s] * scale[s + 4])
            for i, (before, after) in enumerate(zip(v, projection(*v, t), strict=True)):
                total[s + 2 * i] = np.square(after - before).sum()
        total[s + 6] = np.square(q[q < 0] / scale[s + 6]).sum()
    return total


def physical(z, transform):
    return z * transform.std[:, None, None, None] + transform.mean[:, None, None, None]


def metrics(x, geo, scale, *, warm):
    """Final 100 frames. No masking within a radius, no repair, no density division for validity."""
    if x.shape != (100, 9, *data.GRID) or not np.isfinite(x).all():
        raise ValueError("Incomplete physical window")
    bad = moment9.nonpositive(x)
    cut = radial.midplane(x, geo, range(1, 35))
    dn = floor.centered(cut.fields[:, 0], cut.weight)
    dv = floor.centered(cut.exb, cut.weight)
    flux = floor.average(dn * dv, cut.weight)
    blocked = (cut.fields[:, :2] <= 0).any(axis=(0, 1, 3))
    out = {
        "flux": [None if fail else float(v) for fail, v in zip(blocked, flux, strict=True)],
        "counts": bad.sum(axis=(0, 2, 3, 4)).tolist(),
        "sse": correction(x, scale).tolist(),
    }
    if warm:
        out["power"] = None
        if not blocked[[4, 11, 25]].any():
            panel = diagnostics.plane(x, geo)
            w = panel["weight"]
            rho = sum(
                MASS[s] * floor.average(panel[k], w) for s, k in (("elc", "ne"), ("ion", "ni"))
            )
            power = {
                k + "_rms": floor.average(floor.centered(panel[k], w) ** 2, w)
                for k in floor.SIGNALS
            }
            for axis, key in ((1, "E_y"), (0, "E_t")):
                power[key] = np.asarray(
                    [
                        0.5 * d * floor.spectrum(panel["velocity"][:, i], axis).sum()
                        for i, d in enumerate(rho)
                    ]
                )
            out["power"] = {
                site: {k: float(power[k][i]) for k in rules.POWER} for i, site in enumerate(SITES)
            }
    return out


def reference_scale():
    if exports.digest(panels.SCALE_FILE) != panels.SCALE_PIN:
        raise ValueError("Changed train32 scales")
    return np.asarray(json.loads(panels.SCALE_FILE.read_bytes())["moment9"]["std"])


def restore(path, entry, identity, markers):
    exports.verify_file(path, entry)
    state = torch.load(path, map_location="cpu", weights_only=True)
    name = entry["model"]
    if name not in MODELS:
        raise ValueError("Unexpected fit")
    j = MODELS.index(name)
    cfg = identity["settings"]
    if (
        json.loads(json.dumps(state["identity"])) != identity
        or identity["revision"] != REVISIONS[int(j > 0)]
        or identity["split"] != exports.PIN
        or tuple(identity["field_order"]) != data.FIELDS
        or (cfg["updates"], cfg["batch"], cfg["horizon"], cfg["seed"], identity["history"])
        != (40 * STRIDES[j], 4, 1, 17, 4)
        or (j and cfg["run"] != name)
        or tuple(cfg["validation_markers"]) != markers
        or state["step"] != entry["step"]
        or state["scheduler"]["last_epoch"] != entry["step"]
    ):
        raise ValueError("Checkpoint contract mismatch")

    def transform(k):
        return stats.Transform(**{a: np.asarray(b) for a, b in identity["transforms"][k].items()})

    scales = stats.Scales(
        identity["panel"],
        tuple(identity["inputs"]),
        *(transform(k) for k in ("fields", "geometry", "controls")),
    )
    model = e5.build("xxl" if j == 2 else "xl")
    if (
        training.contract(
            model, scales, revision=identity["revision"], settings=state["identity"]["settings"]
        )
        != state["identity"]
    ):
        raise ValueError("Rebuilt model identity changed")
    model.load_state_dict(state["model"], strict=True)
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("Nonfinite weights")
    model.endpoint = name, entry["sha256"]
    return model.eval(), inputs.Panel(scales, markers, {})


def launch(mode, rank, world, dest, guard, publish, log):
    if (
        (mode, world) not in (("warm", 1), ("cold", 2))
        or not 0 <= rank < world
        or torch.cuda.device_count() != 1
    ):
        raise ValueError("Unexpected replay role")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = json.loads(Path("grid.json").read_bytes())
    scale = reference_scale()
    runs = []
    for case in exports.cohort("validation"):
        guard()
        run = data.load(Path("inputs"), case)
        inputs.origin(run.frame, run.time_s, run.revision)
        with np.load(Path("inputs") / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
            runs.append((run, dict(g)))
    markers = tuple(run.marker_sha256 for run, _ in runs)
    for key, (name, step) in list(order().items())[rank::world]:
        guard()
        start = time.time()
        entry = manifest["weights"][key]
        if (entry["model"], entry["step"]) != (name, step):
            raise ValueError("Wrong checkpoint order")
        model, panel = restore(
            Path("weights") / (key + ".pt"), entry, manifest["identities"][name], markers
        )
        model.to("cuda")
        rows = []
        for run, geo in runs:
            guard()
            rec = (
                runner.replay(model, panel, run, guard)
                if mode == "warm"
                else e5_replay.cold(model, run, panel, guard)
            )
            n = len(rec["frame"])
            if not rec["failure"] and (
                n != (100 if mode == "warm" else len(run.frame) - 1)
                or not np.array_equal(rec["frame"][-100:], run.frame[-100:])
            ):
                raise ValueError("Clock mismatch")
            # Keep the scored window privately for new diagnostics, not the unscored cold prefix.
            for field in ("standardized", "frame", "time_s", "revision"):
                rec[field] = rec[field][-100:].copy()
            rec.update(generated=n, optimizer_step=step)
            path = dest / key / (run.case.sid + ".npz")
            runner.save(path, rec)
            publish(str(path.relative_to(dest)))
            row = {
                "sid": run.case.sid,
                "marker": run.marker_sha256,
                "generated": n,
                "failure": rec["failure"],
                "sha256": exports.digest(path),
            }
            if not rec["failure"]:
                x = physical(rec["standardized"], panel.scales.fields)
                row.update(metrics(x, geo, scale, warm=mode == "warm"))
                del x
            rows.append(row)
        elapsed = time.time() - start
        fit.write_json(
            dest / key / "scores.json",
            {
                "key": key,
                "model": name,
                "step": step,
                "mode": mode,
                "checkpoint": entry["sha256"],
                "rows": rows,
                "seconds": elapsed,
            },
        )
        publish(key + "/scores.json")
        log(
            mode,
            rank,
            key,
            name,
            step,
            "finished",
            sum(not r["failure"] for r in rows),
            "/16",
            round(elapsed, 2),
            "s",
        )
        del model
