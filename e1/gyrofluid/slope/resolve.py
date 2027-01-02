"""Post hoc: separate radial trace structure from the projected field connection."""

import csv
import hashlib
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response, start
from gyrofluid.flux import origin, pair
from gyrofluid.flux.score import norm_error, rms
from gyrofluid.geometric import chart
from gyrofluid.inner import audit
from gyrofluid.limiter.panel import initial
from gyrofluid.node import waves
from gyrofluid.slope import connection, effects, ledger, reduce, run, score
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import ratio, require

R = np.sqrt(3)
PARTS = {"common_y": (0, 0), "opposite_xy": (1, 1)}
GROUPS = {
    "mean_y": (25, 49),
    "drive_y": (24, 48),
    "drive_x_volume": (0,),
    "drive_x01": (8,),
    "drive_x12": (16,),
    "parallel": (35, 43),
    "penalty_x": (13, 21),
    "penalty_y": (29,),
    "penalty_z": (45,),
    "transfer": (58,),
}


def traces(a, b):
    lo = a - R * b
    hi = a + R * b
    return {
        "x0_left": lo[0],
        "x0_right": hi[0],
        "x1_left": lo[1],
        "x1_right": hi[1],
        "facing_average": (hi[0] + lo[1]) / 2,
        "facing_jump": lo[1] - hi[0],
        "far_average": (lo[0] + hi[1]) / 2,
    }


def radial(tag, u, k):
    """Use both traces at the common face, not their average as one observation."""
    for key, i, j, ch in [("even", 0, 1, 1), ("odd", 2, 4, 0)]:
        a, b = u[..., i], u[..., j]
        v = traces(a, b)
        ref = traces(k[..., i], k[..., j])
        first = pair.split(a)[ch]
        second = pair.split(b)[1 - ch]
        c, h, angle = waves.alignment(first, second)
        near = v["x0_right"], v["x1_left"]
        far = v["x0_left"], v["x1_right"]
        np.testing.assert_allclose(
            np.linalg.norm(near) ** 2 + np.linalg.norm(far) ** 2,
            2 * (np.linalg.norm(a) ** 2 + 3 * np.linalg.norm(b) ** 2),
            rtol=1.0e-13,
            atol=1.0e-25,
        )
        stats = tag | {
            "parity": key,
            "center_rms": rms(first),
            "radial_rms": rms(second),
            "radial_ratio": ratio(R * rms(second), rms(first)),
            "radial_cos": c,
            "radial_coherence": h,
            "radial_deg": angle,
            "facing_fraction": ratio(
                np.linalg.norm(near) ** 2, np.linalg.norm(near) ** 2 + np.linalg.norm(far) ** 2
            ),
            "facing_cos": waves.alignment(*near)[0],
            "facing_phase": waves.alignment(*near)[2],
            "near_rms": rms(np.stack(near)),
            "far_rms": rms(np.stack(far)),
            "near_rel": norm_error(np.stack(near), np.stack([ref["x0_right"], ref["x1_left"]])),
        }
        yield "radial", stats
        for label, y in v.items():
            z = ref[label]
            c, h, angle = waves.alignment(y, z)
            yield (
                "faces",
                tag
                | {
                    "parity": key,
                    "trace": label,
                    "rms": rms(y),
                    "ref_rms": rms(z),
                    "rel": norm_error(y, z),
                    "cosine": c,
                    "coherence": h,
                    "phase_deg": angle,
                },
            )


def resolve(tag, bins, seed, final, reference):
    """Project integrated fluid terms onto the two slope components separately."""
    history = pair.split(effects.pieces(bins[1:].sum(0)))
    start, end, target = map(pair.split, (seed, final, reference))
    used = [i for v in GROUPS.values() for i in v]
    require(len(used) == len(set(used)), "overlap")
    groups = GROUPS | {"rest": tuple(sorted(set(range(59)) - set(used))), "total": (59,)}
    for part, (i, j) in PARTS.items():
        k = target[i, :, j]
        n = end[i, :, j]
        s = start[i, :, j]
        delta = k - s
        yield (
            "channels",
            tag
            | {
                "part": part,
                "gain": score.amp(n, s),
                "ref_gain": score.amp(k, s),
                "cosine": waves.alignment(n, k)[0],
                "persistence": waves.alignment(s, k)[0],
                "relative": norm_error(n, k),
                "relative_amplitude": ratio(rms(n), rms(k)),
                "ref_z0": ratio(abs(k[0]) ** 2, np.linalg.norm(k) ** 2),
                "error_z0": ratio(abs(k[0] - n[0]) ** 2, np.linalg.norm(k - n) ** 2),
                "full_error_z0": ratio(
                    np.linalg.norm((end - target)[:, 0]) ** 2, np.linalg.norm(end - target) ** 2
                ),
            },
        )
        for name, ids in groups.items():
            v = history[i, :, j][:, ids].sum(-1)
            p = effects.projection(delta, v)
            q = effects.projection(n, v)
            yield (
                "projected",
                tag
                | {
                    "part": part,
                    "process": name,
                    "size": ratio(rms(v), rms(delta)),
                    "increment_re": p.real,
                    "increment_im": p.imag,
                    "final_re": q.real,
                    "final_im": q.imag,
                },
            )


def flow(geo, phi):
    v = (
        np.cross(geo[:2, :, None, :, 3:6], origin.gradient(phi[:2]))[..., 1]
        / geo[:2, :, None, :, 0]
    )
    return v.mean(2)


def action(v, density):
    a = density @ cases._basis() * v
    rate = ledger.symbol(
        (a[..., ledger.LOW] + a[..., ledger.LOW + 2]) / 2,
        (a[..., ledger.LOW + 2] - a[..., ledger.LOW]) / 2,
    )
    return pair.split(score.modal(rate)) * start.CS * 1e-6


def replacements(tag, model, native, v, w):
    target = action(w, native)
    for source, speed in [("model", v), ("native", w)]:
        parts = {}
        for key, ids in [
            ("none", ()),
            ("constant", (0,)),
            ("x", (1,)),
            ("even", (0, 1, 3, 5)),
            ("odd", (2, 4, 6, 7)),
            ("all", tuple(range(8))),
        ]:
            h = model.copy()
            h[..., ids] = native[..., ids]
            parts[key] = action(speed, h)
            for name, (i, j) in PARTS.items():
                a = parts[key][i, :, j]
                b = target[i, :, j]
                c, coh, deg = waves.alignment(a, b)
                yield tag | {
                    "part": name,
                    "velocity": source,
                    "replace": key,
                    "rms_us": rms(a),
                    "ref_rms_us": rms(b),
                    "rel": norm_error(a, b),
                    "cosine": c,
                    "coherence": coh,
                    "phase_deg": deg,
                }
        np.testing.assert_allclose(
            parts["even"] + parts["odd"], parts["none"] + parts["all"], atol=1.0e-13, rtol=1.0e-12
        )


def measure(root, job, source, dest):
    inputs.guard(root, job, source, dest, Path(__file__).parent)
    plan, _, out = response.checked(job, {reduce.REV})
    files = plan["files"]
    program = "".join(
        v for k, v in sorted(files.items()) if not k.startswith(("input/", "geometry/"))
    )
    require(hashlib.sha256(program.encode()).hexdigest() == reduce.PIN, "wrong solver")
    g, snaps = cases.load(root, "00194", 24)
    raw = cases.packet(g, initial(snaps[4][1], "radial"))
    require(
        hashlib.sha256(raw).hexdigest() == files[str(run.paths(run.STARTS[0])[0])],
        "original packet",
    )
    seed = np.frombuffer(raw, "<f8", offset=36 * 16 * 20 * 8).reshape(2, 36, 16, 24, 8, 6)[
        0, :2, ..., 0
    ]
    geo = chart.nodal(g)
    with (source / "scores.csv").open() as f:
        paired = {(r["scheme"], int(r["sub"])) for r in csv.DictReader(f) if r["paired"] == "1"}
    require(paired == {r[3:] for r in run.PANEL}, "complete eligible post hoc panel required")
    tables = {
        key: []
        for key in ("radial", "faces", "mapping", "seams", "channels", "projected", "replacements")
    }
    for frame in (4, 5):
        packet = snaps[frame][1]
        n, ion, phi = packet[[0, 1, 8]].swapaxes(2, 3) @ cases._basis()
        truth = ledger.harmonic(packet[0, :2].swapaxes(1, 2))
        tag = {"frame": frame, "scheme": "kinetic", "sub": 0}
        for table, row in radial(tag, truth, truth):
            tables[table].append(row)
        for table, row in connection.evaluate(frame, chart.polarization(g), geo, n, ion, phi):
            tables[table].append(row)
        if frame == 4:
            start_mode = truth[..., [2, 4, 6, 7]]
            seed_mode = ledger.harmonic(seed @ cases._basis().T / 8)
            np.testing.assert_allclose(seed_mode, truth, rtol=0.0, atol=1.0e-14)
            continue
        for req in run.PANEL:
            arm, sub = req[3:]
            tag = {"frame": frame, "scheme": arm, "sub": sub}
            folder = out / run.name(req)
            inputs.guard(folder)
            state = np.fromfile(folder / "final.f64", "<f8").reshape(audit.SHAPE)[0, :2, ..., 0]
            trial = ledger.harmonic(state @ cases._basis().T / 8)
            for table, row in radial(tag, trial, truth):
                tables[table].append(row)
            bins, _ = ledger.load(folder, arm, sub, sub, 0)
            for table, row in resolve(
                tag, bins, start_mode, trial[..., [2, 4, 6, 7]], truth[..., [2, 4, 6, 7]]
            ):
                tables[table].append(row)
            if arm == "N":
                pot = np.fromfile(folder / "potential.f64", "<f8").reshape(36, 16, 24, 8)
                tables["replacements"].extend(
                    replacements(tag, trial, truth, flow(geo, pot), flow(geo, phi))
                )
    response.output(dest, tables)


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
