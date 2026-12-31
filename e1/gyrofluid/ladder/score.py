"""Receipt-bound matched reductions of autonomous 3D hierarchy trajectories."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from e0 import physics

from forecast import data, exports, moment13
from freerun import radial
from gyrofluid import inputs, onset, response, start
from gyrofluid.ladder import cases, run

# Aggregate hash of sorted program and command digests, independently of inputs.
PANELS = {
    "fab602735f21792a282945e71efda3345cea9740": (
        "ce8dc1bff7dbab3c56c262c31217d5a85371205b86ca46613cc4cc4473ec9bba",
        cases.ORDERS,
    ),
    "534f2b579163c93835547d9dd7941af87a9986f8": (
        "9524bf756a98b6db42c9f54e163ae24c5bfc0f002617368401bc4707a12ba486",
        (9, 12),
    ),
}
PROGRAM = (
    "four.cpp",
    "four.hpp",
    "ladder/check.cpp",
    "ladder/evolve.cpp",
    "ladder/system.hpp",
    "ladder/basis.hpp",
    "ladder/run.py",
    "ladder/cases.py",
    "start.py",
)
CELLS = int(np.prod(start.GRID))
P0 = physics.EV * start.T0 * start.N0


def require(ok, message):
    if not ok:
        raise ValueError(message)


def archive(root, job):
    plan, proof, dest = response.checked(job, set(PANELS))
    pin, orders = PANELS[plan["revision"]]
    expected = {
        "input/jobs.json",
        *(
            f"input/{sid}_{label}.bin"
            for sid in cases.MODES
            for label in ("cold", "growth", "early")
        ),
    }
    files = plan["files"]
    recipe = {"e1/gyrofluid/" + path for path in PROGRAM}
    require(set(files) == recipe | expected | {"run.sh"}, "changed input roster")
    signature = "".join(files[k] for k in sorted(recipe | {"run.sh"}))
    require(hashlib.sha256(signature.encode()).hexdigest() == pin, "changed hierarchy program")
    blobs = cases.prepare(root, orders=orders)
    require(set(blobs) == expected, "missing origin")
    for key, raw in blobs.items():
        require(files[key] == hashlib.sha256(raw).hexdigest(), "input digest mismatch")
    jobs = run.roster(json.loads(blobs["input/jobs.json"]), orders=orders)
    require({p.name for p in dest.iterdir()} == {run.key(j) for j in jobs}, "incomplete roster")
    require(
        proof["exit"] in (0, 1) and int((dest.parent / "status").read_text()) == proof["exit"],
        "worker status",
    )
    return files, dest, jobs, proof["exit"], orders


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def ratio(a, b):
    return float(a / b) if b else None


def center(x):
    f = x - x[..., :1, :]
    return f - f.mean(axis=-2, keepdims=True)


def nspec(ne):
    p = onset.power(ne[None] / start.N0)[0]
    return p.mean(axis=(0, 2))


def flux(f, geom):
    plane = radial.midplane(f[None, :9], geom, [12])
    n = plane.fields[0, 0, 0]
    v = plane.exb[0, 0]
    w = plane.weight[0]
    return float(np.sum(w * (n - w @ n) * (v - w @ v)))


def heat(f):
    """Central third moments from raw diagnostics, in W/m² along a field line."""
    n, m, r, p = np.split(f[:8], 4)
    u = m / n
    scale = 0.5 * np.array([physics.MASS["elc"], physics.MASS["ion"]])[:, None, None, None]
    return np.stack(
        (scale * (f[9::2] - 3 * u * r + 2 * u**3 * n), scale * (f[10::2] - u * p)), axis=1
    ).reshape(4, *start.GRID)


def errors(x, truth, initial):
    # Compare each channel at its own physical scale. Persistence uses measured phi.
    names = data.FIELDS
    if len(x) == 13:
        names = names + moment13.M3 + ("qpar_e", "qperp_e", "qpar_i", "qperp_i")
        x, truth, initial = [np.concatenate((f, heat(f))) for f in (x, truth, initial)]
    for name, y, t, z in zip(names, x, truth[: len(x)], initial[: len(x)], strict=True):
        a, b, c = map(center, (y, t, z))
        yield {
            "field": name,
            "relative_l2": ratio(rms(y - t), rms(t)),
            "fluct_l2": ratio(rms(a - b), rms(b)),
            "fluct_amplitude_ratio": ratio(rms(a), rms(b)),
            "fluct_cosine": ratio(np.mean(a * b), rms(a) * rms(b)),
            "fluct_vs_persistence": ratio(rms(a - b), rms(c - b)),
        }


def gram(q):
    """Independent raw-matrix check. n,u,H,P plus M30,M11 and optional quartic terms."""
    n, m, H, P, A, B = q[:6]
    t2 = 2 * (H - P)
    if len(q) == 6:
        u = m / n
        t = t2 / n - u * u
        a = n * (u**4 + 6 * u * u * t + 3 * t * t) + 4 * u * (A - n * u * (u * u + 3 * t))
        b = P * (u * u + t) + 2 * u * (B - u * P)
        c = 2 * P**2 / n
    else:
        a, b, c = q[6:9]
    # PSD of Gram(1,v,v^2,w) and w-weighted Gram(1,v).
    mat = np.array([[n, m, t2, P], [m, t2, A, B], [t2, A, a, b], [P, B, b, c]])
    eig = np.linalg.eigvalsh(np.moveaxis(mat, (0, 1), (-2, -1)))[..., 0]
    return int(np.count_nonzero((eig < 0) | (P * b < B**2)))


def unpack(flat, order):
    require(flat.size == (2 * order + 1) * CELLS and np.isfinite(flat).all(), "invalid output")
    q = flat[:-CELLS].reshape(2, 36, 16, 24, order).transpose(0, 4, 1, 3, 2)
    phi = flat[-CELLS:].reshape(36, 16, 24).transpose(0, 2, 1)
    f = start.denormalize(q[:, :4], phi)
    if order >= 6:
        m3 = q[:, 4:6].copy() * start.N0 * start.SPEED[:, None, None, None, None] ** 3
        m3[:, 1] *= 2
        f = np.concatenate([f, m3.reshape(4, *start.GRID)])
    return f, q


def confirm_origin(q, chart, initial):
    raw = cases.packet(chart, initial)
    src = (
        np.frombuffer(raw, "<f8", offset=chart.size * 8)
        .reshape(2, 36, 16, 24, 6)
        .transpose(0, 4, 1, 3, 2)
    )
    width = min(q.shape[1], 6)
    np.testing.assert_array_equal(q[:, :width], src[:, :width])
    if q.shape[1] < 9:
        return
    n, m, H, P, A, B = np.moveaxis(src, 1, 0)
    u = m / n
    t = 2 * (H - P) / n - u**2
    h = P / n
    a = A / n - u**3 - 3 * u * t
    b = B / n - u * h
    predicted = [
        u**4 + 6 * u * u * t + 3 * t * t + 4 * u * a,
        (u * u + t) * h + 2 * u * b,
        2 * h * h,
    ]
    if q.shape[1] == 12:
        predicted.extend(
            [
                u**5 + 10 * u**3 * t + 15 * u * t * t + 10 * (u * u + t) * a,
                h * (u**3 + 3 * u * t + a) + 3 * (u * u + t) * b,
                2 * u * h * h + 4 * h * b,
            ]
        )
    np.testing.assert_allclose(
        q[:, 6:], n[:, None] * np.stack(predicted, axis=1), rtol=3e-13, atol=2e-13
    )


def receipt(folder, job, files):
    info = json.loads((folder / "receipt.json").read_bytes())
    require(
        info["request"] == job and info["input"] == files["input/" + job[0] + ".bin"], "job changed"
    )
    require(
        info["exit"] in (0, 3, 4)
        and info["elapsed_s"] > 0
        and re.fullmatch("[a-f0-9]{64}", info["binary"]),
        "execution error",
    )
    expected = {"trace.csv", "fields.f64", "run.log"}
    if info["exit"] == 3:
        expected.add("failure.f64")
    require(
        set(info["outputs"]) == expected
        and {p.name for p in folder.iterdir()} == expected | {"receipt.json"},
        "missing output",
    )
    for k, h in info["outputs"].items():
        require(exports.digest(folder / k) == h, "output digest mismatch")
    _, order, sub, frames, dt = job
    log = (folder / "run.log").read_text()
    stop = None
    table = response.load(folder / "trace.csv")
    if info["exit"] == 0:
        require(
            log.endswith(f"complete {frames * sub} steps\n") and len(table) == frames + 1,
            "truncated completion",
        )
    elif info["exit"] == 3:
        match = re.search(r"STOP step=(\d+) stage=(\d) species=(\d) xyz=(\d+),(\d+),(\d+) ", log)
        require(match is not None, "missing failure record")
        stop, stage, s, x, y, z = map(int, match.groups())
        require(
            0 <= stop <= frames * sub
            and stage in range(4)
            and s in (0, 1)
            and 0 <= x < 36
            and 0 <= y < 24
            and 0 <= z < 16,
            "bad stop",
        )
        require((len(table) - 1) * sub <= stop <= len(table) * sub, "failure clock")
        data0 = np.fromfile(folder / "failure.f64", "<f8").reshape(-1, 2, 36, 16, 24, order)
        require(len(data0) == 1 + int(stage in (2, 3)), "unexpected failed stage count")
        n, m, h, p = data0[-1, s, x, z, y, :4]
        require(
            not (
                n > 0
                and p > 0
                and 2 * n * (h - p) > m**2
                and np.isfinite(data0[-1, s, x, z, y]).all()
            ),
            "failed cell was positive",
        )
    else:
        require(
            len(table) == 1
            and order >= 9
            and (table[0]["bad_gram_e"] + table[0]["bad_gram_i"] > 0),
            "wrong rejected lift",
        )
    np.testing.assert_array_equal(table["frame"], np.arange(len(table)))
    np.testing.assert_array_equal(table["step"], table["frame"] * sub)
    np.testing.assert_allclose(table["elapsed_us"], table["frame"] * dt * 1e6, rtol=2.0e-15)
    require(np.all(table["min_n"] > 0) and np.all(table["min_T"] > 0), "invalid positive prefix")
    if "delta_energy" in table.dtype.names:
        np.testing.assert_allclose(
            table["delta_energy"] - table["injected"] + table["lost"] - table["charge_work"],
            table["energy"],
            rtol=1.0e-8,
            atol=1.0e-13,
        )
        for tag in ("e", "i"):
            require(
                np.all(
                    np.abs(table["signed_exchange_" + tag])
                    <= table["abs_exchange_" + tag] + 1.0e-13
                ),
                "invalid exchange record",
            )
    return info, table, stop


def reduce_case(folder, job, files, archive_data, tables, ends):
    name, order, sub, _, _ = job
    sid, label = name.split("_")
    chart, clock, state, geometry = archive_data
    src = cases.origin(sid, label)
    initial = state(src)
    key = {"run": sid, "test": label, "moments": order, "steps": sub}
    info, table, stop = receipt(folder, job, files)
    raw = np.fromfile(folder / "fields.f64", "<f8").reshape(len(table), -1)
    values = []
    k = cases.MODES[sid]
    for i, rec in enumerate(table):
        x, q = unpack(raw[i], order)
        if not i:
            confirm_origin(q, chart, initial)
        ref = state(src + i)
        require(
            not cases.check(ref)["bad_cells"] and not cases.check(x)["bad_cells"], "invalid sample"
        )
        n, m, H, P = np.moveaxis(q[:, :4], 1, 0)
        temp = np.minimum(P / n, 2 * (H - P) / n - (m / n) ** 2)
        np.testing.assert_allclose(
            (n.min(), temp.min()), (rec["min_n"], rec["min_T"]), rtol=1.0e-10, atol=1.0e-14
        )
        if order >= 6:
            require(
                [gram(v) for v in q] == [rec["bad_gram_e"], rec["bad_gram_i"]],
                "moment matrix mismatch",
            )
        pair = key | {"frame": src + i}
        p, t = nspec(x[0]), nspec(ref[0])
        values.append(
            pair
            | {
                "model_us": float(clock[1][src] * 1.0e6 + rec["elapsed_us"]),
                "ref_us": float(clock[1][src + i] * 1.0e6),
                "ne": np.sqrt(p.sum()),
                "ref_ne": np.sqrt(t.sum()),
                "k": k,
                "amplitude": np.sqrt(p[k - 1]),
                "ref_amplitude": np.sqrt(t[k - 1]),
                "peak": int(p.argmax() + 1) if p.sum() else None,
                "ref_peak": int(t.argmax() + 1) if t.sum() else None,
                "gamma": flux(x, geometry),
                "ref_gamma": flux(ref, geometry),
                **{name: rec[name] for name in table.dtype.names[3:]},
                "gram_source": {4: "unavailable", 6: "implied", 9: "evolved", 12: "evolved"}[order],
            }
        )
        tables["errors"].extend(pair | row for row in errors(x, ref, initial))
        tables["modes"].extend(
            pair | {"k": j + 1, "power": a, "ref_power": b}
            for j, (a, b) in enumerate(zip(p, t, strict=True))
        )
    tables["samples"].extend(values)
    ok = info["exit"] == 0
    failed_gram = bool(np.any(table["bad_gram_e"] + table["bad_gram_i"]))
    valid = ok and not failed_gram
    if valid:
        ends[sid, label, order, sub] = x

    def hit(threshold):
        if label == "cold":
            return next((r["model_us"] for r in values[1:] if r["ne"] > threshold), None)
        return None

    a, b = values[0], values[-1]
    gain = ratio(b["amplitude"], a["amplitude"]) if ok and label != "cold" else None
    truth = ratio(b["ref_amplitude"], a["ref_amplitude"]) if ok and label != "cold" else None
    heat = table[["heat_e", "heat_i"]]
    status = {0: "complete", 3: "stop", 4: "lift"}[info["exit"]]
    count = table["bad_gram_e"] + table["bad_gram_i"]
    tables["runs"].append(
        key
        | {
            "status": status,
            "sample_screen": ("implied_fourth" if order == 6 else "gram")
            if failed_gram
            else ("pass" if ok else "stopped"),
            "stop_step": stop,
            "samples": len(table),
            "elapsed_s": info["elapsed_s"],
            "first_1em4": hit(1e-4),
            "first_1pct": hit(0.01),
            "max_gram": int(count.max()) if order > 4 else None,
            "min_n": table["min_n"].min(),
            "min_T": table["min_T"].min(),
            "particle_error": max(abs(table["number_e"]).max(), abs(table["number_i"]).max()),
            "energy_error": abs(table["energy"]).max(),
            "exchange": b["abs_exchange_e"] + b["abs_exchange_i"],
            "heat_e_MW": ratio(heat["heat_e"][-1] * P0, b["model_us"] - a["model_us"]),
            "heat_i_MW": ratio(heat["heat_i"][-1] * P0, b["model_us"] - a["model_us"]),
            "k": k,
            "gain": gain,
            "ref_gain": truth,
            "abs_log_error": abs(np.log(gain / truth)) if gain and truth else None,
        }
    )
    return info["binary"], ok


def reduce(root, job, dest):
    inputs.guard(root, job, dest, Path(__file__).parent)
    files, folder, jobs, status, orders = archive(root, job)
    tables = {k: [] for k in ("admission", "runs", "samples", "errors", "modes", "refine")}
    binaries = set()
    all_ok = True
    for sid in cases.MODES:
        data0 = cases.verify(root, sid)
        _, clock, state, _ = data0
        ends = {}
        for label in cases.ORIGINS:
            frame = cases.origin(sid, label)
            row = cases.check(state(frame))
            tables["admission"].append(
                {
                    "run": sid,
                    "test": label,
                    "origin": frame,
                    "us": clock[1][frame] * 1.0e6,
                    "admitted": int(not row["bad_cells"]),
                    **row,
                }
            )
        for case in jobs:
            if not case[0].startswith(sid + "_"):
                continue
            inputs.guard(job, folder, dest)
            exe, ok = reduce_case(folder / run.key(case), case, files, data0, tables, ends)
            binaries.add(exe)
            all_ok &= ok
        for label in cases.ORIGINS:
            for k in orders:
                for sub in cases.STEPS:
                    if label == "late":
                        row = dict.fromkeys(tables["runs"][0])
                        row.update(
                            run=sid,
                            test=label,
                            moments=k,
                            steps=sub,
                            status="rejected",
                            sample_screen="origin",
                            samples=0,
                        )
                        tables["runs"].append(row)
                coarse, fine = [ends.get((sid, label, k, sub)) for sub in cases.STEPS]
                if coarse is None or fine is None:
                    continue
                for name, x, y in zip(data.FIELDS + moment13.M3, coarse, fine, strict=False):
                    tables["refine"].append(
                        {
                            "run": sid,
                            "test": label,
                            "moments": k,
                            "field": name,
                            "relative_l2": ratio(rms(x - y), rms(y)),
                            "fluct_l2": ratio(rms(center(x) - center(y)), rms(center(y))),
                        }
                    )
    require(
        len(binaries) == 1
        and int(not all_ok) == status
        and len(tables["runs"]) == 16 * len(orders),
        "bad terminal status or roster",
    )
    for key in ("runs", "samples", "errors", "modes", "refine"):
        tables[key].sort(
            key=lambda row: (row["run"], row["test"], row["moments"], row.get("steps", 0))
        )
    response.output(dest, {k: v for k, v in tables.items() if v})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "job", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    reduce(args.root, args.job, args.out)
