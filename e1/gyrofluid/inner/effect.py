"""Secondary: match actual post-intervention V frames to a still-unmodified control."""

import csv
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.inner import audit, run
from gyrofluid.ladder.cases import MODES
from gyrofluid.spatial.score import modal, mode, require


def rows(folder, kind):
    with (folder / (kind + ".csv")).open() as f:
        return list(csv.DictReader(f))


def compare(a, b):
    # Cell mean arrays [x,y,z]. Subtract the binormal mean, not the global mean.
    u, v = (x - x.mean(axis=1, keepdims=True) for x in (a, b))
    p, q = (np.sqrt(np.mean(w * w)) for w in (u, v))
    if min(p, q) < 1e-13:
        return None, None
    return p / q, np.vdot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))


def measure(folder, job, dest):
    inputs.guard(folder, job, dest, Path(__file__).parent)
    _, _, base = response.checked(job, {audit.REV})
    activity = rows(folder, "intervention")
    tables = {"effect": [], "prefix": []}
    for sid, arm, tag in run.STARTS:

        def select(kind, method, run_id=sid, start=arm):
            return [
                r
                for r in rows(folder, kind)
                if r["run"] == run_id
                and r["arm"] == start
                and r["scheme"] == method
                and int(r["sub"]) == 1000
            ]

        common = {
            (r["run"], r["arm"], int(r["frame"])): int(r["ok"]) for r in rows(folder, "controls")
        }
        k = MODES[sid]
        first = {}
        data = {}
        signals = {}
        for method in ("V", "G"):
            (record,) = [
                r
                for r in activity
                if r["run"] == sid
                and r["arm"] == arm
                and r["scheme"] == method
                and int(r["sub"]) == 1000
            ]
            first[method] = int(record["first"]) if record["first"] else None
            den = base / run.name((sid, arm, tag, method, 1000)) / "density.f64"
            a = np.fromfile(den, "<f8").reshape(-1, 36, 16, 24).swapaxes(2, 3)
            metrics = select("density", method)
            data[method] = {
                i + tag: (m, x) for i, (m, x) in enumerate(zip(metrics, a, strict=True))
            }
            signals[method] = {
                int(float(x["step"])): x for x in select("modes", method) if int(float(x["k"])) == k
            }
        if first["V"] is None:
            continue
        for frame in sorted(set(data["V"]) & set(data["G"])):
            v, a = data["V"][frame]
            g, b = data["G"][frame]
            if (
                (frame - tag) * 1000 <= first["V"]
                or not int(v["physical"])
                or not common.get((sid, arm, frame))
            ):
                continue
            require(
                v["time_us"] == g["time_us"] and float(v["ref_rms"]) == float(g["ref_rms"]), "clock"
            )
            f, cos = compare(a, b)
            z = modal(mode(a, k), mode(b, k))
            ok = min(float(v["amp"]), float(g["amp"])) >= 1.0e-13
            tables["effect"].append(
                {
                    "run": sid,
                    "arm": arm,
                    "frame": frame,
                    "time_us": v["time_us"],
                    "g_screen": g["physical"],
                    "v_rms": v["rms"],
                    "g_rms": g["rms"],
                    "kinetic_rms": v["ref_rms"],
                    "rms_ratio": f,
                    "cosine": cos,
                    "k": k,
                    "amp_ratio": z["amplitude_ratio"] if ok else None,
                    "mode_cosine": z["cosine"] if ok else None,
                }
            )
        for it in sorted(set(signals["V"]) & set(signals["G"])):
            if it <= first["V"] or first["G"] is not None and it > first["G"]:
                continue
            v, g = (signals[m][it] for m in ("V", "G"))
            require(v["time_us"] == g["time_us"], "unmatched prefix")
            a, b = float(v["ne"]), float(g["ne"])
            tables["prefix"].append(
                {
                    "run": sid,
                    "arm": arm,
                    "k": k,
                    "step": it,
                    "time_us": v["time_us"],
                    "v_amp": a,
                    "g_amp": b,
                    "ratio": a / b if min(a, b) >= 1.0e-13 else None,
                }
            )
    response.output(dest, {k: rows for k, rows in tables.items() if rows})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
