"""Measure the first-update seam perturbation in verified Gkeyll DG diagnostics."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from forecast.data import FIELDS
from freerun.twins import decode
from gyrofluid import inputs, response, seed, start

from . import variant

CPU = "9efa14ba6a48a8dd540b97fc5869df0a47504d7b"
SCALES = np.r_[
    np.full(2, start.N0),
    start.N0 * start.SPEED,
    start.N0 * start.SPEED**2,
    start.N0 * start.SPEED**2,
    start.T0,
]


def diagnostics(path, tag, clock, ny):
    return unpack(lambda name: (path / name).read_bytes(), tag, clock, ny)


def unpack(read, tag, clock, ny):
    channels = []
    for key in (*FIELDS[:-1], "field"):
        h, a = decode(read(f"tcv-{key}_{tag}.gkyl"))
        if (
            a.shape != (36, ny, 16, 8)
            or h.meta["frame"] != tag
            or h.meta["time"] != clock
            or h.meta["Git_commit_hash"][:12] != variant.REV[:12]
            or h.meta["polyOrder"] != 1
            or h.meta["basisType"] != "serendipity"
        ):
            raise ValueError("wrong p1 diagnostics")
        channels.append(a)
    return np.stack(channels) / np.sqrt(8.0) / SCALES[:, None, None, None, None]


def g0(f, initial):
    mean = f[..., 0]
    err = np.sqrt(np.mean((mean.mean(axis=2) - initial.mean(axis=2)) ** 2, axis=(1, 2)))
    if mean.shape == initial.shape:
        err = np.sqrt(np.mean((mean - initial) ** 2, axis=(1, 2, 3)))
    if not np.all(np.isfinite(err)) or err.max() > 5.0e-5:
        raise ValueError("wrong initial state")
    n, m, p, q = np.split(mean[:8], 4)
    if np.min(n) <= 0 or np.min(n * p - m * m) <= 0 or np.min(q) <= 0:
        raise ValueError("nonphysical start")
    return err.max()


def prediction(g, q, ny=24):
    _, _, h, p = q.mean(axis=3).transpose(1, 0, 2, 3)
    excess = 1 - np.cos(0.01 * (2 * np.pi / 3) / ny)
    drift = (2 * (h - p) * g[7] + p * g[10]) / g[0]
    return (
        np.array([-1.0, 1.0])[:, None, None] * excess * start.CS * ny / 0.18426927174562848 * drift
    )


def dipole_rate(f0, f1, dt):
    # Physical slope projection is the independent y mode (index 2); means are index 0.
    delta = (f1[:2, ..., 0] - f0[:2, ..., 0]) / dt
    return 0.5 * (delta[:, :, -1] - delta[:, :, 0])


def agreement(a, b):
    if a.shape != b.shape or min(np.linalg.norm(a), np.linalg.norm(b)) <= 0:
        raise ValueError("no dipole to compare")
    return {
        "cosine": np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)),
        "scale": np.sum(a * b) / np.sum(a * a),
        "relative_l2": np.linalg.norm(a - b) / np.linalg.norm(a),
        "predicted_rms_s": np.sqrt(np.mean(a * a)),
        "observed_rms_s": np.sqrt(np.mean(b * b)),
    }


def cpu(root, job, out):
    inputs.guard(root, job, out)
    _, proof, folder = response.checked(job, (CPU,))
    if proof["exit"] != 0:
        raise ValueError("unsuccessful first-step control")
    rows, contrast = [], []
    for sid in start.PILOT:
        geo, q = start.case_input(root, sid)
        initial = start.denormalize(q, np.zeros(start.GRID)) / SCALES[:, None, None, None]
        rates = {}
        starts = []
        times = []
        for arm in ("base", "seam"):
            path = folder / (sid + "-" + arm)
            meta = json.loads((path / "receipt.json").read_bytes())
            text = (path / "pilot.log").read_text()
            logs = re.findall(r"^COLD_END 1 (\S+) 1$", text, re.MULTILINE)
            setup = re.findall(
                r"^COLD (\S+) 0 36 24 16 12 8 (\S+) (\S+) (\S+) (\S+) (\S+)$", text, re.MULTILINE
            )
            if (
                meta["status"]
                or len(logs) != 1
                or len(meta["files"]) != 18
                or len(setup) != 1
                or setup[0][0] != arm
                or float(setup[0][1]) != (-0.6 if sid == "00194" else 0.6)
                or float(setup[0][2]) != 1e6
                or float(setup[0][5]) != 0.003
            ):
                raise ValueError("wrong run")
            dt = float(logs[0])
            if not 0 < dt < 1.0e-7:
                raise ValueError("bad native step")
            f0 = diagnostics(path, 0, 0.0, 24)
            err = g0(f0, initial)
            f1 = diagnostics(path, 10001, dt, 24)
            rates[arm] = dipole_rate(f0, f1, dt)
            starts.append(f0)
            times.append(dt)
            for i, tag in [(0, "ne"), (1, "ni"), (8, "phi")]:
                for j, name in [(0, "mean"), (2, "slope")]:
                    a, b = f0[i, ..., j], f1[i, ..., j]
                    info = {
                        "run": sid,
                        "arm": arm,
                        "dt_ns": dt * 1.0e9,
                        "field": tag,
                        "component": name,
                        "max_initial_err": err,
                        "initial_rms": seed.location(a)["rms"],
                        "change_rms": seed.location(b - a)["rms"],
                    }
                    rows.append(info | seed.location(b))
        initial_gap = np.max(abs(starts[0] - starts[1]))
        if initial_gap > 5e-5:
            raise ValueError("unequal kinetic initialization")
        analytic = prediction(geo, q)
        for tag, i in (("ne", 0), ("ni", 1)):
            data = [
                r
                for r in rows
                if r["run"] == sid and r["field"] == tag and r["component"] == "mean"
            ]
            a, b = data
            contrast.append(
                {
                    "run": sid,
                    "field": tag,
                    "initial_gap": initial_gap,
                    "step_ratio": times[0] / times[1],
                    "reduction": a["rms"] / b["rms"] if b["rms"] else None,
                    "base_share": a["seam"],
                    "supported": int(a["seam"] > 0.5 and a["rms"] > 10 * b["rms"]),
                    **agreement(analytic[i], rates["base"][i] - rates["seam"][i]),
                }
            )
    response.output(out, {"first": rows, "dipole": contrast})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "job", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    cpu(args.root, args.job, args.out)
