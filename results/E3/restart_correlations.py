"""E3-2b: compare matched Gkeyll continuations, separately from memory of the origin."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from forecast.data import FIELDS, GRID
from forecast.exports import digest, verify_file
from freerun import twins

HERE = Path(__file__).parent
OUTPUT = HERE / "restart-correlations.csv"
# This snapshot includes only the five independently audited first-wave trajectories.
PANEL = {"low": tuple(twins.BRANCHES), "high": ("d0",)}
N = twins.LEADS + 1


def load_json(path):
    return json.loads(path.read_bytes())


def cells(dg):
    if dg.shape != (len(FIELDS), *GRID, 8) or dg.dtype != np.float64 or not np.isfinite(dg).all():
        raise ValueError("Invalid DG frame")
    return dg[..., 0] / np.sqrt(8)


def reference(folder, state):
    receipt = load_json(folder / "verified.json")
    for key in ("state.json", "archive.npz"):
        verify_file(folder / key, receipt[key])
    meta = load_json(folder / "state.json")
    if (
        meta["job"] != state
        or meta["solver"] != twins.REVISION
        or meta["sid"] != {"low": "00045", "high": "00225"}[state]
    ):
        raise ValueError("Wrong Gkeyll state or solver")
    times = twins.clocks(meta["sid"], meta["row"])
    with np.load(folder / "archive.npz", allow_pickle=False) as rec:
        if not np.array_equal(rec["time_s"], times):
            raise ValueError("Archive clock mismatch")
        archive = np.stack([cells(frame) for frame in rec["dg"]])
    if len(archive) != N:
        raise ValueError("Incomplete archive")
    return meta, times, receipt["archive.npz"]["sha256"], archive


def restart(folder, branch, meta, times, archive_sha):
    job = meta["job"] + "-" + branch
    receipt = load_json(folder / "results.json")
    marker = load_json(folder / "complete.json")
    if (
        receipt["status"] != "complete"
        or receipt["sha256"] != digest(folder / "complete.json")
        or marker["status"] != "complete"
        or marker["job"] != job
        or marker["frames"] != N
    ):
        raise ValueError("Need an audited, complete branch")

    def checked(key):
        obj = marker["files"][key]
        path = folder / key
        verify_file(path, {"bytes": obj["size"], "sha256": obj["sha256"]})
        return path

    run = load_json(checked("runtime.json"))
    if run["job"] != job or run["inputs"]["archive.npz"] != archive_sha or run["deck"] != meta["deck"]:
        raise ValueError("Restart inputs do not match archive")
    for species in ("elc", "ion"):
        source = "d0" if branch == "d1" else branch
        given = run["inputs"][f"{source}_{species}.bin"]
        checkpoint = meta["info"][species]
        copies = checkpoint["copies"]
        if (
            copies["d0"] != copies["d1"]
            or copies["d0"]["sha256"] != meta["members"][checkpoint["key"]]["sha256"]
            or given != copies[branch]["sha256"]
        ):
            raise ValueError("Wrong kinetic checkpoint")
    frames = []
    for i, t in enumerate(times):
        with np.load(checked(f"{branch}/{i:02}.npz"), allow_pickle=False) as rec:
            info = json.loads(str(rec["info"]))
            if (
                str(rec["sid"]) != meta["sid"]
                or str(rec["branch"]) != branch
                or info["lead"] != i
                or info["frame"] != meta["row"]["origin"] + i
                or info["time_s"] != t
            ):
                raise ValueError("Unmatched restart clock or identity")
            frames.append(cells(rec["dg"]))
    return run, np.stack(frames)


def unit_fluctuations(frames):
    """Normalize each (time, field) after removing its own y mean at every x,z."""
    if frames.ndim != 5 or not np.isfinite(frames).all():
        raise ValueError("Expected finite [time,field,x,y,z] data")
    centered = frames - frames.mean(axis=3, keepdims=True, dtype=np.float64)
    flat = centered.reshape(*frames.shape[:2], -1)
    norm = np.linalg.norm(flat, axis=2, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Undefined fluctuation correlation")
    return flat / norm


def difference(a, b):
    """Stable 1 − ρ for unit vectors, including losses smaller than roundoff in ρ."""
    if a.shape != b.shape:
        raise ValueError("Unmatched correlation support")
    loss = 0.5 * np.sum((a - b) ** 2, axis=-1)
    np.testing.assert_allclose(1 - loss, np.sum(a * b, axis=-1), rtol=0, atol=5e-14)
    return loss


def rows(state, series):
    unit = {name: unit_fluctuations(frames) for name, frames in series.items()}
    pairs = {("matched", a, b): difference(unit[a], unit[b]) for a, b in combinations(unit, 2)}
    for name, curve in unit.items():
        pairs["origin", name, name] = difference(np.broadcast_to(curve[0], curve.shape), curve)
    for (mode, left, right), loss in pairs.items():
        for i, values in enumerate(loss):
            for field, value in zip((*FIELDS, "mean9"), (*values, values.mean()), strict=True):
                yield state, mode, left, right, 2 * i, field, 1 - value, value


def export(references, folders):
    jobs = {load_json(p / "complete.json")["job"]: p for p in folders}
    if len(jobs) != len(folders) or jobs.keys() != {s + "-" + b for s in PANEL for b in PANEL[s]}:
        raise ValueError("Wrong first-wave panel")
    data = []
    for state, branches in PANEL.items():
        meta, times, sha, archive = reference(references / state, state)
        series = {"archive": archive}
        devices, builds = set(), set()
        for branch in branches:
            run, series[branch] = restart(jobs[state + "-" + branch], branch, meta, times, sha)
            devices.add(run["device"])
            builds.add((run["program"], run["library"]))
        if len(builds) != 1 or len(devices) != len(branches):
            raise ValueError("Need matched builds on distinct devices")
        data.extend(rows(state, series))
    with OUTPUT.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        columns = ("state", "mode", "left", "right", "lead_us", "field", "rho", "one_minus_rho")
        writer.writerow(columns)
        writer.writerows(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("references", type=Path)
    cli.add_argument("branches", type=Path, nargs="+")
    args = cli.parse_args()
    export(args.references, args.branches)
