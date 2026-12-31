"""Paired timestep diagnostics; never replace a missing endpoint with the last saved value."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.spatial import score


def read(folder, name):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def identifier(r):
    return r["run"], int(r["ny"]), int(r["frame"]), r["arm"], int(r["moments"]), int(r["steps"])


def calculate(folder, out):
    inputs.guard(folder, out, Path(__file__).parent)
    gains = read(folder, "gains")
    runs = read(folder, "runs")
    clocks = defaultdict(dict)
    for r in read(folder, "trace"):
        clocks[identifier(r)][int(float(r["step"]))] = r
    series = defaultdict(dict)
    for r in read(folder, "modes"):
        key = identifier(r)
        k = int(float(r["k"]))
        if k not in score.targets(*key[:3]):
            continue
        series[key, k][int(float(r["step"]))] = r
    grouped = defaultdict(dict)
    for r in gains:
        key = identifier(r)
        grouped[key[:5], int(r["k"])][key[-1]] = r
    pairs = []
    prefix = []
    early = []
    for (key, k), entries in grouped.items():
        coarse, fine = entries[1000], entries[2000]
        if coarse["ref_gain"] != fine["ref_gain"]:
            raise ValueError("native clock")
        complete = all(e["status"] == "complete" for e in (coarse, fine))
        rel = None
        if complete:
            a, b = (float(r["gain"]) for r in (coarse, fine))
            rel = score.ratio(abs(a - b), b)
        row = dict(zip(("run", "ny", "frame", "arm", "moments"), key, strict=True)) | {"k": k}
        hit = complete and all(int(e["inside_band"]) for e in (coarse, fine))
        ok = (
            hit
            and all(int(e["screened_hit"]) for e in (coarse, fine))
            and rel is not None
            and rel <= 0.1
        )
        pairs.append(
            row
            | {
                "coarse_status": coarse["status"],
                "fine_status": fine["status"],
                "ref_gain": fine["ref_gain"],
                "coarse": coarse["gain"],
                "fine": fine["gain"],
                "sensitivity": rel,
                "both_in_band": int(hit),
                "physical_step_pass": int(ok),
            }
        )
    for r in runs:
        key = identifier(r)
        if r["status"] == "rejected":
            continue
        for k in score.targets(*key[:3]):
            modes = series[key, k]
            if set(modes) != set(clocks[key]):
                raise ValueError("missing snapshots")
            dt = float(r["duration_us"]) / key[-1]
            header = {
                x: r[x] for x in ("run", "ny", "frame", "arm", "moments", "steps", "status")
            } | {"k": k}
            init = modes[0]
            is_cold = key[2] == 0
            for j, u in modes.items():
                sample = clocks[key][j]
                prefix.append(
                    header
                    | {
                        "step": j,
                        "elapsed_us": float(sample["elapsed_us"]),
                        "ne": u["ne"],
                        "gain": score.ratio(float(u["ne"]), float(init["ne"]))
                        if not is_cold
                        else None,
                        "y_gain": score.ratio(float(u["ne_y"]), float(init["ne_y"]))
                        if not is_cold
                        else None,
                        "gradient_gain": score.ratio(float(u["phi_y"]), float(init["phi_y"]))
                        if not is_cold
                        else None,
                        "gram": int(float(sample["bad_gram"])) if key[4] == 6 else None,
                        "face": int(float(sample["bad_face"])),
                        "corner": int(float(sample["bad_corner"])),
                    }
                )
            if is_cold:
                continue
            first = score.ratio(float(modes[1]["ne"]), float(init["ne"])) if 1 in modes else None
            last = max(modes)
            early.append(
                header
                | {
                    "step_us": dt,
                    "first_log_rate": np.log(first) / dt if first else None,
                    "last_saved_step": last,
                    "last_saved_us": last * dt,
                    "last_saved_gain": float(modes[last]["ne"]) / float(init["ne"]),
                    "last_saved_slope": score.ratio(
                        float(modes[last]["ne_y"]), float(init["ne_y"])
                    ),
                    "last_saved_gradient": score.ratio(
                        float(modes[last]["phi_y"]), float(init["phi_y"])
                    ),
                }
            )
    if len(pairs) != 24 or len(early) != 36:
        raise ValueError("attempt count")
    response.output(out, {"pairs": pairs, "prefix": prefix, "initial_steps": early})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    calculate(args.folder, args.out)
