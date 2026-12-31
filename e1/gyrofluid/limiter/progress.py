"""Paired mode amplitudes only at shared saved clocks, never imputed endpoints."""

import csv
from collections import defaultdict
from pathlib import Path

from gyrofluid import inputs, response
from gyrofluid.spatial.score import require, targets


def measure(source, out):
    inputs.guard(source, out)
    with (source / "runs.csv").open() as f:
        rows = list(csv.DictReader(f))

    def key(r):
        return r["run"], int(r["ny"]), int(r["frame"]), r["arm"], int(r["moments"]), int(r["steps"])

    trials = {key(r): r for r in rows}
    seq = defaultdict(dict)
    with (source / "modes.csv").open() as f:
        for r in csv.DictReader(f):
            series = seq[key(r) + (int(float(r["k"])),)]
            index = int(float(r["step"]))
            require(index not in series, "duplicate mode")
            series[index] = float(r["ne"])
    trace = defaultdict(dict)
    with (source / "trace.csv").open() as f:
        for r in csv.DictReader(f):
            trace[key(r)][int(float(r["step"]))] = r
    obs = []
    paired = []
    for req, trial in trials.items():
        sid, ny, tag, arm, width, steps = req
        if not tag or trial["status"] == "rejected":
            continue
        duration = float(trial["duration_us"])
        for k in targets(sid, ny, tag):
            header = {
                "run": sid,
                "ny": ny,
                "frame": tag,
                "arm": arm,
                "moments": width,
                "steps": steps,
                "k": k,
            }
            runs = seq[(*req, k)]
            flagged = False
            for i, value in sorted(runs.items()):
                f = trace[req][i]
                flagged |= any(
                    float(f[m]) > 0 for m in ["bad_face", "bad_corner", "bad_gram", "gram_hits"]
                )
                obs.append(
                    header
                    | {
                        "step": i,
                        "us": duration * i / steps,
                        "gain_to_date": value / runs[0],
                        "prior_or_current_flag": int(flagged),
                        "reached_target": int(i == steps),
                    }
                )
            if arm != "flat":
                continue
            triple = [(sid, ny, tag, x, width, steps, k) for x in ("flat", "radial", "rule")]
            common = set.intersection(*(set(seq[v]) for v in triple))
            require(0 in common, "missing common origin")
            eligible = True
            for i in sorted(common):
                samples = [seq[v][i] / seq[v][0] for v in triple]
                f = [trace[v[:6]][i] for v in triple]
                eligible &= not any(
                    float(t[m]) > 0
                    for t in f
                    for m in ["bad_face", "bad_corner", "bad_gram", "gram_hits"]
                )
                paired.append(
                    {k: v for k, v in header.items() if k != "arm"}
                    | {
                        "step": i,
                        "us": duration * i / steps,
                        "no_flags_yet": int(eligible),
                        "endpoint": int(i == steps),
                        **dict(zip(("flat", "radial", "rule"), samples, strict=True)),
                    }
                )
    response.output(out, {"observations": obs, "common": paired})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
