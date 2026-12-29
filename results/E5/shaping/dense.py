"""Join the frozen pilot viewer and uniform-grid reports. No held-out Gkeyll fields."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import shaping_grid as plan
from forecast.exports import digest
from freerun import startup_metrics

from . import atlas, comparison
from .profiles import guard, require

PILOT = "ec01489c1deb42896fc3554db902c0e7ec2809bcfe781fc82851d2ad50159c87"


def original(path):
    guard(path)
    require(digest(path) == PILOT, "Unexpected pilot viewer")
    content = path.read_text().split("const data=", 1)[1].split(";\n", 1)[0]
    payload = json.loads(content)
    require(payload["pilot"] and len(payload["cases"]) == 220, "Expected pilot reports")
    return payload["cases"]


def metadata(c):
    k, d, p = c.controls
    return {
        "run": c.sid,
        "kind": c.kind,
        "original": c.original,
        "k": k,
        "d": d,
        "p": p,
        "valid": None,
        "reason": "",
        "A": {},
        "B": {},
    }


def point(c, z):
    sid = c.original if c.kind == "pilot" else c.sid
    require(
        str(z["sid"]) == sid
        and str(z["checkpoint"]) == comparison.CHECKPOINT
        and tuple(z["metrics"]) == startup_metrics.METRICS,
        "Model identity",
    )
    if c.kind != "pilot":
        require(
            str(z["shape"]) == c.shape
            and str(z["kind"]) == c.kind
            and tuple(z["controls"]) == c.controls
            and int(z["endpoint"]) == 1000,
            "Mixed dense coordinate",
        )
    n, why = int(z["valid"]), str(z["reason"])
    require(
        (n == 1000 and not why) or (0 <= n < 1000 and why in ("runaway", "nonfinite")),
        "Unexplained truncation",
    )
    return metadata(c) | {
        "valid": n,
        "reason": why,
        "A": comparison.prediction(z, "fixed_previous", 900),
        "B": comparison.prediction(z, "fixed", 1000),
    }


def join(pilot, reused, stats, partial=False):
    guard(pilot, reused, stats)
    cases = original(pilot)
    prior = {r["run"]: r for r in cases}
    files = {f.stem for f in stats.glob("*.npz")}
    expected = {c.sid for c in plan.pending()}
    require(files <= expected and (partial or files == expected), "Wrong dense coverage")
    panel = []
    for c in plan.grid():
        if c.kind == "pilot":
            f = reused / (c.original + ".npz")
        elif c.sid in files:
            f = stats / (c.sid + ".npz")
        else:
            panel.append(metadata(c))
            continue
        guard(f)
        with np.load(f, allow_pickle=False) as z:
            row = point(c, z)
        if c.kind == "pilot":
            src = prior[c.original]
            require(
                tuple(src[a] for a in "kdp") == c.controls
                and src["valid"] == row["valid"]
                and src["reason"] == row["reason"]
                and src["F"] == {str(k): v for k, v in row["B"].items()},
                "Changed pilot window",
            )
        panel.append(row)
    return cases, {"cases": panel, "kappas": plan.KAPPAS, "deltas": plan.DELTAS}


def build(dest, **kwargs):
    guard(dest)
    require(not dest.exists(), "Use a new private destination")
    cases, dense = join(**kwargs)
    payload = atlas.build_html(cases, pilot=True, dense=dense)
    guard(dest)
    with dest.open("x") as out:
        out.write(payload)
    print("Neural reports", sum(c["valid"] is not None for c in dense["cases"]), "/ 1020")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "reused", "stats", "dest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    build(**vars(parser.parse_args()))
