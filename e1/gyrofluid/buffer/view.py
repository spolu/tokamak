"""Extend the private matched-profile viewer. Only authentic B, V and G pairs; never P."""

import hashlib
import json
from pathlib import Path

from gyrofluid import inputs
from gyrofluid.atlas import overlay
from gyrofluid.buffer import run
from gyrofluid.inner import view
from gyrofluid.spatial.score import require

OLD = "b3e430901d073de4faba6f41013f8cacd2a015fa95a616af5e2d1dcaa7e63acd"
METHODS = (("B", 1000, "B · buffered · 1,000"), ("B", 2000, "B · buffered · 2,000"), *view.METHODS)


def build(root, folder, prior, template, dest):
    inputs.guard(root, folder, prior, template, dest)
    body = (prior / "lanes.json").read_bytes()
    require(hashlib.sha256(body).hexdigest() == OLD, "unverified previous windows")
    records = json.loads(body) | json.loads((folder / "lanes.json").read_bytes())
    require(set(records) == {run.name(j) for j in (*run.MAIN, *run.previous.PANEL)}, "view roster")
    pairs = {}
    for start in run.previous.STARTS:
        variants = {}
        same = {}
        for method, sub, title in METHODS:
            lane = records[run.name((*start, method, sub))]
            windows = lane["windows"]
            require(
                windows and windows[0]["physical"] and windows[-1]["last_us"] <= lane["last_us"],
                "incomplete",
            )
            for i, w in enumerate(windows):
                require(
                    w["kind"] == "snapshot"
                    and w["first_us"] == w["last_us"]
                    and same.setdefault(i, (w["last_us"], w["ref"])) == (w["last_us"], w["ref"]),
                    "different reference",
                )
            windows[0]["label"] = "Initial state"
            variants[method + str(sub)] = lane | {"title": title}
        pairs[start[:2]] = {"variants": variants}
    page = overlay.html(root, pairs, template)
    old = "Both methods act only at the inner boundary (cell 0), outside these 34 radii."
    new = "All three methods act only at x0, outside these 34 radii. B adds a small conservative margin to V. Artificial wave probes are excluded."
    require(page.count(old) == 1, "template version")
    with dest.open("x") as out:
        out.write(page.replace(old, new))


if __name__ == "__main__":
    import sys

    build(*map(Path, sys.argv[1:]))
