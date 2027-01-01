"""Populate the common private atlas with the three prespecified methods."""

import json
from pathlib import Path

from gyrofluid import inputs
from gyrofluid.atlas import overlay
from gyrofluid.inner import run
from gyrofluid.spatial.score import require

METHODS = (
    ("V", 1000, "V · vertices · 1,000"),
    ("V", 2000, "V · vertices · 2,000"),
    ("G", 1000, "G · Gauss only · 1,000"),
)


def build(root, folder, template, dest):
    inputs.guard(root, folder, template, dest)
    records = json.loads((folder / "lanes.json").read_bytes())
    require(set(records) == {run.name(j) for j in run.PANEL}, "trial count")
    pairs = {}
    for start in run.STARTS:
        variants = {}
        for scheme, sub, title in METHODS:
            lane = records[run.name((*start, scheme, sub))]
            windows = lane["windows"]
            require(
                windows
                and windows[0]["physical"]
                and all(w["kind"] == "snapshot" for w in windows),
                "missing origin",
            )
            require(
                windows[-1]["last_us"] <= lane["last_us"]
                and lane["status"] in ("complete", "stopped", "timeout"),
                "incomplete disposition",
            )
            windows[0]["label"] = "Initial state"
            variants[scheme + str(sub)] = lane | {"title": title}
        pairs[start[:2]] = {"variants": variants}
    page = overlay.html(root, pairs, template)
    require('id="method"' in page and "laneFor" in page, "missing method selector")
    with dest.open("x") as f:
        f.write(page)


if __name__ == "__main__":
    import sys

    build(*map(Path, sys.argv[1:]))
