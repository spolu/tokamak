"""Extend X1's immutable references with the 16 original target times only."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from forecast import exports

from . import c8_boundary as b
from . import c8_x1 as x
from . import c8_x1_check as audit
from . import c8_x1_prepare as prep
from . import c8_x2 as two

PLAN = "830e595602fce2bbde42f3b0de852d7f4af84d78e5890efdd3a113c7ff4f83fc"


def prepare(root, folder):
    first = root / "c8x1c"
    b.guard(root, folder, first, root / "inspect-c8/x2", exports.SPLIT.parent / "results/E10/c8/x2")
    plan = b.pinned(first / "plan.json", PLAN)
    refs = audit.references(first, plan)
    original = exports.SPLIT.parent / ".e0/noise/src/input.c"
    x.need(
        exports.digest(original) == prep.SOURCE
        and plan["driver"] == prep.DRIVER
        and plan["overlay"] == prep.OVERLAYS,
        "Wrong experiment",
    )
    text = two.driver(original.read_bytes()).encode()
    plan["driver"] = hashlib.sha256(text).hexdigest()
    plan["arms"] = list(two.KEYS)
    plan["parent"] = PLAN
    for side in x.SID:
        prior, _ = prep.controls(root, side)
        for k, v in prior.items():
            np.testing.assert_array_equal(refs[side][k], v)
        state, clock, _, _, _ = b.materials(root, side)
        np.testing.assert_array_equal(refs[side]["times"], clock[:2])
        x.need(plan["data"][side]["bases"] == state["info"], "Changed originals")
        plan["data"][side]["times"] = clock.tolist()
        refs[side]["times"] = clock
    two.verify_refs(plan, refs)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    b.src.atomic(folder, "x2.c", lambda f: f.write(text))
    for side in x.SID:
        b.src.atomic(folder, side + ".npz", lambda f, ref=refs[side]: np.savez(f, **ref))
        plan["references"][side] = exports.digest(folder / (side + ".npz"))
    b.src.write_json(folder, "plan.json", plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    prepare(**vars(parser.parse_args()))
