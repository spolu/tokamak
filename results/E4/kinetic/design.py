"""E4-C: offline paired origin and exposure census. No array loads, fitting or deployment."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from forecast import e5_inputs, e5_panel, exports, startup

from results.E4.xl.support import count

STEPS = 80_000
BATCH = 8
HISTORY = 8


@dataclass(frozen=True)
class Origins:
    train: tuple[int, ...]
    reset: tuple[int, ...]
    four: tuple[int, ...]
    warm: int
    shift: int


def origins(core, extended, kinetic):
    """Call after E5 receipt validation. Indices are native frame IDs, not kinetic rows."""
    counts = count(core, extended, kinetic)
    n = len(core["frame"])
    times = kinetic["frame"]

    def scored(horizon):
        return tuple(t for t in times if t >= startup.SUPPORT - 1 and t + horizon < n)

    # Last available exact pair with a full 100-step target and preceding reference.
    warm = [t for t in scored(100) if t >= 99]
    if not warm:
        raise ValueError("Missing simultaneous warm origin")
    t = warm[-1]
    result = Origins(tuple(i for i in times if i + 1 < n), scored(1), scored(4), t, n - 101 - t)
    if (
        len(result.train) != counts["kinetic_targets"]
        or len(result.reset) != counts["kinetic_reset"]
        or len(result.four) != counts["kinetic_four"]
        or not 0 <= result.shift < 5
    ):
        raise ValueError("Origin support mismatch")
    return result


def census(panel, *, steps=STEPS):
    """Draw two groups of four in the original B8 order. Never use a dense target ID."""
    rng = np.random.default_rng(17)
    sizes = [len(row.train) + 1 for row in panel]
    seen = [np.zeros(n - 1, dtype=np.int64) for n in sizes]
    for _ in range(steps):
        ids, positions = startup.draw_batch(rng, sizes, BATCH)
        for i, j in zip(ids, positions, strict=True):
            seen[i][j - 1] += 1
    return {
        "sampled": sum(int(v.sum()) for v in seen),
        "distinct": sum(int(np.count_nonzero(v)) for v in seen),
        "padded": sum(
            int(v[j])
            for row, v in zip(panel, seen, strict=True)
            for j, t in enumerate(row.train)
            if t < HISTORY - 1
        ),
    }


def audit(root, pins):
    train, valid = e5_panel.training(), exports.cohort("validation")
    if set(pins) != {c.prefix for c in train + valid}:
        raise ValueError("Wrong E0 scope")
    receipts, maps, results = [], set(), {}
    for name, cases in (("train220", train), ("validation16", valid)):
        rows, panel = [], []
        size = 0
        for case in cases:
            row, objects, (core, ext) = e5_inputs.receipt(root, case, pins)
            key = "kinetic/index.json"
            path = root / case.prefix / key
            exports.verify_file(path, objects[key])
            kinetic = json.loads(path.read_bytes())
            panel.append(origins(core, ext, kinetic))
            rows.append(row)
            maps.add(objects["kinetic/velocity.npz"]["sha256"])
            size += row.input_bytes + sum(
                objects["kinetic/" + f]["bytes"]
                for f in ("index.json", "velocity.npz", "distribution.npy")
            )
        receipts.append(rows)
        results[name] = {
            "input_bytes": size,
            "eligible": sum(len(row.train) for row in panel),
            "reset": sum(len(row.reset) for row in panel),
            "four": sum(len(row.four) for row in panel),
            "tail_shift": dict(sorted(Counter(row.shift for row in panel).items())),
        }
        if name == "train220":
            results[name].update(census(panel))
    e5_panel.lengths(*receipts)
    if len(maps) != 1:
        raise ValueError("Velocity maps differ; review channel alignment")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pins", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, json.loads(args.pins.read_bytes())), indent=2))
