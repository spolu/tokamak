"""Replay the original ordered train220 draws, then cost run-balanced startup proposals."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from forecast import e5_panel, startup

from results.E5.deep.power.probe import DEEP, MODELS, identity, load

CUTS = (1, 3, 31, 50, 100, 200, 499)


def remix(seq, rng):
    """Dry run: pick 5% of slots without replacement; keep runs and untouched targets fixed."""
    if seq.ndim != 3 or seq.shape[1:] != (2, 4) or len(seq) % 5:
        raise ValueError("Expected complete four-draw blocks")
    ids = seq[:, 0].reshape(-1)
    targets = seq[:, 1].reshape(-1).copy()
    slots = rng.choice(len(targets), size=len(targets) // 20, replace=False)
    targets[slots] = rng.integers(1, 51, size=len(slots))
    return ids, targets


def replay(sizes, b4, b8, guard):
    rng = np.random.default_rng(17)
    extra = np.random.default_rng(20261226)
    hits = np.zeros((len(sizes), max(sizes)), dtype=np.int32)
    mixed = np.zeros_like(hits)
    result = []
    for i in range(1, 41):
        guard()
        seq = np.array([startup.draw(rng, sizes) for _ in range(20000)], dtype="<i8")
        if i <= 20:
            for k, part in enumerate(np.split(seq, 2)):
                if (
                    hashlib.sha256(part.tobytes()).hexdigest()
                    != b4[str(10000 * (2 * i - 1 + k))]["interval"]
                ):
                    raise ValueError("Changed B4 draw interval")
        batch = np.concatenate((seq[::2], seq[1::2]), axis=2)
        pin = b8[str(10000 * i)]
        if hashlib.sha256(batch.tobytes()).hexdigest() != pin["interval"]:
            raise ValueError("Changed B8 draw interval")
        np.add.at(hits, (seq[:, 0], seq[:, 1]), 1)
        np.add.at(mixed, remix(seq, extra), 1)
        if i in (20, 40):
            np.testing.assert_array_equal(hits[:, 1:4].sum(0), pin["padded_by_target"])
            np.testing.assert_array_equal(
                np.stack((hits.sum(1), np.count_nonzero(hits, axis=1)), 1), pin["per_run"]
            )
            np.testing.assert_array_equal(mixed.sum(1), hits.sum(1))
            result.append((hits.copy(), mixed.copy()))
    return result


def proposal(sizes, first, mixture):
    """After selecting a run, mix uniform full-run draws with uniform 1..first draws."""
    available = np.asarray(sizes) - 1
    if not 0 <= mixture <= 1 or not 1 <= first < min(available):
        raise ValueError("Invalid proposal")
    baseline = first / available
    return baseline, mixture + (1 - mixture) * baseline


def export(roots, lengths, dest, guard):
    cases = e5_panel.training()
    sizes = [lengths[c.sid] for c in cases]
    if len(lengths) != 220 or sum(sizes) != 181003 or min(sizes) != 521 or max(sizes) != 1048:
        raise ValueError("Wrong training coverage")
    draws = []
    for root, run in zip(roots, MODELS.values(), strict=True):
        ident, _ = identity(root, run)
        if ident["settings"]["seed"] != 17 or ident["settings"]["sample_seed"] is not None:
            raise ValueError("Wrong sampler seed")
        draws.append(load(root / "post/evidence/panel/draws.json"))
    if any(draws[0][k] != v for k, v in draws[1].items()) or len(draws[1]) != 40:
        raise ValueError("Mismatched six-block samplers")
    panels = replay(sizes, draws[0], draws[2][DEEP], guard)
    rows = []
    paired = []
    for counts, mixed in panels:
        for lo, hi in ((1, 1), (1, 3), (1, 50), (51, max(sizes) - 1), (1, max(sizes) - 1)):
            for label, a in (("original", counts), ("dry_run_5pct", mixed)):
                subset = a[:, lo : hi + 1]
                paired.append(
                    {
                        "budget": int(a.sum()),
                        "sampler": label,
                        "first": lo,
                        "last": hi,
                        "draws": int(subset.sum()),
                        "share": int(subset.sum()) / int(a.sum()),
                        "unique": int(np.count_nonzero(subset)),
                        "eligible": sum(min(hi, n - 1) - lo + 1 for n in sizes),
                    }
                )
        for p in (None, 0.1, 0.5, 1, 5):
            ids = [j for j, c in enumerate(cases) if p is None or c.power == p]
            for end in CUTS:
                sub = counts[ids, 1 : end + 1]
                rows.append(
                    {
                        "budget": int(counts.sum()),
                        "power_MW": "all" if p is None else p,
                        "runs": len(ids),
                        "through": end,
                        "draws": int(sub.sum()),
                        "unique": int(np.count_nonzero(sub)),
                        "possible": sub.size,
                        "minimum": int(sub.min()),
                        "median": float(np.median(sub)),
                        "maximum": int(sub.max()),
                        "total_draws": int(counts[ids].sum()),
                    }
                )
    designs = []
    for end in (3, 31, 50, 100):
        for mix in (0.025, 0.05, 0.1):
            base, adjusted = proposal(sizes, end, mix)
            designs.append(
                {
                    "through": end,
                    "mixture": mix,
                    "baseline_share": base.mean(),
                    "proposed_share": adjusted.mean(),
                    "factor": adjusted.mean() / base.mean(),
                    "later_factor": 1 - mix,
                    "extra_early_per_3200000": round(3200000 * (adjusted - base).mean()),
                }
            )
    dest.mkdir(exist_ok=True, parents=True)
    for name, values in (("exposure", rows), ("proposals", designs), ("remix", paired)):
        with (dest / f"{name}.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--roots", type=Path, nargs=3, required=True)
    cli.add_argument("--lengths", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    args = cli.parse_args()

    def guard():
        if any((p / f).exists() for p in (*args.roots, args.dest) for f in ("HOLD", "STOP")):
            raise RuntimeError("Stopped")

    guard()
    export(args.roots, load(args.lengths), args.dest, guard)
