"""Post hoc reverse transfer: estimate coefficients on neural outputs, evaluate on Gkeyll."""

import argparse
from pathlib import Path

import numpy as np

from forecast import exports

from . import contrasts, heat, inputs, scores


def inserted(data, ids):
    """Exclude the entire original scan, not only the 220 original training cases."""
    rows = data["dense"]["cases"]
    if tuple(r["run"] for r in rows) != ids:
        raise ValueError("Mismatched coordinates")
    original = {(k / 10, d * 0.15) for k in range(11, 19) for d in (-4, -3, -2, -1, 1, 2, 3, 4)}

    # Compare integer coordinates to avoid floating-point representations of 0.45.
    def key(k, d):
        return round(k * 1000), round(d * 1000)

    old = {key(k, d) for k, d in original}
    new = np.array([key(r["k"], r["d"]) not in old for r in rows])
    select = [r for r, keep in zip(rows, new, strict=True) if keep]
    coordinates = {(r["k"], r["d"], r["p"]) for r in select}
    shapes = {(k, d) for k, d, _ in coordinates}
    if (
        len(shapes) != 191
        or len(select) != 764
        or len(set(ids)) != 1020
        or {(k, d, p) for k, d in shapes for p in (0.1, 0.5, 1.0, 5.0)} != coordinates
        or any(r["kind"] != "new" or r["original"] is not None for r in select)
    ):
        raise ValueError("Wrong set of new coordinates")
    return new


def heat_transfer(windows, new):
    for source in ("denseB", "denseA", "trainM", "trainG"):
        src = windows[source]
        mask = new if source.startswith("dense") else np.ones(len(src.ids), bool)
        x, y = contrasts.basis(src)[mask], src.heat[mask]
        for offset in (True, False):
            design = x if offset else x[:, :1]
            beta = np.linalg.lstsq(design, y, rcond=None)[0]
            for name in ("validB", "validA", "trainG"):
                if source == "trainG" and name == "trainG":
                    continue
                dst = windows[name]
                pred = contrasts.basis(dst)[:, : len(beta)] @ beta
                yield {
                    "fit": source,
                    "n_fit": len(y),
                    "target": name,
                    "slope": beta[0],
                    "offset": beta[1] if offset else 0,
                    **heat.errors(dst.heat, pred),
                }


def motion_transfer(folder):
    """Two descriptive folds. Fit only on warm *predictions*, excluding scored shapes."""
    roster = exports.cohort("validation")
    groups = sorted({c.group for c in roster})
    if len(groups) != 2:
        raise ValueError("Expected two validation shape pairs")
    for order in (4, 2):
        deep = scores.load(folder, "deep", order)
        true = scores.load(folder, "validation", order)
        for label in sorted(next(iter(deep.values()))):
            if not label.startswith("step/"):
                continue
            for group in groups:
                train = {c.sid: deep[c.sid] for c in roster if c.group != group}
                test = {c.sid: true[c.sid] for c in roster if c.group == group}
                if len(train) != 8 or len(test) != 8 or train.keys() & test.keys():
                    raise ValueError("Mixed folds")
                samples = [run[label] for run in train.values()]
                keys, _ = samples[0]
                if "M3" in keys or any(a != keys for a, _ in samples):
                    raise ValueError("Not a common neural design")
                gram = sum(v for _, v in samples) / len(samples)
                fits = {
                    name: scores.fit(keys, gram, {"rotate": 1}, features)
                    for name, features in (("instant", ["R"]), ("three", ["R", "lag", "old"]))
                }
                for row in scores.scores(test, label, fits):
                    yield {
                        "order": order,
                        "equation": label,
                        "held": group,
                        **row,
                        "instant_R": fits["instant"]["R"],
                        **{k: fits["three"][k] for k in ("R", "lag", "old")},
                    }


def summarize(rows):
    for order, label in sorted({(x["order"], x["equation"]) for x in rows}):
        group = [x for x in rows if x["order"] == order and x["equation"] == label]
        if len(group) != 16 or len({r["run"] for r in group}) != 16:
            raise ValueError("Incomplete paired results")
        yield {
            "order": order,
            "equation": label,
            "instant": np.median([r["instant"] for r in group]),
            "three": np.median([r["three"] for r in group]),
            "wins": sum(r["three"] < r["instant"] for r in group),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("gram", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    inputs.guard(args.root, args.gram, args.dest)
    args.dest.mkdir(parents=True, exist_ok=True)
    windows = heat.load(args.root)
    new = inserted(heat.payload(args.root), windows["denseB"].ids)
    rows = list(motion_transfer(args.gram))
    scores.save(args.dest / "transfer-heat.csv", list(heat_transfer(windows, new)))
    scores.save(args.dest / "transfer-motion.csv", rows)
    scores.save(args.dest / "transfer.csv", list(summarize(rows)))
