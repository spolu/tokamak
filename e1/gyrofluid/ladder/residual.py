"""Does the frozen Deep XL history correction recover the measured M3⊥ step?"""

import argparse
import csv
from pathlib import Path

import numpy as np

from forecast import exports

from .. import balance, experiment, inputs, scores

RULES = exports.SPLIT.parent / "results/E10/gyrofluid/transfer-motion.csv"
PIN = "d3652f3ca554c4cac4c4726beaf66ed4300e557412924950a681e993c10c03d7"


def frozen(case):
    with RULES.open() as f:
        rows = [r for r in csv.DictReader(f) if r["order"] == "4" and r["run"] == case.sid]
    rules = {}
    for tag in ("e", "i"):
        for area in experiment.REGIONS:
            label = f"step/{tag}/thermal/{area}/fluct"
            (row,) = [r for r in rows if r["equation"] == label]
            if row["held"] != case.group:
                raise ValueError("Wrong transfer fold")
            keys = ("instant_R", "R", "lag", "old", "instant", "three")
            rules[tag, area] = {k: float(row[k]) for k in keys}
    return rules


def columns(batch, chart):
    """One extra left row makes the transported preceding M3 column available."""
    fields = batch[:, :9].astype(float, copy=False)
    measured = batch[:, 9:].astype(float) if batch.shape[1] == 13 else None
    electric = chart.electric(fields[:, 8])
    speed = balance.avg(electric[0][1])
    factor = experiment.phase(speed * balance.DT, 24 * chart.step[1])
    for s, tag in enumerate(("e", "i")):
        designs = experiment.designs(fields, chart, s, electric, speed, factor, measured)
        for mode, name, x in designs:
            if mode != "step":
                continue
            if name == "mu":
                bulk = x["S"][1:]
            if name == "thermal":
                out = {k: x[k][1:] for k in ("target", "rotate", "R", "lag", "old")}
                if measured is not None:
                    out.update(
                        bulk=bulk,
                        Q=x["M3"][1:],
                        gradient=x["D"][1:],
                        persist=experiment.shift(x["M3"][:-1], factor[2:-1]),
                    )
                yield tag, out


def compare(gram):
    """Gram of Q, candidate, R, bulk. Partial cosine removes shared directions."""
    a, b = gram[:2, :2], gram[:2, 2:]
    partial = a - b @ np.linalg.solve(gram[2:, 2:], b.T)
    if np.any(np.diag(a) <= 0) or np.any(np.diag(partial) <= 0):
        raise ValueError("Degenerate residual direction")
    return {
        "cosine": a[0, 1] / np.sqrt(a[0, 0] * a[1, 1]),
        "relative_norm": np.sqrt(a[1, 1] / a[0, 0]),
        "error_ratio": (a.trace() - 2 * a[0, 1]) / a[0, 0],
        "partial_cosine": partial[0, 1] / np.sqrt(partial[0, 0] * partial[1, 1]),
    }


def evaluate(tail, chart, rules, guard):
    # Keep a small Gram per run; overlapping batches share context, not scored origins.
    grams = {}
    for start in range(0, 98, 10):
        guard()
        stop = min(98, start + 10)
        # Only the preceding M3 uses the extra triple; it ignores the extra left row.
        batch = tail[np.maximum(np.arange(start - 1, stop + 2), 0)]
        for tag, x in columns(batch, chart):
            for area, view, g in experiment.grams(x, chart.j, "step"):
                if view == "fluct":
                    key = tag, area
                    grams[key] = grams.get(key, 0) + g

    unit = dict(zip(x, np.eye(len(x)), strict=True))
    for key, g in grams.items():
        rule = rules[key]
        instant = rule["instant_R"] * unit["R"]
        history = sum(rule[k] * unit[k] for k in ("R", "lag", "old"))
        step = unit["target"] - unit["rotate"]
        errors = [(step - v) @ g @ (step - v) / g[0, 0] for v in (instant, history)]
        comparisons = {}
        if "Q" in unit:
            np.testing.assert_allclose(errors, [rule["instant"], rule["three"]], rtol=1e-8)
            for name, vector in (
                ("history", history - instant),
                ("gradient", unit["gradient"]),
                ("persist", unit["persist"]),
            ):
                basis = np.stack((unit["Q"], vector, unit["R"], unit["bulk"]))
                comparisons[name] = compare(basis @ g @ basis.T)
        yield key, errors, comparisons


def run(root, dest):
    post = root / inputs.ARCHIVE
    base = root / "eddies/inputs"
    paths = (
        Path(__file__).resolve().parent,
        RULES.parent / "hierarchy",
        dest,
        post / "evidence" / inputs.MODEL,
        post / "fields" / inputs.MODEL / "warm",
    )
    inputs.guard(*paths)
    if exports.digest(RULES) != PIN:
        raise ValueError("Changed transfer rules")
    files, cfg = inputs.identity(root)
    markers = cfg["settings"]["validation_markers"]
    panel = [
        (c, marker)
        for c, marker in zip(exports.cohort("validation"), markers, strict=True)
        if c.power == 1.0
    ]
    if len(panel) != 4:
        raise ValueError("Wrong 1 MW panel")
    paths += tuple(base / c.prefix / part for c, _ in panel for part in ("core", "extended"))

    def guard():
        inputs.guard(*paths)

    motion, residual = [], []
    for case, marker in panel:
        guard()
        folder = base / case.prefix
        rules = frozen(case)
        item = inputs.full(base, case, marker)
        np.testing.assert_allclose(np.diff(item.time_s[-100:]), balance.DT, atol=1e-7, rtol=0)
        native = item.fields[-100:].copy()
        guard()
        warm = inputs.warm(root, case, item, files, cfg)
        del item
        guard()
        chart = balance.Chart(inputs.geometry(folder), 4)
        for source, tail in (("warm", warm), ("gkeyll", native)):
            for (tag, area), errors, comparisons in evaluate(tail, chart, rules, guard):
                common = {"run": case.sid, "species": tag, "region": area}
                motion.append(dict(**common, source=source, instant=errors[0], history=errors[1]))
                for name, metrics in comparisons.items():
                    residual.append(dict(**common, candidate=name, **metrics))
        del warm, native, tail
    if len(motion) != 32 or len(residual) != 48:
        raise ValueError("Incomplete 1 MW panel")
    inputs.guard(*paths)
    dest.mkdir(parents=True, exist_ok=True)
    scores.save(dest / "residual-motion.csv", motion)
    inputs.guard(*paths)
    scores.save(dest / "residual.csv", residual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root.resolve(), args.dest.resolve())
