"""Equal-run least squares in the pilot. Negative skill is allowed."""

import argparse
import csv
from pathlib import Path

import numpy as np

from forecast.exports import cohort

from .inputs import guard


def load(folder, source, order):
    out = {}
    for case in cohort("pilot" if source == "pilot" else "validation"):
        with np.load(folder / f"{source}-{order}-{case.sid}.npz", allow_pickle=False) as g:
            out[case.sid] = {
                name: (list(g["names/" + name]), g[name] / g[name][0, 0])
                for name in g.files
                if not name.startswith("names/")
            }
    return out


def candidates(mode, variable):
    yield "zero", {}, ()
    if mode == "heat":
        for names in ("D", "H", "J", "DH", "DHJ"):
            yield names, {}, tuple(names)
    elif mode == "center":
        yield "electric", {"E": 1}, ()
        yield "stream", {"E": 1, "S": 1}, ()
        base = dict.fromkeys("ESCG", 1)
        yield "full", base, ()
        yield "fitted", {}, tuple("ESCG")
        if variable == "mu":
            yield "measured", {**base, "M3": 1}, ()
    else:
        ride = {"rotate": 1}
        yield "euler", {"euler": 1}, ()
        yield "local", {}, ("euler",)
        yield "history", {}, ("prior",)
        yield "rotation", ride, ()
        yield "unfitted", {**ride, "R": 1}, ()
        yield "electric", ride, ("E",)
        yield "instant", ride, ("R",)
        yield "rotate_lag", ride, ("lag",)
        yield "two", ride, ("R", "lag")
        yield "wrong", ride, ("R", "wrong", "wrong_old")
        yield "force", ride, ("R", "old")
        yield "three", ride, ("R", "lag", "old")
        yield "compact", {**ride, "R": 2 / 3, "lag": -0.25, "old": -0.25}, ()
        yield "components", ride, ("R", "E", "S")
        yield "components_lag", ride, ("R", "E", "S", "lag", "old")
        if variable != "n":
            yield "closure", ride, ("R", "D", "H", "J")
            yield "closure_lag", ride, ("R", "D", "H", "J", "lag", "old")
            yield "measured", {**ride, "R": 1, "M3": 1}, ()
            yield "oracle", ride, ("R", "M3")
            yield "oracle_lag", ride, ("R", "M3", "lag", "old")


def vector(keys, weights):
    return np.array([1.0, *(-weights.get(k, 0.0) for k in keys[1:])])


def fit(keys, gram, base, names):
    if not names:
        return base.copy()
    columns = [keys.index(k) for k in names]
    gram_x = gram[np.ix_(columns, columns)]
    rhs = gram[columns] @ vector(keys, base)
    scale = np.sqrt(np.diag(gram_x))
    coeff = np.linalg.solve(gram_x / np.outer(scale, scale), rhs / scale) / scale
    return {**base, **dict(zip(names, coeff, strict=True))}


def calibrate(pilot, label):
    keys, first = next(iter(pilot.values()))[label]
    g = np.zeros_like(first)
    for case in pilot.values():
        k, matrix = case[label]
        if k != keys:
            raise ValueError("Inconsistent training designs")
        g += matrix / len(pilot)
    mode, _, variable, _, _ = label.split("/")
    return {name: fit(keys, g, base, names) for name, base, names in candidates(mode, variable)}


def scores(panels, label, model):
    rows = []
    for sid, case in panels.items():
        if label not in case:
            continue
        keys, gram = case[label]
        row = {"run": sid}
        for name, coefficients in model.items():
            if coefficients.keys() <= set(keys):
                v = vector(keys, coefficients)
                row[name] = v @ gram @ v
        rows.append(row)
    return rows


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(folder, dest, pilot_only=False):
    guard(folder, dest)
    dest.mkdir(parents=True, exist_ok=True)
    weights, summary, comparisons = [], [], []
    for order in [4, 2]:
        pilot = load(folder, "pilot", order)
        sets = {"pilot": pilot}
        if not pilot_only:
            sets.update({s: load(folder, s, order) for s in ("validation", "deep")})
        for label in sorted(next(iter(pilot.values()))):
            model = calibrate(pilot, label)
            common = {"order": order, "equation": label}
            mode, _, _, _, view = label.split("/")
            for name, coeff in model.items():
                for feature, beta in coeff.items():
                    weights.append(dict(**common, rule=name, term=feature, coefficient=beta))
            for source, panel in sets.items():
                rows = scores(panel, label, model)
                for name in model:
                    errors = [r[name] for r in rows if name in r]
                    if errors:
                        summary.append(
                            dict(
                                **common,
                                source=source,
                                rule=name,
                                n=len(errors),
                                median_ratio=np.median(errors),
                                mean_ratio=np.mean(errors),
                                beats_zero=sum(e < 1 for e in errors),
                            )
                        )
                if mode == "step":
                    keep = [
                        "rotation",
                        "history",
                        "electric",
                        "instant",
                        "two",
                        "wrong",
                        "force",
                        "three",
                        "compact",
                        "components",
                        "components_lag",
                        "closure",
                        "closure_lag",
                        "oracle",
                        "oracle_lag",
                    ]
                    for row in rows:
                        comparisons.append(
                            dict(
                                **common,
                                source=source,
                                run=row["run"],
                                **{k: row.get(k, "") for k in keep},
                            )
                        )
                if order == 4 and source != "deep" and mode != "center" and view == "fluct":
                    opts = (
                        ("rotation", "instant", "two", "three", "closure", "oracle")
                        if mode == "step"
                        else tuple(model)[1:]
                    )
                    print(
                        source,
                        label,
                        " ".join(
                            f"{name}={np.median([r[name] for r in rows if name in r]):.3f}"
                            for name in opts
                            if any(name in r for r in rows)
                        ),
                    )
    save(dest / "fits.csv", weights)
    save(dest / "scores.csv", summary)
    save(dest / "steps.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.folder, args.dest, args.pilot)
