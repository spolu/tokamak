"""Post-transfer checks: controls, within-run changes and the origin of the heat offset."""

import argparse
import csv
from pathlib import Path

import numpy as np
from e0.physics import EV

from forecast import e5_panel, exports

from . import channels, heat, inputs, scores


def basis(x):
    n, t, gamma, _ = x.values[:, heat.SEP].T
    dn, dt = x.gradient("outer")
    if np.any(dn == 0):
        raise ValueError("Zero denominator in fit")
    return EV * 1e17 * gamma[:, None] * np.stack((n * dt / dn, t), axis=1)


def project(features, target):
    beta, _, rank, _ = np.linalg.lstsq(features, target, rcond=None)
    if rank != 2 or not np.isfinite(beta).all():
        raise ValueError("Invalid least squares")
    return {"slope": beta[0], "offset": beta[1], "mae": np.mean(abs(target - features @ beta))}


def fits(windows):
    # Descriptive refits, not used to select the frozen prediction.
    for key, x in windows.items():
        z = basis(x)
        for group, mask in heat.groups(x):
            if key in ("warm", "validA", "validB") and group != "all":
                continue
            yield {
                "source": key,
                "group": group,
                "count": int(mask.sum()),
                **project(z[mask], x.heat[mask]),
            }


def shapes(train_cases, test_cases, target):
    """No plasma fields at evaluation. Fit at each prescribed power, average distance ties."""

    def controls(cases):
        return np.array([[c.kappa, c.delta, c.power] for c in cases])

    def terms(x, order):
        k, d = x.T
        parts = [np.ones(len(k)), k, d, k * d, k**2, d**2]
        return np.stack(parts[:order], axis=1)

    src = controls(train_cases)
    dst = controls(test_cases)
    if {a.group for a in train_cases} & {a.group for a in test_cases}:
        raise ValueError("Leaked shape pair")
    models = {"linear": 3, "bilinear": 4, "quadratic": 6}
    pred = {name: np.zeros(len(dst)) for name in (*models, "nearest", "by_power")}
    for p in np.unique(dst[:, 2]):
        take = src[:, 2] == p
        test = dst[:, 2] == p
        a, b, q = src[take, :2], dst[test, :2], target[take]
        for name, count in models.items():
            coef = np.linalg.lstsq(terms(a, count), q, rcond=None)[0]
            pred[name][test] = terms(b, count) @ coef
        distance = np.sum(((a[None] - b[:, None]) / [0.1, 0.15]) ** 2, axis=-1)
        pred["nearest"][test] = [
            q[np.isclose(d, d.min(), atol=1e-10, rtol=0)].mean() for d in distance
        ]
        pred["by_power"][test] = np.median(q)
    return pred


def controls(windows):
    cases = e5_panel.training()
    train = windows["trainG"]
    if tuple(c.sid for c in cases) != train.ids:
        raise ValueError("Unpaired calibration")
    for key in ("trainG", "validB", "validA"):
        src = windows[key]
        roster = cases if key == "trainG" else exports.cohort("validation")
        if src.ids != tuple(c.sid for c in roster):
            raise ValueError("Wrong controls")
        predictions = {}
        for group in sorted({c.group for c in roster}):
            fold = [c for c in cases if c.group != group]
            test = [c for c in roster if c.group == group]
            y = train.heat[[c.group != group for c in cases]]
            pred = shapes(fold, test, y)
            # Leave both signs and every power out of the empirical two-column fit.
            design = basis(train)[[c.group != group for c in cases]]
            mask = [c.group == group for c in roster]
            pred["refit"] = basis(src)[mask] @ np.linalg.lstsq(design, y, rcond=None)[0]
            for k, val in pred.items():
                predictions.setdefault(k, np.full(len(src.ids), np.nan))[mask] = val
        n, t, _, _ = src.values[:, heat.SEP].T
        dn, dt = src.gradient("outer")
        # D = 2 m²/s; in these atlas units, Γ = (D / (1/300 m)) * 1e-2 * Δn.
        predictions["D2"] = EV * 1e17 * 6 * (n * dt - t * dn / 40)
        predictions["frozen"] = src.estimate("outer", 1 / 40)
        for name, pred in predictions.items():
            if not np.isfinite(pred).all():
                raise ValueError("Missing prediction")
            yield {"source": key, "rule": name, **heat.errors(src.heat, pred)}


def changes(windows):
    for source, target in [
        ("trainA", "trainB"),
        ("validA", "validB"),
        ("denseA", "denseB"),
        ("trainG", "trainM"),
        ("validB", "warm"),
    ]:
        a, b = windows[source], windows[target]
        a.align(b)
        for offset in (0, 1 / 40):
            diff = b.estimate("outer", offset) - a.estimate("outer", offset)
            yield {
                "from": source,
                "to": target,
                "offset": offset,
                **heat.errors(b.heat - a.heat, diff),
            }


def reversals(windows):
    for key, src in windows.items():
        n, _, g, _ = src.values[:, heat.SEP].T
        dn, _ = src.gradient("outer")
        if not (np.isfinite(dn) & np.isfinite(g)).all():
            raise ValueError("Incomplete outer stencil")
        for group, mask in heat.groups(src):

            def median(selected, mask=mask, n=n):
                return np.median(n[mask & selected]) if (mask & selected).any() else ""

            yield {
                "source": key,
                "group": group,
                "n": int(mask.sum()),
                "negative_gamma": int(((g < 0) & mask).sum()),
                "density_rises": int(((dn < 0) & mask).sum()),
                "both": int(((dn < 0) & (g < 0) & mask).sum()),
                "rho": heat.rho(g[mask], dn[mask]),
                "n12_rising": median(dn < 0),
                "n12_other": median(dn >= 0),
            }


def partition(path, windows):
    with path.open() as f:
        data = list(csv.DictReader(f))
    if len(data) != 4 * (220 + 16):
        raise ValueError("Incomplete reconstruction")
    fits, checks = [], []
    for name in ("trainA", "trainB", "validA", "validB"):
        for periodic in (0, 1):
            rows = [r for r in data if r["data"] == name and int(r["periodic"]) == periodic]
            if tuple(row["case"] for row in rows) != windows[name].ids:
                raise ValueError("Unpaired reconstruction")

            def col(k, rows=rows):
                return np.array([float(i[k]) for i in rows])

            x = np.stack((col("common"), col("scale")), axis=1)
            q, p = col("total"), col("estimate")
            if not periodic:
                np.testing.assert_allclose(q, windows[name].heat, atol=1e-10, rtol=0)
                np.testing.assert_allclose(
                    p, windows[name].estimate("outer", 1 / 40), atol=1e-10, rtol=0
                )
            which = {"window": name, "periodic": periodic}
            for term in ("total", "par", "perp", *("total_" + k for k in channels.TERMS)):
                a = col(term)
                fits.append(
                    {
                        **which,
                        "component": term,
                        "n": len(a),
                        "mean": a.mean(),
                        "positive": int((a > 0).sum()),
                        **project(x, a),
                    }
                )
            large = (abs(q) > 2 * col("total_se")) & (abs(p) > 2 * col("estimate_se"))
            checks.append(
                {
                    **which,
                    **heat.errors(q, p),
                    "both_gt_2se": int(large.sum()),
                    "same_sign_gt_2se": int(((q * p > 0) & large).sum()),
                }
            )
    return fits, checks


def write(windows, path, dest):
    terms, checks = partition(path, windows)
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("channels", terms),
        ("audit", checks),
        ("heat-fits", fits(windows)),
        ("controls", controls(windows)),
        ("changes", changes(windows)),
        ("reversals", reversals(windows)),
    ]:
        scores.save(dest / (name + ".csv"), list(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("channels", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    inputs.guard(args.root, args.channels, args.dest)
    write(heat.load(args.root), args.channels, args.dest)
