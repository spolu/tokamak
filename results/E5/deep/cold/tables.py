"""Join the public Deep XXL panel by validation case, radius, window and diagnostic."""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PHYS = HERE.parent / "physics"
MODEL = "xxl-d12-relative-b8"
SHAPES = ((1.2, -0.15), (1.2, 0.15), (1.8, -0.60), (1.8, 0.60))
POWERS = (0.1, 0.5, 1, 5)
FIELDS = ("ne", "ni", "Tpar_e", "Tperp_e", "Tpar_i", "Tperp_i")
METRICS = ("ne", "Te", "Ti", "ne_rel", "phi_rel", "ne_skew", "exb_turb", "Qe", "Qi")
X = np.round((np.arange(1, 35) + 0.5) / 3 - 4, 6)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def index(rows, *keys):
    result = {}
    for r in rows:
        k = tuple(r[key] for key in keys)
        if k in result:
            raise ValueError(f"Duplicate measurement: {k}")
        result[k] = r
    return result


def median_range(errors):
    """Sharp bounds over all nonnegative completions; no median of the observed subset."""
    e = np.asarray(errors)
    if e.shape != (16,) or np.any(e < 0) or np.any(np.isinf(e)) or np.isnan(e).sum() > 1:
        raise ValueError("Unexpected radial support")
    return np.array([np.median(np.where(np.isnan(e), v, e)) for v in (0, np.inf)])


def panel():
    runs = [r for r in read(PHYS / "separatrix.csv") if r["model"] == MODEL]
    sep = index(runs, "run", "window")
    shapes = {(float(r["kappa"]), float(r["delta"]), float(r["power_MW"])): r["run"] for r in runs}
    ids = [shapes[k, d, p] for k, d in SHAPES for p in POWERS]
    if len(set(ids)) != 16 or len(sep) != 48 or len(shapes) != 16:
        raise ValueError("Wrong geometry or time support")
    flux = {w: np.array([float(sep[s, w]["ratio"]) for s in ids]) for w in ("age", "tail", "warm")}
    rows = index(read(HERE.parent / "report/profiles.csv"), "run", "metric", "cell")
    scores = index(read(PHYS / "profile-scores.csv"), "run", "window", "metric", "model")
    summary = index(read(PHYS / "radial-summary.csv"), "model", "window", "metric")
    curves, errors = {}, {}
    for key in METRICS:
        part = [rows[s, key, str(j)] for s in ids for j in range(1, 35)]
        np.testing.assert_array_equal([float(r["x_cm"]) for r in part], np.tile(X, 16))
        curves[key] = {
            name: np.array([float(r[name] or "nan") for r in part]).reshape(16, 34)
            for name in ("gkeyll", "earlier", "deep", "cold_deep")
        }
        b = curves[key]["gkeyll"]
        for name, window in (("earlier", "tail"), ("deep", "warm"), ("cold_deep", "tail")):
            a = curves[key][name]
            err = abs(a - b).sum(1) / abs(b).sum(1)
            source = "A" if name == "earlier" else "deep"
            ref = [scores[s, window, key, source] for s in ids]
            np.testing.assert_allclose(err, [float(r["relative_l1"] or "nan") for r in ref], rtol=2e-6)
            np.testing.assert_array_equal(np.isfinite(a).sum(1), [int(r["cells"]) for r in ref])
            if name != "earlier":
                row = summary[MODEL, window, key]
                np.testing.assert_allclose(
                    median_range(err), [float(row["l1_lower"]), float(row["l1_upper"])], rtol=2e-6
                )
                if key == "exb_turb":
                    np.testing.assert_allclose(a[:, 11] / b[:, 11], flux[window], rtol=2e-8)
            errors[key, name] = err
    return ids, curves, errors, flux


def histories(ids):
    records = read(HERE / "traces.csv")
    checks = index(
        (r for r in read(PHYS / "cold-validity.csv") if r["model"] == "deep"),
        "run",
        "window",
        "field",
    )
    grid = index(
        (r for r in read(PHYS / "violations.csv") if r["model"] == MODEL and r["window"] == "tail"),
        "run",
        "field",
    )
    if set(ids) != {r["run"] for r in records}:
        raise ValueError("Trace panel changed")
    traces, rates = [], []
    for sid in ids:
        group = [r for r in records if r["run"] == sid]
        last = int(checks[sid, "trajectory", "ne"]["last"])
        left = np.arange(0, last, 20)
        np.testing.assert_array_equal([int(r["first"]) for r in group], left + 1)
        np.testing.assert_array_equal([int(r["last"]) for r in group], np.minimum(left + 20, last))
        (switch,) = {int(r["switch_frame"]) for r in group}
        if not 0 < switch <= last:
            raise ValueError("Invalid revision marker")
        traces.append(
            {k: np.array([float(r[k] or "nan") for r in group]) for k in group[0] if k != "run"}
        )
        per_run = []
        for k in FIELDS:
            counts = traces[-1][f"invalid_{k}"]
            limit = float(grid[sid, k]["limit"])
            fractions = [counts[:5].sum() / (100 * 13824)]
            for window, frames in (("trajectory", last), ("tail", 100)):
                r = checks[sid, window, k]
                n = counts.sum() if window == "trajectory" else int(grid[sid, k]["invalid"])
                fraction = n / (frames * 13824)
                if (
                    int(r["observed"]) != frames
                    or int(r["invalid"]) != n
                    or r["complete"] != "1"
                    or (fraction > limit) != bool(int(r["grid_fail"]))
                ):
                    raise ValueError("Changed cold validity counts")
                fractions.append(fraction)
            per_run.append(np.array(fractions) / limit)
        rates.append(per_run)
    return traces, np.array(rates).transpose(2, 0, 1)
