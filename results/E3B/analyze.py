"""Summarize an audited E3B panel. Do not replay the network or use pointwise late loss."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from forecast.data import GRID
from forecast.exports import cohort, digest, verify_file
from freerun import inputs, setup, startup
from freerun.startup_metrics import INTERIOR, METRICS, TRACE, B

from e0 import reference

HERE = Path(__file__).parent
SITES = {5: "edge", 12: "separatrix", 26: "SOL"}
STARTS = tuple(startup.STARTS)
VIEWS = ("A", "B", *STARTS)


def read(path):
    return json.loads(path.read_bytes())


def write(path, rows):
    def cell(x):
        if isinstance(x, (float, np.floating)):
            return f"{x:.9g}" if np.isfinite(x) else ""
        return x

    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: cell(v) for k, v in r.items()})


def bins(trace, first):
    """Fixed right-closed 20 µs bins. Discard partial bins, not individual samples."""
    times = np.arange(10, 501, 10)
    out = np.full((len(times), 3, len(TRACE) + 1), np.nan)
    for i, t in enumerate(times):
        left, right = t - 9 - first, t + 1 - first
        if left >= 0 and right <= len(trace):
            x = trace[left:right]
            out[i, :, :-1] = x.mean(axis=0)
            n = x[:, :, TRACE.index("ne")]
            rms = x[:, :, TRACE.index("ne_rms")]
            ok = np.all(n > 0, axis=0)
            out[i, ok, -1] = (rms[:, ok] / n[:, ok]).mean(axis=0)
    return out


def onset(values, threshold):
    valid = np.flatnonzero(np.isfinite(values))
    if len(valid) < 2 or not (np.isfinite(threshold) and threshold > 0):
        return None, "undefined"
    active = values >= threshold
    crossings = np.flatnonzero(active[1:] & active[:-1])
    if not len(crossings):
        return None, "not_reached" if valid[-1] == len(values) - 1 else "truncated"
    i = int(crossings[0])
    return 20 * (1 + i), "left_censored" if i == valid[0] else "crossed"


def startup_rows(case, z, records):
    target = z["truth_trace"][B]
    threshold = 0.5 * (target[:, :, TRACE.index("ne_rms")] / target[:, :, TRACE.index("ne")]).mean(
        axis=0
    )
    curves, starts = [], []
    for name in ("truth", *STARTS):
        first = 0 if name == "truth" else records[name]["first"]
        observed = z[name + "_trace"]
        values = bins(observed, first)
        # Exclude precisely the same incomplete startup and terminal bins from Gkeyll.
        compare = bins(z["truth_trace"][first : first + len(observed)], first)
        for i, site in enumerate(SITES.values()):
            v = values[:, i, -1]
            model, status = onset(v, threshold[i])
            baseline, ref_status = onset(compare[:, i, -1], threshold[i])
            lag = model - baseline if status == ref_status == "crossed" else None
            quiet = int(np.all(v[-2:] < threshold[i])) if np.isfinite(v[-2:]).all() else None
            starts.append(
                {
                    "run": case.sid,
                    "start": name,
                    "site": site,
                    "threshold": threshold[i],
                    "gkeyll_us": baseline,
                    "reference_status": ref_status,
                    "crossing_us": model,
                    "status": status,
                    "lag_us": lag,
                    "delayed": int(lag >= 40) if lag is not None else None,
                    "quiet": quiet,
                }
            )
            for k, vector in enumerate(values[:, i]):
                curves.append(
                    {
                        "run": case.sid,
                        "start": name,
                        "site": site,
                        "end_us": 20 * (k + 1),
                        **dict(zip((*TRACE, "relative_ne_rms"), vector, strict=True)),
                    }
                )
    return starts, curves


def validity(case, z, records, rules):
    """Check the frozen grid and plane criteria before interpreting any profiles."""
    for name, r in records.items():
        first = r["first"]
        grid = z[name + "_grid"]
        mid = z[name + "_mid"]
        if len(grid) != r["last"] - first + 1 or first != startup.STARTS[name][-1] + 1:
            raise ValueError("Wrong forecast support")
        checks = set()
        for scope, sl in [
            ("full", slice(None)),
            ("through_1ms", slice(0, 501 - first)),
            ("primary", slice(B.start - first, B.stop - first)),
        ]:
            if scope == "primary" and r["failure"]:
                continue
            n = len(grid[sl])
            if not n:
                continue
            counts = grid[sl].sum(axis=0)
            sites = mid[sl].sum(axis=0)
            if scope == "primary":
                if n != 100 or not np.array_equal(
                    sites, z[name + "_invalid"][:, np.array(list(SITES)) - 1]
                ):
                    raise ValueError("Inconsistent primary window")
                if np.any(sites.sum(axis=1) > rules["plane_count_limit"]):
                    checks.add("midplane")
            total = int(np.prod(GRID)) * n
            fail = counts / total > rules["grid_fraction_limit"]
            if fail.any() and scope != "through_1ms":
                checks.add("grid" if scope == "full" else "window_grid")
            for i, channel in enumerate(reference.POSITIVE):
                yield {
                    "run": case.sid,
                    "start": name,
                    "scope": scope,
                    "frames": n,
                    "channel": channel,
                    "grid_samples": total,
                    "grid_count": counts[i],
                    "over_limit": int(fail[i]),
                    "samples_per_site": n * GRID[1],
                    **dict(zip(SITES.values(), sites[i], strict=True)),
                }
        if set(r["violations"]) != checks:
            raise ValueError("Validity record mismatch")


def plane_counts(case, z):
    for view in VIEWS:
        if view + "_invalid" not in z:
            continue
        for i, cell in enumerate(INTERIOR):
            yield {
                "run": case.sid,
                "view": view,
                "cell": cell,
                "site": SITES.get(cell, ""),
                **dict(zip(reference.POSITIVE, z[view + "_invalid"][:, i], strict=True)),
            }


def outcomes(case, z, records):
    for name, r in records.items():
        q = z[name + "_grid"]
        hits = np.flatnonzero(np.any(q, axis=1))
        yield {
            "run": case.sid,
            "kappa": case.kappa,
            "delta": case.delta,
            "power_MW": case.power,
            "start": name,
            "predictions": r["steps"],
            "last_valid_us": 2 * r["last"],
            "last_archived_us": 2 * int(z["frame"][-1]),
            "failure": r["failure"],
            "failure_us": 2 * (r["last"] + 1) if r["failure"] else None,
            "first_nonpositive_us": 2 * (r["first"] + int(hits[0])) if len(hits) else None,
            "violations": ";".join(r["violations"]),
            "seconds": r["seconds"],
            "revision_switch_500": int(z["revision"][499] != z["revision"][500]),
            "step500_gkeyll": float(z["truth_step500"]),
            "step500_pred": float(z[name + "_step500"]) if name + "_step500" in z else None,
            **dict(zip(reference.POSITIVE, q.sum(axis=0), strict=True)),
        }


def profiles(case, z):
    for j, cell in enumerate(INTERIOR):
        for i, key in enumerate(METRICS):
            row = {
                "run": case.sid,
                "kappa": case.kappa,
                "delta": case.delta,
                "power_MW": case.power,
                "metric": key,
                "cell": cell,
                "site": SITES.get(cell, ""),
                "x_cm": (cell + 0.5) / 3 - 4,
            }
            for view in VIEWS:
                available = view + "_values" in z
                row[view] = z[view + "_values"][i, j] if available else np.nan
                short, drift = z[view + "_flags"][i, j] if available else (True, False)
                defined = np.isfinite(row[view])
                row[view + "_se"] = z[view + "_se"][i, j] if defined else np.nan
                row[view + "_undersampled"] = int(short) if defined else None
                row[view + "_drift"] = int(drift) if defined else None
                if view in STARTS:
                    row[view + "_input"] = z[view + "_input"][i, j]
            yield row


def contrasts(rows):
    pairs = {}
    for r in rows:
        key = (r["kappa"], abs(r["delta"]), r["power_MW"], r["cell"], r["metric"])
        sign = np.sign(r["delta"])
        if sign == 0 or sign in pairs.setdefault(key, {}):
            raise ValueError("Duplicate shape or missing sign")
        pairs[key][sign] = r
    for (kappa, tri, power, cell, key), group in sorted(pairs.items()):
        if set(group) != {1, -1}:
            raise ValueError("Unpaired shape")
        p, m = group[1], group[-1]
        row = {
            "kappa": kappa,
            "abs_delta": tri,
            "power_MW": power,
            "metric": key,
            "cell": cell,
            "site": p["site"],
            "x_cm": p["x_cm"],
        }
        for view in VIEWS:
            row[view] = p[view] - m[view]
            row[view + "_se"] = np.hypot(p[view + "_se"], m[view + "_se"])
            for field in ("_drift", "_undersampled"):
                flags = (p[view + field], m[view + field])
                row[view + field] = None if None in flags else max(flags)
            if view in STARTS:
                row[view + "_input"] = p[view + "_input"] - m[view + "_input"]
        row["sign_change"] = (
            int(np.sign(row["A"]) != np.sign(row["B"]))
            if np.isfinite([row["A"], row["B"]]).all()
            else None
        )
        row["resolved"] = int(
            row["sign_change"] == 0 and row["B_undersampled"] == 0 and abs(row["B"]) > 2 * row["B_se"]
        )
        yield row


def summary(rows, kind):
    """Common support within each comparison. Never silently change the denominator."""
    for metric in METRICS:
        for site in (*SITES.values(), "pooled"):
            all_rows = [
                r
                for r in rows
                if r["metric"] == metric and r["site"] and (site == "pooled" or r["site"] == site)
            ]
            for group in ("both", 1.2, 1.8):
                sample = [r for r in all_rows if group == "both" or r["kappa"] == group]
                shared = np.array(
                    [np.isfinite([r[k] for k in VIEWS]).all() for r in sample], dtype=bool
                )
                for name in STARTS:
                    b, a, c, u = [
                        np.array([r[k] for r in sample]) for k in ("B", "A", name, name + "_input")
                    ]
                    common = np.isfinite(b) & np.isfinite(a) & np.isfinite(c)
                    input_ok = common & np.isfinite(u)
                    err = abs(c - b)

                    def quant(v, mask=common):
                        return np.percentile(v[mask], [50, 90]) if mask.any() else (np.nan, np.nan)

                    result = {
                        "kind": kind,
                        "metric": metric,
                        "site": site,
                        "kappa": group,
                        "start": name,
                        "total": len(sample),
                        "support": int(common.sum()),
                        "input_support": int(input_ok.sum()),
                        "all_starts_support": int(shared.sum()),
                        "drift_B": sum(r["B_drift"] == 1 for r in sample),
                        "drift_model": sum(r[name + "_drift"] == 1 for r in sample),
                        "undersampled_B": sum(r["B_undersampled"] == 1 for r in sample),
                        "undersampled_model": sum(r[name + "_undersampled"] == 1 for r in sample),
                    }
                    for key, v, mask in [
                        ("model", err, common),
                        ("earlier", abs(a - b), common),
                        ("input", abs(u - b), input_ok),
                        ("model_vs_input", err, input_ok),
                        ("model_shared", err, shared),
                        ("earlier_shared", abs(a - b), shared),
                    ]:
                        result[key + "_median"], result[key + "_p90"] = quant(v, mask)
                    result["bias"] = quant(c - b)[0]
                    result["wins_A"] = int(((err < abs(a - b)) & common).sum())
                    result["wins_input"] = int(((err < abs(u - b)) & input_ok).sum())
                    sign = np.sign(c) == np.sign(b)
                    result["sign"] = int((sign & common).sum())
                    if kind == "contrast":
                        result["zero_median"], result["zero_p90"] = quant(abs(b))
                        result["wins_zero"] = int(((err < abs(b)) & common).sum())
                        resolved = common & np.array([r["resolved"] for r in sample], dtype=bool)
                        result["resolved"] = int(resolved.sum())
                        result["resolved_sign"] = int((sign & resolved).sum())
                        result["resolved_wins_zero"] = int(((err < abs(b)) & resolved).sum())
                        result["resolved_wins_A"] = int(((err < abs(a - b)) & resolved).sum())
                        result["resolved_input_support"] = int((resolved & input_ok).sum())
                        result["resolved_wins_input"] = int(
                            ((err < abs(u - b)) & resolved & input_ok).sum()
                        )
                        result["zero_shared_median"], result["zero_shared_p90"] = quant(abs(b), shared)
                        result["shared_sign"] = int((sign & shared).sum())
                    yield result


def export(path, dest=HERE):
    rules = setup.frozen()
    marker = read(path / "complete.json")
    index = read(path / "index.json")
    if (
        marker["status"] != "complete"
        or marker["revision"] != "c1637fcf0a7935e79e43f385b2d8102afc34bc49"
        or index["experiment"] != "E3B"
        or index["checkpoint"] != startup.MODEL
        or index["starts"] != {k: list(v) for k, v in startup.STARTS.items()}
        or set(marker["files"]) != set(startup.outputs())
        or digest(path / "index.json") != marker["files"]["index.json"]["sha256"]
        or index["setup"] != digest(setup.FREEZE)
        or index["sha256"] != inputs.endpoints()[startup.MODEL]["sha256"]
    ):
        raise ValueError("Wrong panel")
    results = []
    curves = []
    crossings = []
    profiles_all = []
    initial, counts, planes, profiles0 = [], [], [], []
    for case in cohort("validation"):
        records = {k: index["trajectories"][k + "/" + case.sid + ".npz"] for k in STARTS}
        key = "metrics/" + case.sid + ".npz"
        q = marker["files"][key]
        verify_file(path / key, {"bytes": q["size"], "sha256": q["sha256"]})
        with np.load(path / key, allow_pickle=False) as archive:
            z = {k: archive[k] for k in archive.files}
        if str(z["sid"]) != case.sid or tuple(z["metrics"]) != METRICS or tuple(z["channels"]) != TRACE:
            raise ValueError("Unexpected identity or diagnostics")
        counts.extend(validity(case, z, records, rules))
        planes.extend(plane_counts(case, z))
        results.extend(outcomes(case, z, records))
        profiles_all.extend(profiles(case, z))
        a, b = startup_rows(case, z, records)
        crossings.extend(a)
        curves.extend(b)
        errors = np.max(np.abs(z["initial"] / z["deck"] - 1), axis=1)
        profiles0.append(z["initial"])
        initial.append(
            {
                "run": case.sid,
                **dict(zip(("ne_error", "Te_error", "Ti_error"), errors, strict=True)),
                "max_ue": z["initial_u_max"][0],
                "max_ui": z["initial_u_max"][1],
                "max_phi": float(z["initial_phi_max"]),
                "max_ne_y_rms": z["initial_y_rms_max"][0],
            }
        )
    reference0 = np.mean(profiles0, axis=0)
    for row, x in zip(initial, profiles0, strict=True):
        for name, value in zip(
            ("ne", "Te", "Ti"), np.max(abs(x / reference0 - 1), axis=1), strict=True
        ):
            row[name + "_vs_panel"] = value
    paired = list(contrasts(profiles_all))
    if len(results) != 48 or len(profiles_all) != 16 * 34 * 15 or len(paired) != 8 * 34 * 15:
        raise ValueError("Panel count")
    for name, rows in [
        ("outcomes", results),
        ("validity", counts),
        ("midplane", planes),
        ("initial", initial),
        ("growth", crossings),
        ("traces", curves),
        ("profiles", profiles_all),
        ("contrasts", paired),
        ("profile-errors", list(summary(profiles_all, "profile"))),
        ("contrast-errors", list(summary(paired, "contrast"))),
    ]:
        write(dest / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    export(parser.parse_args().evidence)
