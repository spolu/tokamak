"""E3-3 · Fig. 11 analogue for the existing FAFT zero-shift XL 1M replay."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from forecast import data
from forecast.exports import REFERENCE, cohort, digest, verify_file
from freerun import inputs, radial, runner, setup

from e0 import moment9, reference

HERE = Path(__file__).parent
MODEL = "faft-zero-xl-1m"
RECEIPT = "82c8868f59e5e83241e2d639a64e3e399db3952bacfd0a37c858e7986acb70e3"
SITES = {5: "edge", 12: "separatrix", 26: "SOL"}
INTERIOR = np.arange(1, data.GRID[0] - 1)
N = inputs.STEPS


def read(path):
    return json.loads(path.read_bytes())


def replay(path, files, case, marker, frame, time_s, revision, scales):
    q = files[f"{MODEL}/{case.sid}.npz"]
    verify_file(path, {"bytes": q["size"], "sha256": q["sha256"]})
    start = inputs.origin(frame, time_s, revision)
    with np.load(path, allow_pickle=False) as rec:
        fields = rec["standardized"]
        if (
            str(rec["checkpoint"]) != MODEL
            or str(rec["sha256"]) != inputs.endpoints()[MODEL]["sha256"]
            or str(rec["marker"]) != marker
            or str(rec["sid"]) != case.sid
            or rec["origin"] != frame[start]
            or rec["origin_s"] != time_s[start]
            or not np.array_equal(rec["frame"], frame[-N:])
            or not np.array_equal(rec["time_s"], time_s[-N:])
            or fields.shape != (N, 9, *data.GRID)
            or fields.dtype != np.float32
            or str(rec["failure"])
            or int(rec["failed_lead"]) != 0
            or any(runner.stop_reason(x) for x in fields)
        ):
            raise ValueError("Unmatched or failed E3-2 trajectory")
    return fields * scales.std[:, None, None, None] + scales.mean[:, None, None, None]


def check_baseline(est, sites, baseline, side):
    for i, site in enumerate(sites):
        ref = baseline["pair"][site][side]
        expected = {k: ref[k] for k in ("ne", "Te", "Ti", "Gammae", "Gammai", "Qe", "Qi")}
        expected.update(ne_rel=ref["ne_rms"] / ref["ne"], phi_rel=ref["phi_rms"] / ref["Te"])
        for k, v in expected.items():
            np.testing.assert_allclose(est[k][i], v, rtol=1e-10, atol=0)


def native_tail(full, case, marker, time_s):
    run = data.load(full, case)
    if run.marker_sha256 != marker or not np.array_equal(run.time_s, time_s):
        raise ValueError("Wrong full export")
    return run.fields[-2 * N :]


def compare(
    case, receipts, full, predictions, files, scales, baseline, *, extra=False, load=native_tail
):
    path = receipts / case.prefix
    marker = inputs.inspect(receipts, case)[0]
    frame, time_s, revision = data.clock(*(read(path / k / "index.json") for k in ("core", "extended")))
    if marker != baseline["marker"] or frame[-N - 1] != baseline["origin"]:
        raise ValueError("Baseline identity")
    prediction = replay(
        predictions / case.sid / "replay.npz", files, case, marker, frame, time_s, revision, scales
    )
    with np.load(path / "core/geometry.npz", allow_pickle=False) as g:
        geometry = {k: g[k] for k in ("x", "y", "z", "jacobgeo", "bmag", "b_i")}
    ix, iz = reference.midplane(geometry["x"], geometry["z"])
    if list(ix) != list(SITES) or iz != 8:
        raise ValueError("Unexpected midplane")
    # The original comparison covers 1 MW in full plus three sites at every power.
    # Supplementary profiles use exactly the same windows and estimator.
    detailed = extra or case.power == 1.0
    indices = INTERIOR if detailed else ix
    sites = np.searchsorted(indices, ix)
    with np.load(path / REFERENCE, allow_pickle=False) as ref:
        if detailed:
            native = load(full, case, marker, time_s)
            if native.shape != (2 * N, 9, *data.GRID) or native.dtype != np.float32:
                raise ValueError("Wrong native window")
            truth = radial.midplane(native, geometry, indices)
            del native
            np.testing.assert_array_equal(truth.fields[:, :, sites], ref["moment9"])
            np.testing.assert_allclose(truth.exb[:, sites], ref["exb_x"], rtol=1e-12, atol=0)
            np.testing.assert_allclose(truth.grad_b[sites], ref["grad_b_x"], rtol=1e-12, atol=0)
        else:
            truth = radial.Plane(ref["moment9"], ref["exb_x"], ref["grad_b_x"], ref["weight"])
    pred = radial.midplane(prediction, geometry, indices)
    np.testing.assert_allclose(truth.weight, pred.weight, rtol=1e-12, atol=0)
    edges = geometry["x"]
    centers = 0.5 * (edges[indices] + edges[indices + 1]) - 0.04
    rows, counts = [], []
    for side, sl in (("A", slice(0, N)), ("B", slice(N, 2 * N)), ("C", None)):
        panel = (
            pred
            if sl is None
            else radial.Plane(truth.fields[sl], truth.exb[sl], truth.grad_b, truth.weight)
        )
        est, se, quality, invalid = radial.window(panel)
        if side != "C":
            check_baseline({k: v[sites] for k, v in est.items()}, SITES.values(), baseline, side)
        for j, index in enumerate(indices):
            common = {
                "run": case.sid,
                "kappa": case.kappa,
                "delta": case.delta,
                "power_MW": case.power,
                "cell": index,
                "x_cm": round(100 * centers[j], 6),
                "site": SITES.get(index, ""),
                "window": side,
            }
            counts.append({**common, **dict(zip(reference.POSITIVE, invalid[:, j], strict=True))})
            for k, v in est.items():
                short, drift = quality[k][j]
                rows.append(
                    dict(
                        **common,
                        metric=k,
                        value=v[j],
                        block_se="" if short else se[k][j],
                        short=int(short),
                        drift=int(drift),
                    )
                )
    # The four frames available at initialization already encode the shape. Repeat
    # those four equally often as a no-evolution baseline, not a second forecast.
    visible = slice(N - inputs.HISTORY, N)
    vx = truth.exb[visible]
    sample = moment9.diagnostics(truth.fields[visible], vx, truth.grad_b)
    initial = radial.statistics(sample, vx, truth.weight)
    context = {
        (case.sid, i, k): values[j] for j, i in enumerate(indices) for k, values in initial.items()
    }
    return rows, counts, context


def shaping(rows, context):
    """Positive minus negative triangularity. Never pair different powers or elongations."""
    pairs = {}
    for r in rows:
        k = (r["kappa"], abs(r["delta"]), r["power_MW"], r["cell"], r["metric"])
        slot = (int(np.sign(r["delta"])), r["window"])
        pair = pairs.setdefault(k, {})
        if not slot[0] or slot in pair:
            raise ValueError("Duplicate or unsigned shape")
        pair[slot] = r
    for (kappa, magnitude, power, cell, metric), group in sorted(pairs.items()):
        if set(group) != {(s, w) for s in (-1, 1) for w in "ABC"}:
            raise ValueError("Incomplete shape pair")
        pos, neg = group[1, "B"], group[-1, "B"]
        for s in (-1, 1):
            if len({group[s, w]["run"] for w in "ABC"}) != 1:
                raise ValueError("Different runs in a window pair")
        delta = {w: group[1, w]["value"] - group[-1, w]["value"] for w in "ABC"}
        f = context[pos["run"], cell, metric] - context[neg["run"], cell, metric]
        yield {
            "kappa": kappa,
            "abs_delta": magnitude,
            "power_MW": power,
            "cell": cell,
            "x_cm": pos["x_cm"],
            "site": pos["site"],
            "metric": metric,
            **delta,
            "input4": f,
            "abs_err_A": abs(delta["A"] - delta["B"]),
            "abs_err_C": abs(delta["C"] - delta["B"]),
            "abs_err_input4": abs(f - delta["B"]),
            "drift_any": int(any(v["drift"] for v in group.values())),
            "short_any": int(any(v["short"] for v in group.values())),
        }


def summarize(rows):
    """Signed within-window statistics first. Compare matched runs before reducing errors."""
    lookup = {(r["metric"], r["site"], r["window"], r["run"]): r for r in rows if r["site"]}
    runs = [c.sid for c in cohort("validation")]
    for k in sorted({r["metric"] for r in rows}):
        for site in SITES.values():
            triple = [[lookup[k, site, side, sid] for sid in runs] for side in "ABC"]
            a, b, c = np.array([[r["value"] for r in block] for block in triple])
            ab, cb = np.abs(a - b), np.abs(c - b)
            yield {
                "metric": k,
                "site": site,
                "runs": len(runs),
                "median_A": np.median(a),
                "median_B": np.median(b),
                "median_C": np.median(c),
                "signed_bias": np.median(c - b),
                "median_abs_AB": np.median(ab),
                "p90_abs_AB": np.percentile(ab, 90),
                "median_abs_CB": np.median(cb),
                "p90_abs_CB": np.percentile(cb, 90),
                "within_AB": int(np.sum(cb <= ab)),
                "same_sign": int(np.sum(np.sign(c) == np.sign(b))),
                "same_sign_AB": int(np.sum(np.sign(a) == np.sign(b))),
                "short_any": sum(any(r["short"] for r in group) for group in zip(*triple, strict=True)),
                "drift_any": sum(any(r["drift"] for r in group) for group in zip(*triple, strict=True)),
            }


def write(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{x:.10g}" if isinstance(x, float) else x for k, x in r.items()})


def export(receipts, full, predictions, evidence, *, extra=False, load=native_tail):
    setup.frozen()
    if digest(evidence / "complete.json") != RECEIPT:
        raise ValueError("E3-2 evidence changed")
    files = read(evidence / "complete.json")["files"]
    if digest(evidence / "baseline.json") != files["baseline.json"]["sha256"]:
        raise ValueError("E3-2 reference changed")
    baseline = read(evidence / "baseline.json")
    scales = inputs.prepare(receipts).scales.fields
    rows, counts, context = [], [], {}
    for case in cohort("validation"):
        if extra and case.power == 1.0:
            continue
        result, invalid, initial = compare(
            case,
            receipts,
            full,
            predictions,
            files,
            scales,
            baseline[case.sid],
            extra=extra,
            load=load,
        )
        rows.extend(result)
        counts.extend(invalid)
        context.update(initial)
    if extra:
        for power in (0.1, 0.5, 5.0):
            group = [r for r in rows if r["power_MW"] == power]
            audit = [r for r in counts if r["power_MW"] == power]
            if len(audit) != 4 * 34 * 3 or len(group) != 15 * len(audit):
                raise ValueError("Incomplete power panel")
            dest = HERE / "profiles" / f"{power:g}MW"
            dest.mkdir(parents=True, exist_ok=True)
            write(dest / "fig11.csv", group)
            write(dest / "fig11-validity.csv", audit)
        return
    if len(counts) != 3 * (4 * 34 + 12 * 3) or len(rows) != len(counts) * 15:
        raise ValueError("Incomplete comparison")
    differences = list(shaping(rows, context))
    if len(differences) != len(rows) // 6:
        raise ValueError("Missing shape contrasts")
    write(HERE / "shaping.csv", differences)
    write(HERE / "fig11.csv", rows)
    write(HERE / "fig11-validity.csv", counts)
    write(HERE / "fig11-summary.csv", list(summarize(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("receipts", "full", "predictions", "evidence"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--extra", action="store_true", help="Extend radial profiles to 0.1, 0.5 and 5 MW"
    )
    export(**vars(parser.parse_args()))
