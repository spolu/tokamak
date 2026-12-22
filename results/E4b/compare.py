"""E4b paired shaping statistics. Requires the verified terminal panel, never reruns inference."""

import argparse
from pathlib import Path

import numpy as np
from forecast.exports import cohort, verify_file
from freerun import fidelity, inputs, score, setup
from freerun import startup_metrics as sm
from nullstart import replay

from e0 import reference

from ..E3B.analyze import SITES, bins, onset, read, write

HERE = Path(__file__).parent
WINDOWS = ("age", "tail", "warm")
VIEWS = ("A", "B", "original", "trained")


def warm_control(case, receipts, full, panel, marker, proof, predictions, files):
    """Use the already verified E3-2 trajectory, not another warm inference."""
    run = fidelity.window(receipts, full, case, marker, proof)
    key = f"{replay.ORIGINAL}/{case.sid}.npz"
    meta = files[key]
    verify_file(predictions / key, {"bytes": meta["size"], "sha256": meta["sha256"]})
    with np.load(predictions / key, allow_pickle=False) as rec:
        y, failure = score.unpack(rec, run, replay.ORIGINAL)
    if failure:
        raise ValueError("Unexpected warm control failure")
    with np.load(receipts / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
        geo = {k: g[k] for k in ("x", "y", "z", "bmag", "b_i", "jacobgeo")}
    scale = panel.scales.fields
    x = y * scale.std[:, None, None, None] + scale.mean[:, None, None, None]
    result = {}
    replay.add_profile(result, "warm_control", x, geo)
    replay.add_profile(result, "tail_A", run.fields[-200:-100], geo)
    replay.add_profile(result, "tail_B", run.fields[-100:], geo)
    replay.add_profile(result, "four", run.fields[-104:-100], geo, history=True)
    return result


def profiles(case, z, window):
    views = {
        "age": ("A", "B", "original", "trained"),
        "tail": ("tail_A", "tail_B", "tail_original", "tail_trained"),
        "warm": ("tail_A", "tail_B", "warm_control", "tail_warm"),
    }[window]
    baseline = z["four_values" if window == "warm" else "initial_input"]
    for i, metric in enumerate(sm.METRICS):
        for j, cell in enumerate(sm.INTERIOR):
            row = {
                "window": window,
                "run": case.sid,
                "kappa": case.kappa,
                "delta": case.delta,
                "power_MW": case.power,
                "metric": metric,
                "cell": cell,
                "site": SITES.get(cell, ""),
                "x_cm": (cell + 0.5) / 3 - 4,
                "input": baseline[i, j],
            }
            for name, key in zip(VIEWS, views, strict=True):
                available = key + "_values" in z
                value = z[key + "_values"][i, j] if available else np.nan
                ok = np.isfinite(value)
                row[name] = value
                row[name + "_se"] = z[key + "_se"][i, j] if ok else np.nan
                for idx, flag in enumerate(("_short", "_drift")):
                    row[name + flag] = int(z[key + "_flags"][i, j, idx]) if ok else None
            yield row


def contrasts(rows):
    pairs = {}
    for r in rows:
        k = r["window"], r["kappa"], abs(r["delta"]), r["power_MW"], r["metric"], r["cell"]
        sign = int(np.sign(r["delta"]))
        if sign == 0 or sign in pairs.setdefault(k, {}):
            raise ValueError("Duplicate or unsigned shape")
        pairs[k][sign] = r
    for k, pair in sorted(pairs.items()):
        if pair.keys() != {-1, 1}:
            raise ValueError("Missing shape partner")
        p, m = pair[1], pair[-1]
        if p["run"] == m["run"]:
            raise ValueError("Same run on both sides")
        result = {
            field: p[field]
            for field in ("window", "kappa", "power_MW", "metric", "cell", "site", "x_cm")
        }
        result["abs_delta"] = k[2]
        result["input"] = p["input"] - m["input"]
        for name in VIEWS:
            result[name] = p[name] - m[name]
            result[name + "_se"] = np.hypot(p[name + "_se"], m[name + "_se"])
            for flag in ("_short", "_drift"):
                values = p[name + flag], m[name + flag]
                result[name + flag] = None if None in values else max(values)
        resolved = (
            np.isfinite([result["A"], result["B"], result["B_se"]]).all()
            and np.sign(result["A"]) == np.sign(result["B"])
            and result["B_short"] == 0
            and abs(result["B"]) > 2 * result["B_se"]
        )
        result["resolved"] = int(resolved)
        yield result


def summary(sample, *, contrast):
    """Both models, A and B on identical support. Input may be undefined for constant I."""
    if not sample:
        raise ValueError("No comparison")
    arrays = {key: np.array([r[key] for r in sample]) for key in (*VIEWS, "input")}
    b = arrays["B"]
    shared = np.isfinite([arrays[k] for k in VIEWS]).all(axis=0)
    input_ok = shared & np.isfinite(arrays["input"])
    resolved = shared & np.array([bool(r.get("resolved")) for r in sample])
    result = {
        "total": len(b),
        "support": int(shared.sum()),
        "input_support": int(input_ok.sum()),
        "resolved": int(resolved.sum()) if contrast else None,
    }

    def quant(name, values, support):
        q = np.quantile(values[support], [0.5, 0.9]) if support.any() else (np.nan, np.nan)
        result[name + "_median"], result[name + "_p90"] = q

    def median(values):
        return np.median(values[shared]) if shared.any() else np.nan

    if contrast:
        quant("zero", abs(b), shared)
    quant("input", abs(arrays["input"] - b), input_ok)
    for name in VIEWS:
        x = arrays[name]
        result[name + "_median"] = median(x)
        result[name + "_defined"] = int(np.isfinite(x).sum())
        for flag in ("_short", "_drift"):
            result[name + flag] = sum(r[name + flag] == 1 for r in sample)
        if name == "B":
            continue
        err = abs(x - b)
        quant(name + "_error", err, shared)
        result[name + "_bias"] = median(x - b)
        same = np.sign(x) == np.sign(b)
        result[name + "_sign"] = int((same & shared).sum())
        result[name + "_below"] = int(((x < b) & shared).sum())
        if name in replay.COLD:
            quant(name + "_vs_input", err, input_ok)
            result[name + "_wins_input"] = int(((err < abs(arrays["input"] - b)) & input_ok).sum())
            result[name + "_wins_A"] = int(((err < abs(arrays["A"] - b)) & shared).sum())
            if contrast:
                result[name + "_wins_zero"] = int(((err < abs(b)) & shared).sum())
                result[name + "_resolved_sign"] = int((same & resolved).sum())
    diff = abs(arrays["trained"] - b) - abs(arrays["original"] - b)
    result["paired_delta_error"] = median(diff)
    result["trained_wins"] = int(((diff < 0) & shared).sum())
    result["ties"] = int(((diff == 0) & shared).sum())
    return result


def summarize(rows, *, contrast):
    index = {}
    for r in rows:
        if r["site"]:
            for site in ("pooled", r["site"]):
                for group in ("both", str(r["kappa"])):
                    index.setdefault((r["window"], r["metric"], site, group), []).append(r)
    for (window, metric, site, group), sample in sorted(index.items()):
        n = (8 if contrast else 16) * (3 if site == "pooled" else 1)
        if len(sample) != (n if group == "both" else n // 2):
            raise ValueError("Unexpected statistical support")
        yield {
            "window": window,
            "metric": metric,
            "site": site,
            "kappa": group,
            **summary(sample, contrast=contrast),
        }


def startup(case, z, index, limits):
    ref = z["truth_trace"][sm.B]
    threshold = 0.5 * (ref[:, :, sm.TRACE.index("ne_rms")] / ref[:, :, sm.TRACE.index("ne")]).mean(
        axis=0
    )
    traces, growth, validity = [], [], []
    for name in ("truth", *replay.COLD):
        truth = name == "truth"
        n = len(z[name + "_trace"])
        if not truth:
            info = index[name]
            if n != info["last"] or info["first"] != 1:
                raise ValueError("Startup support mismatch")
            for period, sl in [
                ("age", slice(399, 499)),
                ("tail", slice(len(z["frame"]) - 101, len(z["frame"]) - 1)),
                ("trajectory", slice(0, n)),
            ]:
                counts = z[name + "_grid"][sl].sum(axis=0)
                mid = z[name + "_mid"][sl].sum(axis=(0, 2))
                observed = len(z[name + "_grid"][sl])
                complete = not info["failure"] and (observed == 100 or period == "trajectory")
                for j, field in enumerate(reference.POSITIVE):
                    frac = counts[j] / (np.prod(replay.GRID) * observed) if observed else np.nan
                    validity.append(
                        {
                            "run": case.sid,
                            "model": name,
                            "window": period,
                            "field": field,
                            "last": n,
                            "failure": info["failure"],
                            "observed": observed,
                            "complete": int(complete),
                            "invalid": counts[j],
                            "fraction": frac,
                            "grid_fail": int(frac > limits["grid_fraction_limit"][j])
                            if complete
                            else None,
                            "midplane": mid[j],
                            "plane_fail": int(mid[j] > limits["plane_count_limit"][j])
                            if complete and period != "trajectory"
                            else None,
                        }
                    )
        values = bins(z[name + "_trace"], 0 if truth else 1)
        for j, site in enumerate(SITES.values()):
            x = values[:, j, -1]
            cross, status = onset(x, threshold[j])
            growth.append(
                {
                    "run": case.sid,
                    "model": name,
                    "site": site,
                    "threshold": threshold[j],
                    "first_us": cross,
                    "status": status,
                    "quiet": int((x[-2:] < threshold[j]).all()) if np.isfinite(x[-2:]).all() else None,
                }
            )
            for i, v in enumerate(values[:, j]):
                traces.append(
                    {
                        "run": case.sid,
                        "model": name,
                        "site": site,
                        "end_us": (i + 1) * 20,
                        **dict(zip((*sm.TRACE, "ne_rel"), v, strict=True)),
                    }
                )
    return traces, growth, validity


def export(receipts, full, predictions, evidence, job, dest, *, cached=False):
    limits = setup.frozen()
    files, _, _ = fidelity.evidence(evidence)
    panel = inputs.prepare(receipts)
    cases = cohort("validation")
    proofs = fidelity.tails(full, cases) if cached else {}
    marker = read(job / "complete.json")
    data = job / "evidence"
    if (
        marker["status"] != "complete"
        or marker["steps"] != 100000
        or set(marker["files"]) != set(replay.artifacts())
        or read(job / "results.json")["examples"] != 400000
    ):
        raise ValueError("Incomplete private fit")

    def verified(k):
        m = marker["files"][k]
        verify_file(data / k, {"bytes": m["size"], "sha256": m["sha256"]})
        return data / k

    report = read(verified("comparison.json"))
    if (
        report["experiment"] != "E4b"
        or report["revision"] != marker["revision"]
        or report["models"]
        != {
            "original": [replay.ORIGINAL, inputs.endpoints()[replay.ORIGINAL]["sha256"]],
            "trained": [replay.NEW, marker["files"]["recover/100000.pt"]["sha256"]],
        }
        or report["runs"].keys() != {c.sid for c in cases}
    ):
        raise ValueError("Unmatched endpoint comparison")
    rows, traces, growth, validity = [], [], [], []
    for case, mark in zip(cases, panel.validation, strict=True):
        with np.load(verified(f"metrics/{case.sid}.npz"), allow_pickle=False) as loaded:
            z = dict(loaded)
        if (
            str(z["sid"]) != case.sid
            or str(z["marker"]) != mark
            or tuple(z["metrics"]) != sm.METRICS
            or tuple(z["channels"]) != sm.TRACE
            or not np.array_equal(z["cells"], sm.INTERIOR)
        ):
            raise ValueError("Unexpected metrics schema")
        warm = warm_control(case, receipts, full, panel, mark, proofs.get(case.sid), predictions, files)
        for k, v in warm.items():
            if k.startswith("warm_control_"):
                z[k] = v
            elif v.dtype.kind == "f":
                np.testing.assert_allclose(z[k], v, rtol=1e-8, atol=1e-12, equal_nan=True)
            else:
                np.testing.assert_array_equal(z[k], v)
        for window in WINDOWS:
            rows.extend(profiles(case, z, window))
        t, g, v = startup(case, z, report["runs"][case.sid], limits)
        traces.extend(t)
        growth.extend(g)
        validity.extend(v)
    delta = list(contrasts(rows))
    if len(rows) != 24480 or len(delta) != 12240:
        raise ValueError("Missing profiles")
    dest.mkdir(exist_ok=True, parents=True)
    for name, table in [
        ("profiles", rows),
        ("contrasts", delta),
        ("profile-errors", list(summarize(rows, contrast=False))),
        ("contrast-errors", list(summarize(delta, contrast=True))),
        ("traces", traces),
        ("growth", growth),
        ("validity", validity),
    ]:
        write(dest / (name + ".csv"), table)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("receipts", "full", "predictions", "evidence", "job"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--dest", type=Path, default=HERE)
    cli.add_argument("--cached", action="store_true")
    export(**vars(cli.parse_args()))
