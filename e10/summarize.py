"""Reduce private diagnostics to public statistics. Give each run equal weight."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import cohort

from .ablate import CHECK_OFFSETS, HEAD_OFFSET, TARGET, triples
from .probe import AXES, FIELDS, NULLS, OFFSETS, REGIONS, sensitivity
from .rule import read


def panel(root, offsets):
    read(root / "done.json")
    files = [sorted(root.glob(c.sid + "-*.json")) for c in cohort("pilot")]
    frames = np.asarray([[int(p.stem.split("-")[1]) for p in run] for run in files])
    if not np.array_equal(
        frames + offsets, np.broadcast_to(frames[:, :1] + offsets[0], frames.shape)
    ):
        raise ValueError("Missing or mismatched origins")
    return frames, [[read(p) for p in run] for run in files]


def gather(rows, metric):
    return np.array([[metric(row) for row in run] for run in rows], dtype=np.float64)


def pooled(rows, metric):
    return gather(rows, metric).mean(axis=1)


def probes(rows):
    response = {}
    pulse = {}
    for model in ("initial", "scratch", "h1", "warm"):

        def terms(name, model=model):
            return pooled(rows, lambda r: r[model]["terms"][name])

        measurements = {}
        for k in rows[0][0][model]["terms"]:
            raw = terms(k)
            if k.startswith("shift") or k.endswith("linearity"):
                measurements[k] = np.sqrt(raw[..., 1] / raw[..., 2]).mean(0)
            else:
                z = sensitivity(raw)
                measurements[k] = {"mean": z.mean(0), "interior_ne_runs": z[:, 0, 0]}
        response[model] = {
            "by_field_mse": pooled(rows, lambda r, m=model: r[m]["mse"]).mean(0),
            "measurements": measurements,
        }
    for j in (6, 7, 10, 11):
        en = pooled(rows, lambda r, j=j: r["h1"][f"pulse{j}"])
        dist = np.minimum(abs(np.arange(en.shape[-1]) - j), abs(np.arange(en.shape[-1]) - j - 1))
        fraction = en / en.sum(-1, keepdims=True)
        pulse[str(j)] = {
            "on_source": fraction[..., dist == 0].sum(-1).mean(0),
            "four_or_farther": fraction[..., dist >= 4].sum(-1).mean(0),
        }
    edits = {}
    for k in rows[0][0]["h1"]["edits"]:
        v = pooled(rows, lambda r, k=k: r["h1"]["edits"][k])
        edits[k] = {"runs": v.mean(1), "by_field": v.mean(0)}
    return {
        "models": response,
        "pulse": pulse,
        "encoder": edits,
        "copy_mse": pooled(rows, lambda r: r["persistence"]).mean(0),
        "contrast_fraction": [rows[0][0]["h1"][k + "_input_fraction"] for k in ("x", "y")],
    }


def routes(rows, discovery):
    numerator = gather(rows, lambda r: r["head_projection"])
    denom = gather(rows, lambda r: r["denominator"])
    lag = gather(rows, lambda r: r["lag_projection"])
    heads = numerator.sum(1) / denom.sum(1)[:, None, None]
    gains = lag.sum(1) / denom.sum(1)[:, None]
    finite = np.stack(
        [
            sensitivity(pooled(discovery, lambda r, i=i: r["h1"]["terms"][f"age{i}"]))[:, 0, 0, 0]
            for i in range(8)
        ],
        axis=1,
    )
    return {
        "per_run_lags": gains,
        "mean_head_gain": heads.mean(0),
        "trio_gain": sum(heads[:, l - 1, h - 1] for l, h in TARGET),
        "max_lag_gap_to_fd": np.abs(gains - finite).max(),
        "max_head_sum_gap": np.max(np.abs((numerator.sum((2, 3)) - lag[:, :, 1]) / denom)),
        "max_clamp_gap": gather(rows, lambda r: r["blocked_max_abs"]).max(),
    }


def head_cuts(rows):
    k = CHECK_OFFSETS.index(HEAD_OFFSET)
    mse = np.array([[z["mse"] for z in run[k]["heads"]] for run in rows])
    gain = sensitivity(np.array([[z["terms"] for z in run[k]["heads"]] for run in rows]))[
        :, :, 0, 0, 0
    ]
    target = 1 + list(triples()).index(TARGET)
    if mse.shape != (8, 91, 9):
        raise ValueError("Incomplete head panel")
    return {
        "trio": TARGET,
        "index": target,
        "gain": gain.mean(0),
        "mse": mse.mean((0, 2)),
        "electron_density_mse": mse[:, :, 0].mean(0),
        "by_run": {"gain": gain[:, [0, target]], "mse": mse[:, [0, target]].mean(2)},
        "by_field": mse[:, [0, target]].mean(0),
    }


def checks(rows, rule):
    edits = {}
    for k in rows[0][0]:
        if k == "heads":
            continue
        if k.startswith(("average", "shift")):
            v = pooled(rows, lambda r, k=k: r[k])
            edits[k] = {}
        else:
            v = pooled(rows, lambda r, k=k: r[k]["mse"])
            z = sensitivity(pooled(rows, lambda r, k=k: r[k]["terms"]))
            edits[k] = {"interior_ne": z[:, 0, 0]}
        edits[k].update({"runs": v.mean(1), "by_field": v.mean(0)})
    cpu = gather(rule, lambda r: r["cpu_mse"])
    gpu = gather(rows, lambda r: r["intact"]["mse"])
    np.testing.assert_allclose(cpu, gpu, rtol=1e-4, atol=1e-7)
    return {
        "edits": edits,
        "max_cpu_mps_mse_gap": np.max(abs(cpu - gpu)),
        "rule": {
            k: pooled(rule, lambda r, k=k: r[k]).mean(0) for k in rule[0][0] if k != "cpu_mse"
        },
        "head_cuts": head_cuts(rows),
    }


def summarize(probe, trace, ablate, rule, parity):
    a, d = panel(probe, OFFSETS)
    b, r = panel(trace, OFFSETS)
    c, e = panel(ablate, CHECK_OFFSETS)
    f, u = panel(rule, CHECK_OFFSETS)
    if not (
        np.array_equal(a, b)
        and np.array_equal(c, f)
        and np.min(np.abs(a[:, :, None] - c[:, None, :])) > 8
    ):
        raise ValueError("Unpaired or overlapping windows")
    follow = [read(rule / f"follow-{case.sid}.json") for case in cohort("pilot")]
    patch = read(parity / "parity.json")
    if patch["runs"] != [case.sid for case in cohort("pilot")]:
        raise ValueError("Unexpected parity panel")
    route = routes(r, d)
    np.testing.assert_allclose(read(rule / "done.json")["kernel"], route["per_run_lags"].mean(0))
    return {
        "fields": FIELDS,
        "contrasts": AXES,
        "regions": list(REGIONS),
        "runs": [case.sid for case in cohort("pilot")],
        "offsets": {"discovery": OFFSETS, "check": CHECK_OFFSETS, "head_check": HEAD_OFFSET},
        "random_edits": NULLS,
        "weights": read(probe / "weights.json"),
        "discovery": probes(d),
        "trace": route,
        "check": checks(e, u),
        "parity": patch,
        "followup": {
            "origins": [v["origins"] for v in follow],
            "by_run": {k: [v["mse"][k] for v in follow] for k in follow[0]["mse"]},
        },
    }


def compact(v):
    if isinstance(v, dict):
        return {k: compact(z) for k, z in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [compact(z) for z in v]
    if isinstance(v, float):
        return float(f"{v:.9g}")
    return v


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("probe", "trace", "ablate", "rule", "parity", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = summarize(args.probe, args.trace, args.ablate, args.rule, args.parity)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(compact(result), allow_nan=False, sort_keys=True) + "\n")
