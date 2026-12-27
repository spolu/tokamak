"""E10-C8-T: paired tests of parameter-free phase laws and pressure projections."""

import argparse
from pathlib import Path

import numpy as np

from . import c8_dispersion as t
from . import c8_drift_fit as fit
from . import c8_phase as ph
from . import c8_scan_inputs as src
from .c8 import require
from .c8_head_report import dump


def describe(xs):
    a = np.asarray(xs)
    return {"median": np.median(a), "lo": a.min(), "hi": a.max(), "wins": int((a > 0).sum())}


def identity(case):
    return {"run": case.sid, "kappa": case.kappa, "delta": case.delta, "power_MW": case.power}


def measure(row, name):
    sl = ph.REGIONS[name]
    c = row["cross"][:, :, sl]
    rules = t.displacements(row, sl)
    losses = t.mode_errors(c, rules)
    require(losses.min() >= -1e-10, "Negative loss")
    return losses.sum((0, 3, 4)), losses, rules


def projection(s, offset, weight):
    return (s * offset * weight).sum() / (s**2 * weight).sum()


def coefficients(row, rules):
    full = rules[:, 3] - rules[:, 1]
    weights = abs(row["cross"][:, 0, :6]).sum(-2) * fit.WAVE**2
    for k in range(6):
        sl = slice(k - 1, k) if k else slice(None)
        for how, w in (("uniform", np.ones_like(weights)), ("density", weights)):
            z = {"mode": k, "weight": how}
            wt = w[..., sl]
            for i, key in enumerate(t.THEORY[4:], 4):
                delta = rules[:, i] - rules[:, 1]
                z[key] = projection(full[..., sl], delta[..., sl], wt)
            for i, key in enumerate(("b", "fixed_b", "ion_b")):
                z[key] = np.average(row["scale"][:, i, ..., sl], weights=wt)
            z["Ti_Te"] = np.average(np.broadcast_to(row["ratio"][..., None], wt.shape), weights=wt)
            np.testing.assert_allclose(z["N"] + z["H"], 1, atol=1e-12)
            yield z


def summaries(by_run):
    for (field, region, k), records in by_run.items():
        rules = t.THEORY if region == "closed" else t.FLUID
        z = np.stack(records)
        for i, key in enumerate(rules):
            for j, baseline in enumerate(("stationary", "E", "half")):
                yield dict(
                    field=field,
                    region=region,
                    mode=k,
                    rule=key,
                    reference=baseline,
                    runs=len(z),
                    **describe(1 - z[:, i] / z[:, j]),
                )


def run(root, folder, out):
    src.guard(root, folder)
    out.mkdir(parents=True, exist_ok=False)
    projections, detailed, grouped, supports = [], [], {}, []
    for case, row in t.records(folder, "heads"):
        src.guard(root, folder)
        keys = identity(case)
        for region in ph.REGIONS:
            loss, terms, rules = measure(row, region)
            for j, field in enumerate(t.LABELS):
                for k in range(6):
                    err = loss[j, :, k - 1] if k else loss[j].sum(-1)
                    grouped.setdefault((field, region, k), []).append(err)
                    if region == "closed" and k == 0:
                        detailed.append(
                            {
                                **keys,
                                "field": field,
                                **dict(zip(t.THEORY, 1 - err / err[0], strict=True)),
                            }
                        )
            if region != "closed":
                continue
            for spec in coefficients(row, rules):
                projections.append({**keys, **spec})
            ratio = row["ratio"]
            supports.append(
                {
                    **keys,
                    "patches": ratio.size,
                    "Ti_gt_Te": int((ratio > 1).sum()),
                    "min_ratio": ratio.min(),
                    "max_ratio": ratio.max(),
                    "bad_e_open": row["invalid"][:, 0].sum(),
                    "bad_i_open": row["invalid"][:, 1].sum(),
                    "bad_i_stencil": row["ti_stencil"].sum(),
                }
            )
            for key, mask in (("Ti_gt_Te", ratio > 1), ("Ti_le_Te", ratio <= 1)):
                if mask.any():
                    total = (terms[:, 0] * mask[:, None, ..., None]).sum((0, 2, 3, 4))
                    grouped.setdefault((key, region, 0), []).append(total)
    require(len(supports) == 16 and len(detailed) == 48, "Incomplete T panel")
    dump(out, "projections", projections)
    dump(out, "cases", detailed)
    dump(out, "scores", list(summaries(grouped)))
    dump(out, "support", supports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
