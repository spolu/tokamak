"""E10-C8-V aggregate reports only. Readouts, weights and activation arrays stay private."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import data, exports

from . import c8, probe
from . import c8_head_report as prior
from . import c8_heads as hd
from . import c8_stencil_report as report
from . import c8_value_fit as fit
from . import c8_value_replay as replay
from . import c8_value_space as spatial
from . import c8_values as v
from .c8 import require


def load(folder, group):
    p = folder / group
    meta = json.loads((p / "done.json").read_bytes())
    require(meta["fit"] == exports.digest(folder / "pilot/done.json"), "Changed selection")
    if group == "validation":
        require(
            tuple(meta["candidates"]) == replay.CANDIDATES
            and tuple(meta["interventions"]) == v.INTERVENTIONS,
            "Missing value probes",
        )
        positions = v.POSITIONS
    else:
        require(
            group == "spatial"
            and tuple(meta["rules"]) == spatial.RULES
            and tuple(meta["paths"]) == spatial.PATHS
            and meta["seed"] == spatial.SEED,
            "Missing path probes",
        )
        positions = spatial.POSITIONS
    require(tuple(meta["positions"]) == positions, "Mismatch in origins")
    rows = [r for _, _, r in hd.records(p, "heads", positions)]
    result = {
        k: np.stack([r[k] for r in rows]).reshape(16, len(positions), *rows[0][k].shape)
        for k in rows[0]
    }
    require(all(np.isfinite(a).all() for a in result.values()), "Nonfinite evidence")
    return result


def describe(key, x):
    return report.describe(key, x)


def sse(g, j, k, w):
    b = g[np.ix_(j, k)]
    m = g[np.ix_(j, j)] @ w
    residual = np.diag(g)[k] + ((m - 2 * b) * w).sum(0)
    require((residual >= 0).all(), "Negative squared error")
    return residual


def readouts(fits, stats, rec):
    pcs, views, reverse, account = [], [], [], []
    for i, signal in enumerate(v.TARGETS):
        f = fits[i]
        q = f["q"]
        g = rec["gram"].sum(1)[:, i]
        pilot = stats["gram"].sum(0)[i]
        corr = fit.correlations(pilot, q)
        energy = np.diagonal(q.T @ g[:, v.N :, v.N :] @ q, axis1=-2, axis2=-1).copy()
        energy /= energy.sum(1, keepdims=True)
        validation = np.stack([fit.correlations(a, q) for a in g])
        train = np.diag(q.T @ pilot[v.N :, v.N :] @ q)
        for k, chosen in enumerate(f["matches"]):
            signed = validation[:, chosen, k]
            pcs.append(
                {
                    "signal": signal,
                    "pc": k + 1,
                    "pilot_power": train[k] / train.sum(),
                    **describe("power", energy[:, k]),
                    **describe("cumulative", energy[:, : k + 1].sum(1)),
                    "match": v.FIELDS[chosen // 8],
                    "axis": probe.AXES[chosen % 8],
                    "pilot_correlation": corr[chosen, k],
                    **describe("correlation", signed),
                    "positive": int((signed > 0).sum()),
                }
            )
        for name, ids in v.VIEWS.items():
            cols = v.columns(ids)
            pred = f["models"][name]
            skill = np.array(
                [1 - sse(a, cols, v.Y, pred).sum() / np.trace(a[v.N :, v.N :]) for a in g]
            )
            views.append(
                {
                    "signal": signal,
                    "view": name,
                    "width": len(cols),
                    **describe("explained", skill),
                    "positive": int((skill > 0).sum()),
                }
            )
        for k, field in enumerate(v.FIELDS):
            y = v.columns([field])
            w = f["reverse"][:, y]
            ratios = np.array([1 - sse(a, v.Y, y, w).sum() / np.diag(a)[y].sum() for a in g])
            reverse.append(
                {
                    "signal": signal,
                    "field": field,
                    **describe("explained", ratios),
                    "positive": int((ratios > 0).sum()),
                }
            )
        terms = rec["paths"].sum(1)[:, i]
        shares = terms[:, 2 : 2 + len(v.PATHS)] / terms[:, :1]
        power = terms[:, 2 + len(v.PATHS) :] / terms[:, :1]
        np.testing.assert_allclose(shares.sum(1), 1, atol=2e-5)
        for k, name in enumerate(v.PATHS):
            account.append(
                {
                    "signal": signal,
                    "path": name,
                    **describe("signed", shares[:, k]),
                    **describe("relative_power", power[:, k]),
                }
            )
    return {"principal": pcs, "encoding": views, "decoding": reverse, "accounting": account}


def scores(raw, base, signal, names):
    head = report.recovery(raw[:, :, 0])
    output = report.recovery(prior.joint(raw[:, :, 1:10]))
    mse = prior.joint(raw[:, :, 10:]) / prior.joint(base)[:, None] - 1
    table = []
    fields = []
    for i, name in enumerate(names):
        row = {
            "signal": signal,
            "candidate": name,
            **describe("head", head[:, i]),
            **describe("density", output[:, i, 0]),
            **describe("joint", output[:, i, -1]),
            **describe("density_mse", mse[:, i, 0]),
            **describe("joint_mse", mse[:, i, -1]),
        }
        row["close"] = int(
            min(row[k] for k in ("head", "density", "joint")) >= 0.90 and row["density_mse"] <= 0.05
        )
        table.append(row)
        for j, field in enumerate(data.FIELDS):
            fields.append(
                {
                    "signal": signal,
                    "candidate": name,
                    "field": field,
                    **describe("recovery", output[:, i, j]),
                    **describe("mse_change", mse[:, i, j]),
                }
            )
    return table, fields


def interventions(rec):
    raw = rec["edits"].sum(1)
    base = prior.joint(rec["base"].sum(1))
    rows = []
    for i, name in enumerate(v.INTERVENTIONS):
        movement = prior.joint(raw[:, i, 2:11])
        error = prior.joint(raw[:, i, 11:]) / base - 1
        for j, field in enumerate((*data.FIELDS, "all")):
            rows.append(
                {
                    "edit": name,
                    "field": field,
                    "value_rms_vs_all": np.median(np.sqrt(raw[:, i, 0] / raw[:, -1, 0])),
                    "weighted_rms_vs_all": np.median(np.sqrt(raw[:, i, 1] / raw[:, -1, 1])),
                    **describe("movement_to_error", np.sqrt(movement[:, j] / base[:, j])),
                    **describe("mse_change", error[:, j]),
                    "worse": int((error[:, j] > 0).sum()),
                }
            )
    return rows


def primary(folder):
    fits, stats = fit.fits(folder / "pilot")
    rec = load(folder, "validation")
    tables = readouts(fits, stats, rec)
    tables["interventions"] = interventions(rec)
    table, fields = [], []
    for i, signal in enumerate(v.TARGETS):
        a, b = scores(rec["replaced"].sum(1)[:, i], rec["base"].sum(1), signal, replay.CANDIDATES)
        table.extend(a)
        fields.extend(b)
    recon = np.sqrt(rec["paths"][..., 1] / rec["paths"][..., 0])
    audit = {
        "checkpoint": c8.CHECKPOINT,
        "head": "B2.H11",
        "calibration_runs": 8,
        "validation_runs": 16,
        "pilot_origins": hd.POSITIONS,
        "validation_origins": v.POSITIONS,
        "max_path_relative_error": float(recon.max()),
        "max_direct_rms": float(rec["direct"].max()),
        "max_message_relative_error": float(rec["reconstruction"].max()),
    }
    return audit, tables, table, fields


def summarize(folder):
    audit, tables, table, fields = primary(folder)
    space = load(folder, "spatial")
    raw = space["scores"].sum(1)
    energy = raw[:, 0, 0]
    path = space["shares"].sum(1) / energy[:, None]
    band = space["power"].sum(1) / energy[:, None]
    np.testing.assert_allclose(path.sum(1), 1, atol=2e-5)
    np.testing.assert_allclose(band.sum(1), 1, atol=1e-10)
    path_power = raw[:, -len(spatial.PATHS) :, 0] / energy[:, None]
    tables["paths"] = [
        {
            "path": name,
            **describe("signed", path[:, i]),
            **describe("relative_power", path_power[:, i]),
        }
        for i, name in enumerate(spatial.PATHS)
    ]
    tables["bands"] = [
        {"modes": name, **describe("power", band[:, i])} for i, name in enumerate(spatial.BANDS)
    ]
    a, b = scores(raw, space["base"].sum(1), "spatial", spatial.RULES)
    tables["substitutions"] = table + a
    tables["fields"] = fields + b
    # Compare the trained two-dimensional subspace to the typical random subspace within each case.
    rec = report.recovery(prior.joint(raw[:, :, 1:10]))
    control = np.median(rec[:, 2 : 2 + spatial.CONTROLS], axis=1)
    audit.update(
        spatial_origins=spatial.POSITIONS,
        max_spatial_relative_error=float(space["mismatch"].max()),
        max_spatial_direct_rms=float(space["direct"].max()),
        rank2_control={
            **describe("joint", control[:, -1]),
            **describe("density", control[:, 0]),
            "beats_every_control": int(
                (rec[:, 1, -1] > rec[:, 2 : 2 + spatial.CONTROLS, -1].max(1)).sum()
            ),
        },
    )
    return audit, tables


def main(folder, out):
    audit, tables = summarize(folder)
    out.mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        prior.dump(out, key, rows)
    with (out / "summary.json").open("x") as f:
        json.dump(audit, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
