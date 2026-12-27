"""E10-C8-D: aggregate measurements and the predeclared comparison, without field data."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import data, exports

from . import c8_drift_fit as fit
from . import c8_drift_offset as offset
from . import c8_drift_score as score
from . import c8_head_report as prior
from . import c8_heads as hd
from . import c8_phase as ph
from . import c8_stencil_report as stencil
from .c8 import require

RULES = score.RULES
CONTROLS = (
    "measured",
    "legacy",
    "gain",
    "regional",
    "electron",
    "pressure",
    "half",
    "training",
    "stale",
)


def load(folder, group):
    p = folder / group
    m = json.loads((p / "done.json").read_bytes())
    positions = {
        "scores": ph.POSITIONS,
        "edits": ph.EDITS,
        "offset": ph.POSITIONS[1:],
        "offset-edits": ph.EDITS,
    }[group]
    names = offset.RULES if group.startswith("offset") else RULES
    require(
        tuple(m["rules"]) == names and tuple(m["positions"]) == positions, "Different comparison"
    )
    if group in ("scores", "edits"):
        require(m["fit"] == exports.digest(folder / "fit/done.json"), "Changed coefficients")
    if group == "scores":
        require(m["source"] == exports.digest(folder / "heads/done.json"), "Changed phase data")
    if group == "offset-edits":
        require(m["fit"] == exports.digest(folder / "offset/fit.npz"), "Changed offset")
    rows = [r for _, _, r in hd.records(p, "heads", positions)]
    return {
        k: np.stack([r[k] for r in rows]).reshape(16, len(positions), *rows[0][k].shape)
        for k in rows[0]
    }


def compare(y, x):
    require((x > 0).all() and (y >= 0).all(), "Invalid comparison")
    return {**stencil.describe("gain", 1 - y / x), "wins": int((y < x).sum())}


def summarize(folder):
    _, _, coefs = fit.fitted(folder)
    fits = []
    for i, held in enumerate(("none", *fit.POWERS)):
        for j, k in enumerate(fit.NAMES):
            c = coefs[i, j]
            fits.append(
                {
                    "omit_MW": held,
                    "rule": k,
                    "gamma_closed": c[0],
                    "gamma_sol": c[1],
                    "alpha": c[2],
                    "beta": c[3],
                    "fit_skill": 1 - c[4],
                    "eval_skill": 1 - c[5],
                    "starts": int(c[6]),
                    "matched": int(c[7]),
                }
            )
    r, e, o, b = [load(folder, k) for k in ("scores", "edits", "offset", "offset-edits")]
    a = r["loss"].sum(1)[..., 0]
    modes = r["modes"].sum(1)
    null = r["null"].sum(1)
    sensitive = r["sensitivity"].sum(1)
    np.testing.assert_allclose(sensitive[:, 0], a[:, 0, :, :, 0], rtol=1e-12)
    np.testing.assert_allclose(null[:, :, 0], a[:, :, :, :, 1], rtol=1e-12)
    phase = []
    bands = []
    numerics = []
    grids = []
    pairs = []
    direction = []
    for region, area in enumerate(ph.REGIONS):
        g = r["gram"].sum(1)[:, region]
        for left, right, name in (
            (1, 2, "electron_ion"),
            (0, 1, "electric_electron"),
            (0, 2, "electric_ion"),
        ):
            cosine = g[:, left, right] / np.sqrt(g[:, left, left] * g[:, right, right])
            direction.append(
                {
                    "region": area,
                    "terms": name,
                    **stencil.describe("cosine", cosine),
                    "positive": int((cosine > 0).sum()),
                }
            )
        for t, us in enumerate((2, 4)):
            z = a[:, t, region]
            for i, key in enumerate(RULES):
                for j, label in enumerate(score.d.SIGNALS):
                    phase.append(
                        {
                            "region": area,
                            "us": us,
                            "field": label,
                            "rule": key,
                            **compare(z[:, i, j], z[:, 0, j]),
                        }
                    )
                for k, setting in enumerate(score.CONTROL):
                    arr = null[:, t, k, region]
                    numerics.append(
                        {
                            "region": area,
                            "us": us,
                            "data": setting,
                            "rule": key,
                            **compare(arr[:, i], arr[:, 0]),
                            "beats_measured": int((arr[:, i] < arr[:, 1]).sum()),
                        }
                    )
                for k in range(5):
                    y = modes[:, t, region, :, 0, k]
                    bands.append(
                        {
                            "region": area,
                            "us": us,
                            "mode": k + 1,
                            "rule": key,
                            **compare(y[:, i], y[:, 0]),
                            "beats_legacy": int((y[:, i] < y[:, 2]).sum()),
                        }
                    )
                for ref in CONTROLS:
                    pairs.append(
                        {
                            "metric": "phase",
                            "region": area,
                            "us": us,
                            "rule": key,
                            "reference": ref,
                            **compare(z[:, i, 0], z[:, RULES.index(ref), 0]),
                        }
                    )
        for j, grid in enumerate(score.GRIDS):
            x = sensitive[:, j, region]
            for i, key in enumerate(RULES):
                grids.append(
                    {
                        "region": area,
                        "grid": grid,
                        "rule": key,
                        **compare(x[:, i], x[:, 0]),
                        "beats_legacy": int((x[:, i] < x[:, 2]).sum()),
                    }
                )
    edits = []
    pooled = e["scores"].sum(1)
    mse = prior.joint(pooled[:, :, 10:])
    base = prior.joint(e["base"].sum(1))
    change = stencil.recovery(prior.joint(pooled[:, :, 1:10]))
    head = stencil.recovery(pooled[:, :, 0])
    for i, key in enumerate(RULES):
        for j, label in enumerate((*data.FIELDS, "all")):
            excess = mse[:, i, j] / base[:, j] - 1
            edits.append(
                {
                    "field": label,
                    "rule": key,
                    **stencil.describe("mse_change", excess),
                    **stencil.describe("recovery", change[:, i, j]),
                    "head": float(np.median(head[:, i])),
                    "beats_intact": int((excess < 0).sum()),
                    "beats_no_rotation": int((mse[:, i, j] < mse[:, 0, j]).sum()),
                }
            )
        for j, label in ((0, "density_mse"), (-1, "joint_mse")):
            for ref in CONTROLS:
                pairs.append(
                    {
                        "metric": label,
                        "region": "all",
                        "us": 2,
                        "rule": key,
                        "reference": ref,
                        **compare(mse[:, i, j], mse[:, RULES.index(ref), j]),
                    }
                )
    alternatives = []
    x = o["loss"].sum(1)
    for i, key in enumerate(offset.RULES):
        for j, us in enumerate((2, 4)):
            for k, area in enumerate(ph.REGIONS):
                z = x[:, j, k]
                alternatives.append(
                    {
                        "metric": "phase",
                        "us": us,
                        "region": area,
                        "rule": key,
                        "skill": np.median(1 - z[:, i] / z[:, 0]),
                        **compare(z[:, 3], z[:, i]),
                    }
                )
        z = prior.joint(b["errors"].sum(1))
        for j, label in ((0, "density_mse"), (-1, "joint_mse")):
            alternatives.append(
                {
                    "metric": label,
                    "us": 2,
                    "region": "all",
                    "rule": key,
                    "skill": np.median(1 - z[:, i, j] / z[:, 0, j]),
                    **compare(z[:, 3, j], z[:, i, j]),
                }
            )
    for i in range(4):
        np.testing.assert_allclose(
            x[:, :, :, i],
            r["loss"][:, 1:, :, :, :, 0, 0].sum(1)[:, :, :, RULES.index(offset.RULES[i])],
            rtol=1e-10,
        )
    primary = [
        q
        for q in pairs
        if q["metric"] in ("phase", "density_mse")
        and q["region"] == "all"
        and q["us"] == 2
        and q["rule"] == "pressure"
        and q["reference"] in ("gain", "legacy")
    ]
    require(len(primary) == 4, "Decision incomplete")
    bad = b["bad"][:, 0].sum(0)
    require(
        bad[:, 2].sum() == r["bad_n"].sum()
        and bad[:, 1].sum() == r["bad_pressure_mean"].sum()
        and bad[:, 3].sum() == 0,
        "Invalid support check",
    )
    audit = {
        "checkpoint": fit.c8.CHECKPOINT,
        "pilot_runs": 8,
        "validation_runs": 16,
        "phase_histories": int(r["loss"].shape[0] * r["loss"].shape[1]),
        "edit_histories": int(e["scores"].shape[0] * e["scores"].shape[1]),
        "controls_max_relative_error": float(e["control_error"].max()),
        "max_direct_rms": float(e["direct"].max()),
        "max_resolved_error": float(r["resolved_error"].max()),
        "min_mean_density": float(r["n_min"].min()),
        "nonpositive": {
            k: dict(
                zip(
                    ("point_pressure", "mean_pressure", "point_n", "mean_n"),
                    row.tolist(),
                    strict=True,
                )
            )
            for k, row in zip(("closed", "SOL"), bad, strict=True)
        },
        "pressure_passes": all(q["gain"] > 0 and q["wins"] > 8 for q in primary),
    }
    return audit, {
        "coefficients": fits,
        "phase": phase,
        "modes": bands,
        "resolution": numerics,
        "stencils": grids,
        "paired": pairs,
        "edits": edits,
        "offsets": alternatives,
        "alignment": direction,
    }


def main(folder, out):
    info, tables = summarize(folder)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        prior.dump(out, name, rows)
    with (out / "summary.json").open("x") as f:
        json.dump(info, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
