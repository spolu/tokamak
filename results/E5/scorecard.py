"""Combine authenticated E5 terminal forecasts and autonomous validation. Local files only."""

import argparse
from importlib import import_module
from pathlib import Path

import e5_scale
import m_fghi
import m_overlap
import m_patch
import numpy as np
from forecast import e5, e5_panel, exports, fit
from freerun import rules

from results.E5 import site_errors
from results.E5.grid.curves import load, write
from results.E5.progress import reduce_record
from results.E5.train_valid import training

scale = import_module("results.E5.e5-scale.compare")
SCALE_DEPLOYMENT = "c0118c96cd7da67ca27594c49afa8838d37ca2f9"

# Width, depth -> name and exact trainable parameters. History does not change parameter count.
SIZES = {
    (320, 6): ("L", e5_scale.PARAMETERS["scale-l"]),
    (544, 6): ("XL", e5.PARAMETERS["xl"]),
    (1024, 6): ("XXL", e5.PARAMETERS["xxl"]),
    (736, 12): ("Deep XL", 96_005_032),
    (1024, 12): ("Deep XXL", 191_632_456),
}
NOTES = {
    "xl-1.6m": "Original duration control",
    "xl-3.2m": "Long schedule; deterministic recovery",
    "xxl-1.6m": "Original width control",
    "xxl-1m": "Short schedule",
    "rmse": "Per-field RMSE",
    "mae": "Per-cell absolute error",
    "relative": "Loss study C",
    "xl-relative-b4": "Batch study; four ranks",
    "xl-relative-b8": "Batch study; four ranks",
    "xxl-d12-relative-b8": "Double depth; uniform targets",
    "xl-c4-base": "Context study; two ranks",
    "xl-c4-boost": "Context study; two ranks",
    "xl-c8-base": "Context study; two ranks",
    "xl-c8-boost": "Context study; two ranks",
    "dxl-mse": "Matched 12-block C8 loss pair",
    "dxl-relative": "Matched 12-block C8 loss pair",
    "m222": "2×2×2; four ranks",
    "m122": "1×2×2; four ranks",
    "m112": "1×1×2; evaluation-only recovery",
    "m111": "Native grid; eight ranks",
    "mo-c": "Overlapping radial pairs",
    "mo-d": "2×2×2 + realizability",
    "mo-e": "Overlapping pairs + realizability",
    "mo-fcn3": "Grouped convolution and interpolation",
    "mr-010": "2×2×2; realizability λ = 0.1",
    "mr-030": "2×2×2; realizability λ = 0.3",
    "mf-f": "2×2×2; per-field relative L2",
    "mf-g": "2×2×2; radial weighting",
    "mf-h": "2×2×2; log temperature variance",
    "mf-i": "2×2×2; signed ion heat",
    "scale-l": "L-D; same draws and loss as mo-d",
    "scale-xl": "XL-D; same draws and loss as mo-d",
}
LOSSES = {
    "mse": "MSE",
    "relative": "Relative L2",
    "rmse": "RMSE",
    "mae": "MAE",
    "mse+realizability": "MSE + R",
    "radial-mse": "Radial MSE",
    "mse+temperature-variance": "MSE + TV",
    "mse+ion-heat": "MSE + Qi",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def proof(source, model, ledger):
    if ledger == "-":
        return site_errors.fit_ledger(source, model)
    path = Path(ledger)
    marker = load(path.with_name("complete.json"))
    report = load(path)
    require(
        exports.digest(path) == marker["result_sha256"]
        and report["revision"] == marker["revision"]
        and (model not in e5_scale.RUNS or report["revision"] == SCALE_DEPLOYMENT)
        and report["status"] == marker["status"] == "complete"
        and report["error"] is None,
        "Incomplete terminal receipt",
    )
    return report["artifacts"]


def heating(cases, panel):
    """Cold 1 minus 0.1 MW, cell 12 at 800–998 µs. No substitutions across shapes."""
    pairs = {}
    for c in cases:
        if c.power in (0.1, 1.0):
            pairs.setdefault((c.kappa, c.delta), {})[c.power] = panel[c.sid, "age", 12]
    require(
        len(pairs) == 4 and all(set(pair) == {0.1, 1.0} for pair in pairs.values()), "Heating pairs"
    )
    ref = []
    values = []
    for pair in pairs.values():
        low, high = pair[0.1], pair[1.0]
        ref.append(high[0][2] - low[0][2])
        if not low[2] and not high[2]:
            values.append(high[1][2] - low[1][2])
    return {
        "gkeyll_heating_eV": float(np.mean(ref)),
        "cold_heating_pairs": len(values),
        "cold_heating_eV": float(np.mean(values)) if len(values) == 4 else None,
    }


def physics(source, name, cases, panel):
    folder = source / name
    index = load(folder / "physics.json")
    limits = load(source / "panel/calibration.json")
    records = [load(folder / f"physics/{c.sid}.json") for c in cases]
    pairs = [r["windows"]["warm"].get("pair") for r in records]
    tests = []
    for region, tolerance in limits["power_log_tolerance"].items():
        for field, cut in tolerance.items():
            errors = [rules.power_error(p[region], field) if p else None for p in pairs]
            if None not in errors:
                tests.append(np.median(errors) <= cut)
    eligible = index["warm_screen"]["eligible"]
    result = {
        "warm_eligible": eligible,
        "warm_power_pass": int(sum(tests)) if tests else None,
        "warm_power_resolved": len(tests),
        "warm_stable": sum(not reasons for reasons in index["warm_failures"].values()),
    }
    horizon = []
    for record in records:
        warm = record["windows"]["warm"]
        if warm["failure"]:
            continue
        h = warm["horizon"]
        require(
            h["complete"] and [item["lead_us"] for item in h["leads"]] == list(range(2, 201, 2)),
            "Warm timing",
        )
        scores = np.array([item["mse"] for item in h["leads"]])
        require(
            scores.shape == (100, 9) and np.isfinite(scores).all() and (scores >= 0).all(), "Warm MSE"
        )
        horizon.append(scores)
    result["warm_mse_runs"] = len(horizon)
    result["warm_200us_mse"] = float(np.mean(np.array(horizon)[:, -1])) if len(horizon) == 16 else None
    result["warm_100step_mean_mse"] = float(np.mean(horizon)) if len(horizon) == 16 else None
    for start, w in (("cold", "tail"), ("warm", "warm")):
        grid = complete = supported = stops = 0
        flux = []
        heat_signs = []
        for case, record in zip(cases, records, strict=True):
            info = record["windows"][w]
            stopped = bool(record["cold"]["failure"] if start == "cold" else info["failure"])
            stops += stopped
            failures = (
                record["cold"]["violations"] if start == "cold" else index["warm_failures"][case.sid]
            )
            grid += not stopped and "grid" not in failures
            if info["failure"]:
                continue
            with np.load(folder / f"metrics/{case.sid}.npz", allow_pickle=False) as z:
                valid = ~z[w + "_C_invalid"][:2].any(axis=0)
                require(valid.shape == (34,), "Radial support")
                complete += int(valid.all())
                supported += int(valid.sum())
                ref, pred, gap = panel[case.sid, w, 12]
                require(valid[11] == (not gap) and ref[3] > 0, "Separatrix support")
                if pred is not None:
                    flux.append(pred[3] / ref[3])
                    heat_signs.append(np.sign(pred[4:]) == np.sign(ref[4:]))
        result.update(
            {
                start + "_grid": grid,
                start + "_profiles": complete,
                start + "_radii": supported,
                start + "_stops": stops,
                start + "_flux_n": len(flux),
                start + "_flux_within20": sum(abs(x - 1) <= 0.2 for x in flux),
                start + "_flux_at_least_half": sum(x >= 0.5 for x in flux),
                start + "_inward": sum(x < 0 for x in flux),
                start + "_qe_sign": sum(int(x[0]) for x in heat_signs),
                start + "_qi_sign": sum(int(x[1]) for x in heat_signs),
            }
        )
    result.update({"hole_" + w + "_support": index["holes"][w]["support"] for w in site_errors.WINDOWS})
    result.update(heating(cases, panel))
    return result


def verify_scale(sources):
    """Match both probe layouts, model identities and ordered draws to the historical M-D fit."""
    control = m_overlap.D
    panels = {sources[run] for run in e5_scale.RUNS if run in sources}
    if not panels:
        return
    require(control in sources and len(panels) == 1, "Expected one scale panel and mo-d control")
    dfr = sources[control]
    ids = [c.sid for c in e5_panel.training()]
    _, stream, probe_draw = scale.overlap.verify(dfr, control, ids)
    reference = load(dfr / control / "identity.json")
    scale.verify_panel(panels.pop(), SCALE_DEPLOYMENT, reference, stream, probe_draw)
    for run in (control, *e5_scale.RUNS):
        if run in sources:
            selection = load(sources[run] / run / "selection.json")
            require(selection["draws"] == stream["400000"], f"Changed terminal draws: {run}")


def loss_settings(model, identity, probe, panel):
    cfg = identity["settings"]
    objective = cfg.get("objective", model if model in ("rmse", "relative", "mae") else "mse")
    require(probe.get("objective", "mse") == objective, "Wrong loss")
    require(
        probe["initial_sha256"] == cfg["initial_sha256"] and probe["ranks"] == cfg["world"],
        "Wrong hardware or initialization",
    )
    coefficient = None
    objective_run = m_overlap.D if model in e5_scale.RUNS else model
    if objective_run in m_overlap.PARAMETERS:
        policy = m_overlap.policy(objective_run)
        require(
            objective == m_overlap.LOSSES[objective_run] and cfg["overlap_policy"] == policy,
            "Wrong codec or realizability penalty",
        )
        if policy["penalty"]:
            coefficient = policy["penalty"]["weight"]
        if model in m_overlap.WEIGHTS or model in e5_scale.RUNS:
            require(
                probe["overlap_policy"] == policy
                and "fghi_policy" not in cfg
                and "fghi_policy" not in probe,
                "Wrong preflight penalty",
            )
    elif model in m_fghi.RUNS:
        path = panel / "fghi.json"
        info = load(path)
        policy = m_fghi.policy(model, info, exports.digest(path))
        require(
            objective == m_fghi.LOSSES[model]
            and info["initial_sha256"] == cfg["initial_sha256"]
            and cfg["fghi_policy"] == probe["fghi_policy"] == policy
            and "overlap_policy" not in cfg
            and "overlap_policy" not in probe,
            "Wrong F–I loss or calibration",
        )
        if objective.startswith("mse+"):
            coefficient = policy["loss"]["coefficient"]
    if model in m_overlap.WEIGHTS or model in m_fghi.RUNS:
        devices = (m_overlap.Panel(m_overlap.WEIGHT_PAIR).DEVICES | m_fghi.DEVICES)[model]
        require(
            identity["model"]["width"] == 192
            and identity["model"]["depth"] == 6
            and cfg["patch"] == [2, 2, 2]
            and cfg["token_grid"] == [18, 12, 8]
            and cfg["updates"] == 400_000
            and cfg["batch"] == 8
            and cfg["history"] == identity["history"] == probe["history"] == 4
            and cfg["startup_mix"] is probe["startup_mix"] is True
            and cfg["startup"]["sampling"] == "uniform_run_then_85pct_all_10pct_first100_5pct_first20"
            and cfg["devices"] == list(devices)
            and cfg["world"] == len(devices)
            and probe["local_batch"] * len(devices) == 8
            and probe["run"] == probe["size"] == model,
            "Wrong M222 settings or preflight",
        )
    return LOSSES[objective], coefficient


def collect(model, source, ledger, cases, clocks, common):
    files = proof(source, model, ledger)

    def checked(key):
        path = source / model / key
        exports.verify_file(path, files[f"{model}/{key}"])
        return load(path)

    identity = checked("identity.json")
    cfg = identity["settings"]
    arch = identity["model"]
    train_ids = [c.sid for c in e5_panel.training()]
    require(
        identity["panel"] == "train220"
        and identity["split"] == exports.PIN
        and cfg["train_ids"] == train_ids
        and cfg["run"] == model
        and arch["variant"] == "faft-zero"
        and cfg["seed"] == 17
        and cfg["horizon"] == 1,
        "Not the common E5 study",
    )
    for k in ("cache/scales.json", "calibration.json", "cache/persistence.json", "draws.json"):
        require(exports.digest(source / "panel" / Path(k).name) == cfg["proofs"][k], "Input proof")
    for key, value in (
        ("validation", cfg["validation_markers"]),
        ("fields", identity["field_order"]),
        ("transforms", identity["transforms"]),
        ("calibration", cfg["proofs"]["calibration.json"]),
    ):
        require(common.setdefault(key, value) == value, "Mismatched " + key)
    if arch["width"] == 192:
        family = "M"
        count = (m_patch.PARAMETERS | m_overlap.PARAMETERS | m_fghi.PARAMETERS)[model]
    else:
        family, count = SIZES[arch["width"], arch["depth"]]
    panel_dir = source / "panel"
    if ledger != "-":
        exports.verify_file(panel_dir / "preflight.json", files["panel/preflight.json"])
    probe = load(panel_dir / "preflight.json")["rows"][model]
    loss, coefficient = loss_settings(model, identity, probe, panel_dir)
    selection = checked("selection.json")
    end = selection["terminal"]
    step = end["step"]
    curves = []
    for n in cfg["select_at"]:
        if n > step:
            break
        record = checked(f"scores/{n:06}.json")
        curve = record["curve"]
        require(
            curve["scope"] == "full"
            and curve["step"] == n
            and curve["checkpoint_sha256"] == files[f"{model}/recover/{n:06}.pt"]["sha256"],
            "Checkpoint link",
        )
        curves.append(curve)
    require(
        curves[-1] == end
        and fit.select(curves) == selection["selected"]
        and step * cfg["batch"] == end["examples"],
        "Checkpoint selection",
    )
    require(
        selection["reason"] == "budget"
        and step == cfg["updates"]
        and not any(e5.STOP.triggered(curves[:i]) for i in range(1, len(curves))),
        "Unexpected stopping history",
    )
    values = reduce_record(record, [c.sid for c in cases], True)
    for key in ("validation", "four"):
        support = [r["origins"] for r in record[key]["by_run"]]
        require(common.setdefault(key + "_origins", support) == support, "Changed forecast support")
    train = training(
        checked("terminal_train.json"),
        train_ids,
        [c.sid for c in exports.cohort("train32")],
        np.ones(9),
        True,
    )[0]
    leads = np.mean([r["errors"] for r in record["four"]["by_run"]], axis=(0, 2))
    np.testing.assert_allclose([leads.mean(), leads[-1]], values.mean(axis=1)[1:], rtol=1e-12)
    panel = site_errors.endpoint(
        source, model, cases, {"step": step, "reset": values[0].mean()}, clocks, files
    )
    sampling = {
        "uniform_run_then_uniform_target": "Uniform",
        "uniform_run_then_85pct_all_10pct_first100_5pct_first20": "85/10/5",
    }[cfg["startup"]["sampling"]]
    row = {
        "model": model,
        "name": family,
        "parameters": count,
        "depth": arch["depth"],
        "width": arch["width"],
        "context": identity["history"],
        "batch": cfg["batch"],
        "ranks": cfg["world"],
        "loss": loss,
        "auxiliary_coefficient": coefficient,
        "sampling": sampling,
        "note": NOTES[model],
        "optimizer_gpu_h": end["training_s"] * cfg["world"] / 3600,
        "targets": end["examples"],
        "step": step,
        "train_mse": train,
        "validation_mse": end["valid_loss"],
        "four_step_mse": end["valid_h4_loss"],
        **{f"lead_{i * 2}us_mse": x for i, x in enumerate(leads, 1)},
        "best_step": selection["selected"]["step"],
        "best_validation_mse": selection["selected"]["valid_loss"],
    }
    row.update(physics(source, model, cases, panel))
    return row, panel, end


def export(inputs, dest):
    inputs = list(inputs)
    verify_scale({model: Path(source) for model, source, _ in inputs})
    cases = exports.cohort("validation")
    rows, panels, terminals, clocks, common = {}, {}, {}, {}, {}
    for model, source, ledger in inputs:
        require(model not in rows, "Duplicate fit")
        rows[model], panels[model], terminals[model] = collect(
            model, Path(source), ledger, cases, clocks, common
        )
        print(model, rows[model]["validation_mse"], rows[model]["lead_8us_mse"], flush=True)
    require(
        len({t["checkpoint_sha256"] for t in terminals.values()}) == len(rows), "Duplicate endpoint"
    )
    dest.mkdir(parents=True, exist_ok=False)
    summary = site_errors.publish(dest, [c.sid for c in cases], panels, terminals)
    for sites in summary:
        row = rows[sites["model"]]
        row.update(sites)
        for start in ("cold", "warm"):
            require(row[start + "_flux_n"] == row[start + "_separatrix_runs"], "Inconsistent support")
    write(dest / "fits.csv", list(rows.values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument(
        "--fit", action="append", nargs=3, metavar=("RUN", "EVIDENCE", "RESULT_OR_DASH"), required=True
    )
    a = cli.parse_args()
    export(a.fit, a.dest)
