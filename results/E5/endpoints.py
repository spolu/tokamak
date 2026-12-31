"""Join E5's duration and capacity comparisons. No inference or checkpoint selection."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).parent
SHORT = ROOT / "physics"
DEST = ROOT / "endpoints"
MODELS = {"xl": "xl-1.6m", "long": "xl-3.2m", "xxl": "xxl-1.6m"}
WINDOWS = ("age", "tail", "warm")
WIDE = ("profiles", "contrasts")
PAIRED = ("profile-errors", "contrast-errors")


def load(root, name):
    with (root / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(p):
    return json.loads(p.read_bytes())


def difference(short, duration, name):
    """Keep the original tables as the single source for the two 1.6M models and Gkeyll."""
    if name in PAIRED:
        # Paired error summaries use the two XL fits' own common support.
        return duration
    if name in WIDE:
        ids = (
            ("window", "metric", "cell", "run")
            if name == "profiles"
            else ("window", "metric", "cell", "kappa", "power_MW", "abs_delta")
        )
        rows = []
        for a, b in zip(short, duration, strict=True):
            if {k: v for k, v in a.items() if not k.startswith("xxl")} != {
                k: v for k, v in b.items() if not k.startswith("long")
            }:
                raise ValueError(f"Different reference or short XL in {name}")
            rows.append({k: v for k, v in b.items() if k in ids or k.startswith("long")})
        return rows
    key = "checkpoint" if "checkpoint" in duration[0] else "model"
    if [r for r in short if r[key] not in ("xxl", MODELS["xxl"])] != [
        r for r in duration if r[key] not in ("long", MODELS["long"])
    ]:
        raise ValueError(f"Changed control: {name}")
    return [r for r in duration if r[key] in ("long", MODELS["long"])]


def joined(dest, name):
    if name in PAIRED:
        raise ValueError("Compare paired summaries using their own support")
    rows = load(SHORT, name)
    extra = load(dest / "long", name)
    if name not in WIDE:
        return rows + extra
    for a, b in zip(rows, extra, strict=True):
        if any(a.get(k) != v for k, v in b.items() if not k.startswith("long")):
            raise ValueError("Unmatched run, radius or metric")
        a.update(b)
    return rows


def correction(source, fields, receipts, ledger, dest, *, models=MODELS, table=joined):
    """Remeasure archived warm trajectories with the retrospective metric."""
    from forecast import data, exports, stats
    from grid_path import CELLS, metrics, physical, reference_scale

    from e0 import reference

    publication = read(ledger)
    if publication["status"] != "complete":
        raise ValueError("Incomplete publication")
    proof = publication["artifacts"]
    limits = read(source / "panel/calibration.json")["grid_fraction_limit"]
    counts = {
        (r["model"], r["run"], r["field"]): int(r["invalid"])
        for r in table(dest, "violations")
        if r["window"] == "warm"
    }
    common = reference_scale()
    rows = []
    for model in models.values():
        folder = source / model
        ident = read(folder / "identity.json")
        ck = read(folder / "selection.json")["terminal"]["checkpoint_sha256"]
        transform = stats.Transform(
            **{k: np.asarray(v) for k, v in ident["transforms"]["fields"].items()}
        )
        for case, marker in zip(
            exports.cohort("validation"), ident["settings"]["validation_markers"], strict=True
        ):
            root = receipts / case.prefix
            path = f"{model}/warm/{case.sid}.npz"
            exports.verify_file(fields / path, proof[path])
            raw = (root / exports.MARKER).read_bytes()
            if exports.digest(root / exports.MARKER) != marker:
                raise ValueError("Unmatched validation marker")
            manifest = exports.manifest(raw, case, reference=True)
            for k in ("core/index.json", "extended/index.json", "core/geometry.npz"):
                exports.verify_file(root / k, manifest[k])
            frame, clock, _ = data.clock(
                read(root / "core/index.json"), read(root / "extended/index.json")
            )
            with (
                np.load(fields / path, allow_pickle=False) as rec,
                np.load(root / "core/geometry.npz", allow_pickle=False) as geo,
            ):
                if (
                    str(rec["checkpoint"]) != model
                    or str(rec["sha256"]) != ck
                    or str(rec["sid"]) != case.sid
                    or str(rec["marker"]) != marker
                    or rec["origin"] != frame[-101]
                    or rec["origin_s"] != clock[-101]
                    or not np.array_equal(rec["frame"], frame[-100:])
                    or not np.array_equal(rec["time_s"], clock[-100:])
                    or str(rec["failure"])
                    or rec["failed_lead"] != 0
                ):
                    raise ValueError("Wrong replay, clock or coverage")
                state = rec["standardized"]
                if state.dtype != np.float32:
                    raise ValueError("Unexpected trajectory precision")
                values = metrics(physical(state, transform), dict(geo), common, warm=True)
            np.testing.assert_array_equal(
                values["counts"], [counts[model, case.sid, k] for k in reference.POSITIVE]
            )
            contributions = np.array(values["sse"]) / (9 * CELLS)
            rows.append(
                {
                    "model": model,
                    "run": case.sid,
                    "grid_pass": int(np.all(np.array(values["counts"]) / CELLS <= limits)),
                    "mse": contributions.sum(),
                    **dict(zip(data.FIELDS, contributions, strict=True)),
                }
            )
    write(dest / "correction.csv", rows)


def transport(rows, *, models=MODELS, allow_missing=False):
    """Use each prediction's own moments and velocity. Separate amplitude and alignment."""
    index = {}
    for r in rows:
        if r["site"] != "separatrix":
            continue
        key = (r["run"], r["window"])
        panel = index.setdefault(key, {})
        if r["metric"] in panel or r["cell"] != "12":
            raise ValueError("Duplicate or incorrect site")
        panel[r["metric"]] = r
    if len(index) != 48:
        raise ValueError("Missing separatrix records")
    for (sid, window), panel in sorted(index.items()):
        ref = panel["exb_turb"]
        if not float(ref["B"]) > 0:
            raise ValueError("Nonpositive flux target")
        for key in ("B", *models):
            fields = ("ne", "ne_rel", "vr_rms", "exb_corr", "exb_turb", "Qe")
            missing = allow_missing and key != "B" and all(r[key] == "" for r in panel.values())
            x = {k: None if missing else float(panel[k][key]) for k in fields}
            if missing:
                rms = ratio = None
            else:
                rms = x["ne"] * x["ne_rel"]
                np.testing.assert_allclose(rms * x["vr_rms"] * x["exb_corr"], x["exb_turb"], rtol=4e-8)
                ratio = x["exb_turb"] / float(ref["B"])
            yield {
                "run": sid,
                "kappa": ref["kappa"],
                "delta": ref["delta"],
                "power_MW": ref["power_MW"],
                "window": window,
                "model": models.get(key, "Gkeyll"),
                "ratio": ratio,
                "half": None if missing else int(ratio >= 0.5),
                "ne_rms": rms,
                "rms_ratio": None
                if missing
                else rms / (float(panel["ne"]["B"]) * float(panel["ne_rel"]["B"])),
                "vr_ratio": None if missing else x["vr_rms"] / float(panel["vr_rms"]["B"]),
                **x,
            }


def median_bounds(errors):
    """Range of the 16-run median for any nonnegative completion. Never estimate missing runs."""
    x = sorted(float(v) for v in errors)
    if len(x) > 16 or not np.isfinite(x).all() or any(v < 0 for v in x):
        raise ValueError("Invalid relative errors")
    if len(x) < 9:
        return None, None
    missing = 16 - len(x)
    return (x[7 - missing] + x[8 - missing]) / 2, (x[7] + x[8]) / 2


def radial(rows, *, models=MODELS):
    """A single missing radius blocks its run and the full-panel median, not the other cases."""
    for model, name in models.items():
        for window in WINDOWS:
            for metric in sorted({r["metric"] for r in rows}):
                part = [
                    r for r in rows if (r["model"], r["window"], r["metric"]) == (model, window, metric)
                ]
                if len({r["run"] for r in part}) != 16 or len(part) != 16:
                    raise ValueError("Incomplete panel")
                complete = [r for r in part if r["cells"] == "34" and r["relative_l1"]]

                def median(k, complete=complete):
                    return (
                        float(np.median([float(r[k]) for r in complete]))
                        if len(complete) == 16 and all(r[k] for r in complete)
                        else None
                    )

                low, high = median_bounds(r["relative_l1"] for r in complete)
                yield {
                    "model": name,
                    "window": window,
                    "metric": metric,
                    "support": len(complete),
                    "l1_lower": low,
                    "l1_upper": high,
                    "median_relative_l1": median("relative_l1"),
                    "median_rho": median("rho"),
                }


def flux_summary(sub, ref, *, allow_missing=False):
    """Keep counts on observed support; never substitute a partial-panel median."""
    if len(sub) != 16 or len(ref) != 16 or {r["run"] for r in sub} != set(ref):
        raise ValueError("Missing paired transport")
    valid = [r for r in sub if r["ratio"] is not None]
    complete = len(valid) == 16
    if not complete and not allow_missing:
        raise ValueError("Missing separatrix values")
    return {
        **({"separatrix_support": len(valid)} if allow_missing else {}),
        "half": sum(r["half"] for r in valid),
        "inward": sum(r["exb_turb"] < 0 for r in valid),
        "median_flux": np.median([r["exb_turb"] for r in valid]) if complete else None,
        "median_ratio": np.median([r["ratio"] for r in valid]) if complete else None,
        **{
            k + "_median_abs_error": np.median([abs(r[k] - ref[r["run"]][k]) for r in valid])
            if complete
            else None
            for k in ("exb_turb", "Qe")
        },
    }


def summarize(dest, *, models=MODELS, table=joined, allow_missing=False):
    cases = list(transport(table(dest, "profiles"), models=models, allow_missing=allow_missing))
    write(dest / "separatrix.csv", cases)
    profiles = list(radial(table(dest, "profile-scores"), models=models))
    write(dest / "radial-summary.csv", profiles)
    power = table(dest, "screen")
    holes = table(dest, "hole-errors")
    grid = table(dest, "violations")
    penalty = load(dest, "correction")
    rows = []
    for name in models.values():
        (screen,) = [r for r in power if r["model"] == name]
        mse = [float(r["mse"]) for r in penalty if r["model"] == name]
        if len(mse) != 16 or len({r["run"] for r in penalty if r["model"] == name}) != 16:
            raise ValueError("Missing warm trajectories")
        for window in WINDOWS:
            sub = [r for r in cases if r["window"] == window and r["model"] == name]
            ref = {r["run"]: r for r in cases if r["window"] == window and r["model"] == "Gkeyll"}
            sel = [r for r in grid if r["window"] == window and r["model"] == name]
            if len(sel) != 96 or len({(r["run"], r["field"]) for r in sel}) != 96:
                raise ValueError("Missing validity results")
            (profile,) = [
                r
                for r in profiles
                if (r["model"], r["window"], r["metric"]) == (name, window, "exb_turb")
            ]
            (hole,) = [
                r for r in holes if (r["model"], r["window"], r["metric"]) == (name, window, "H")
            ]
            warm = window == "warm"
            rows.append(
                {
                    "model": name,
                    "window": window,
                    "radial_support": profile["support"],
                    "flux_relative_l1": profile["median_relative_l1"],
                    "flux_l1_lower": profile["l1_lower"],
                    "flux_l1_upper": profile["l1_upper"],
                    **flux_summary(sub, ref, allow_missing=allow_missing),
                    "grid_pass": 16 - len({r["run"] for r in sel if int(r["grid_fail"])}),
                    "plane_pass": 16 - len({r["run"] for r in sel if int(r["plane_fail"])}),
                    "power_pass": screen["power_pass"] if warm else None,
                    "correction_mse": np.mean(mse) if warm else None,
                    "H_abs_error_median": hole["C_median"],
                    "H_abs_error_p90": hole["C_p90"],
                }
            )
    write(dest / "summary.csv", rows)


def xxl_pair(source, reference, fields, receipts, ledger, dest, *, alternative):
    """Compare one terminal XXL replay with the frozen 1.6M MSE reference."""
    from results.E5 import physics

    if alternative not in physics.NORMS and alternative != "xxl-1m":
        raise ValueError("Unknown XXL alternative")
    tag = "short" if alternative == "xxl-1m" else alternative
    pair = {"xxl": "xxl-1.6m", tag: alternative}
    physics.export(source, dest, alternative=alternative, control_source=reference)
    correction(
        source,
        fields,
        receipts,
        ledger,
        dest,
        models={tag: alternative},
        table=load,
    )
    old = [r for r in load(DEST, "correction") if r["model"] == pair["xxl"]]
    new = load(dest, "correction")
    if len(new) != 16 or [r["run"] for r in old] != [r["run"] for r in new]:
        raise ValueError("Unmatched archived correction scores")
    write(dest / "correction.csv", old + new)
    summarize(dest, models=pair, table=load)
    # The alternative fit cannot change any score for the old reference.
    control = [r for r in load(DEST, "summary") if r["model"] == pair["xxl"]]
    result = [r for r in load(dest, "summary") if r["model"] == pair["xxl"]]
    if len(control) != 3 or result != control:
        raise ValueError("Changed original XXL summary")


def export(source, fields, receipts, ledger, dest):
    from forecast import exports

    from results.E5 import physics, site_errors

    out = dest / "long"
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        physics.export(source, folder, alternative=MODELS["long"])
        if {p.name for p in folder.glob("*.csv")} != {p.name for p in SHORT.glob("*.csv")}:
            raise ValueError("Unmatched table set")
        for p in sorted(folder.glob("*.csv")):
            write(out / p.name, difference(load(SHORT, p.stem), load(folder, p.stem), p.stem))
    correction(source, fields, receipts, ledger, dest)
    summarize(dest)
    cases = exports.cohort("validation")
    files = read(ledger)["artifacts"]
    clocks, panels, terminals = {}, {}, {}
    for model in MODELS.values():
        end = read(source / model / "selection.json")["terminal"]
        terminals[model] = end
        full = {"step": end["step"], "reset": end["valid_loss"]}
        panels[model] = site_errors.endpoint(source, model, cases, full, clocks, files)
    site_errors.publish(dest / "sites", [c.sid for c in cases], panels, terminals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument(
        "--source", type=Path, nargs=4, metavar=("EVIDENCE", "WARM", "RECEIPTS", "LEDGER")
    )
    args = parser.parse_args()
    if args.source:
        export(*args.source, args.dest)
    else:
        summarize(args.dest)
