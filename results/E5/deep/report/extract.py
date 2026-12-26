"""Reduce archived E5 terminal diagnostics and warm-start fields. No inference or refitting."""

import argparse
from pathlib import Path

import numpy as np
from forecast import exports
from freerun import radial
from freerun import startup_metrics as sm

from e0.physics import EV
from results.E3.report.heat import components
from results.E3B.analyze import SITES, write
from results.E5.deep.compare import DEEP, DESIGNS, C
from results.E5.grid.curves import load, read

HERE = Path(__file__).parent
MSE = "xxl-1.6m"
MODELS = {"mse": MSE, "relative": C, "deep": DEEP}
METRICS = (
    "ne",
    "Te",
    "Ti",
    "ne_rel",
    "phi_rel",
    "ne_skew",
    "exb_turb",
    "exb_skew",
    "exb_corr",
    "vr_rms",
    "Qe",
    "Qi",
)


def heat_factors(root, receipts, case, model, proof, identity, z, checkpoint):
    folder = receipts / case.prefix
    marker = exports.digest(folder / exports.MARKER)
    if marker != str(z["marker"]):
        raise ValueError("Changed validation geometry")
    manifest = exports.manifest((folder / exports.MARKER).read_bytes(), case, reference=True)
    geometry = folder / "core/geometry.npz"
    exports.verify_file(geometry, manifest["core/geometry.npz"])
    path = root / "post/fields" / model / "warm" / f"{case.sid}.npz"
    exports.verify_file(path, proof)
    with np.load(path, allow_pickle=False) as rec, np.load(geometry, allow_pickle=False) as geo:
        if (
            str(rec["marker"]) != marker
            or str(rec["sid"]) != case.sid
            or str(rec["checkpoint"]) != model
            or str(rec["sha256"]) != checkpoint
            or str(rec["failure"])
            or rec["origin"] != z["frame"][-101]
            or not np.array_equal(rec["frame"], z["frame"][-100:])
            or not np.array_equal(rec["time_s"], z["time_s"][-100:])
        ):
            raise ValueError("Unmatched warm trajectory")
        mean, std = (
            np.asarray(identity["transforms"]["fields"][k])[:, None, None, None]
            for k in ("mean", "std")
        )
        plane = radial.midplane(rec["standardized"] * std + mean, geo, list(SITES))
        st, sg, rho = components(plane)
        q = z["warm_C_values"][sm.METRICS.index("Qe"), np.array(list(SITES)) - 1]
        np.testing.assert_allclose(1.5 * EV * st * sg * rho, q, rtol=1e-10, atol=0)
        return np.stack((st, sg, rho, q), axis=1)


def records(root, model, cases, receipts):
    """Authenticate the terminal model, per-case reports, clocks and saved radial statistics."""
    result = root / "w01/result.json"
    if exports.digest(result) != load(root / "w01/results.json")["panel"]:
        raise ValueError("Changed publication ledger")
    report = load(result)
    revision = "67a291814935e8ff35b079238bfafc6062aa5715" if model == MSE else DESIGNS[model][0]
    if report["revision"] != revision or report["status"] != "complete":
        raise ValueError("Wrong production run")
    files = report["artifacts"]

    def verified(name):
        key = f"{model}/{name}"
        path = root / "post/evidence" / key
        exports.verify_file(path, files[key])
        return path

    identity = load(verified("identity.json"))
    end = load(verified("selection.json"))["terminal"]
    cfg = identity["settings"]
    if (
        identity["revision"] != revision
        or identity["split"] != exports.PIN
        or cfg["run"] != model
        or cfg["batch"] != (8 if model == DEEP else 4)
        or end["step"] != 400000
        or end["examples"] != 400000 * cfg["batch"]
        or end["checkpoint_sha256"] != files[f"{model}/recover/400000.pt"]["sha256"]
    ):
        raise ValueError("Wrong terminal checkpoint")
    for case, marker in zip(cases, cfg["validation_markers"], strict=True):
        info = load(verified(f"physics/{case.sid}.json"))
        with np.load(verified(f"metrics/{case.sid}.npz"), allow_pickle=False) as data:
            z = {k: data[k] for k in data if k.startswith(("tail_", "warm_"))}
            for k in ("frame", "time_s", "revision", "marker"):
                z[k] = data[k]
            if (
                str(data["sid"]) != case.sid
                or str(z["marker"]) != marker
                or tuple(data["metrics"]) != sm.METRICS
                or not np.array_equal(data["cells"], sm.INTERIOR)
            ):
                raise ValueError("Mismatched validation case or radius")
        if (
            info["sid"] != case.sid
            or info["checkpoint_sha256"] != end["checkpoint_sha256"]
            or info["cold"]["failure"]
            or info["cold"]["first"] != 1
            or info["cold"]["steps"] != len(z["frame"]) - 1
        ):
            raise ValueError("Incomplete trajectory")
        for prefix in ("warm", "tail"):
            window = info["windows"][prefix]
            if window["failure"] or window["steps"] != 100 or window["start"] != len(z["frame"]) - 100:
                raise ValueError("Unmatched terminal window")
            for suffix in ("values", "se", "flags", "invalid"):
                np.testing.assert_array_equal(z[f"{prefix}_B_{suffix}"], z[f"tail_B_{suffix}"])
        z["heat"] = heat_factors(
            root,
            receipts,
            case,
            model,
            files[f"{model}/warm/{case.sid}.npz"],
            identity,
            z,
            end["checkpoint_sha256"],
        )
        leads = info["windows"]["warm"]["horizon"]["leads"]
        if [r["lead_us"] for r in leads] != list(range(2, 201, 2)):
            raise ValueError("Incomplete trajectory correlations")
        z["memory"] = np.asarray([r["correlation"] for r in leads]).mean(1)
        yield z


def profiles(case, panels):
    ref = panels["deep"]
    for z in panels.values():
        for key in (
            "marker",
            "frame",
            "time_s",
            "revision",
            "tail_B_values",
            "tail_B_se",
            "tail_B_flags",
            "tail_A_values",
            "warm_I_values",
        ):
            np.testing.assert_array_equal(ref[key], z[key])
    for metric in METRICS:
        i = sm.METRICS.index(metric)
        for j, cell in enumerate(sm.INTERIOR):
            row = {
                "run": case.sid,
                "kappa": case.kappa,
                "delta": case.delta,
                "power_MW": case.power,
                "cell": cell,
                "x_cm": round((cell + 0.5) / 3 - 4, 6),
                "metric": metric,
                "earlier": ref["tail_A_values"][i, j],
                "input": ref["warm_I_values"][i, j],
            }
            for name, z in [("gkeyll", ref), *panels.items()]:
                prefix = "tail_B" if name == "gkeyll" else "warm_C"
                v = z[prefix + "_values"][i, j]
                se = z[prefix + "_se"][i, j]
                short, drift = z[prefix + "_flags"][i, j]
                if not np.isfinite(v) or (not short and not 0 <= se < np.inf):
                    raise ValueError("Unexpected warm profile gap")
                row[name] = v
                row[name + "_se"] = None if short else se
                row[name + "_short"] = int(short)
                row[name + "_drift"] = int(drift)
                if name != "gkeyll":
                    value = z["tail_C_values"][i, j]
                    gap = z["tail_C_invalid"][:2, j].any()
                    if np.isnan(value) != gap or np.isinf(value):
                        raise ValueError("Unexplained cold profile gap")
                    row["cold_" + name] = value
            yield row


def export(roots, receipts, dest):
    cases = exports.cohort("validation")
    streams = [
        records(p, name, cases, receipts) for p, name in zip(roots, MODELS.values(), strict=True)
    ]
    rows, memory, heat = [], [], []
    for case, *parts in zip(cases, *streams, strict=True):
        panels = dict(zip(MODELS, parts, strict=True))
        rows.extend(profiles(case, panels))
        for name, z in panels.items():
            for i, site in enumerate(SITES.values()):
                st, sg, rho, q = z["heat"][i]
                heat.append(
                    {
                        "run": case.sid,
                        "site": site,
                        "model": name,
                        "Te_rms": st,
                        "Gammae_rms": sg,
                        "correlation": rho,
                        "Qe": q,
                    }
                )
            for i, rho in enumerate(z["memory"]):
                memory.append({"run": case.sid, "model": name, "lead_us": 2 * (i + 1), "rho": rho})
        if case.sid == "00045":
            clock = panels["deep"]["time_s"][-101:-84]
            restart = read(HERE.parents[2] / "E3/restart-clocks.csv")
            times = [
                float(r["actual_us"]) for r in restart if r["state"] == "low" and r["branch"] == "d0"
            ]
            np.testing.assert_allclose((clock - clock[0]) * 1e6, times, atol=1e-8, rtol=0)
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "profiles.csv", rows)
    write(dest / "heat.csv", heat)
    write(dest / "memory.csv", memory)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", nargs=3, type=Path, required=True, metavar=("MSE", "RELATIVE", "DEEP"))
    cli.add_argument("--receipts", type=Path, required=True)
    cli.add_argument("--dest", type=Path, default=HERE)
    args = cli.parse_args()
    export(args.source, args.receipts, args.dest)
