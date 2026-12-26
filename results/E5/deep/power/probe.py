"""One predicted step, same four input slots and geometry, change power only. No feedback."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import xxl_deep
from forecast import data, e5, e5_panel, exports, startup
from forecast.stats import Transform
from freerun import startup_metrics as sm

from e0 import moment9
from e0.physics import MASS
from results.E5.deep.compare import DESIGNS
from results.E5.deep.report.extract import DEEP, MODELS, MSE

POWERS = (0.1, 0.5, 1, 5)
ORIGINS = (0, 1, 2, 3, 25, 100, 350, 450)
CASES = tuple(c for c in exports.cohort("validation") if c.power == 1)


def load(p):
    return json.loads(p.read_bytes())


def identity(root, run):
    ledger = root / "w01/result.json"
    result = load(ledger)
    files = result["artifacts"]
    revision = "67a291814935e8ff35b079238bfafc6062aa5715" if run == MSE else DESIGNS[run][0]
    if (
        exports.digest(ledger) != load(root / "w01/results.json")["panel"]
        or result["status"] != "complete"
        or result["revision"] != revision
    ):
        raise ValueError("Wrong terminal report")
    folder = root / "post/evidence"
    for key in (
        f"{run}/identity.json",
        f"{run}/selection.json",
        "panel/scales.json",
        "panel/draws.json",
    ):
        exports.verify_file(folder / key, files[key])
    ident = load(folder / run / "identity.json")
    settings = ident["settings"]
    end = load(folder / run / "selection.json")["terminal"]
    proof = files[f"{run}/recover/400000.pt"]
    batch = 8 if run == DEEP else 4
    if (
        ident["split"] != exports.PIN
        or ident["revision"] != revision
        or ident["panel"] != "train220"
        or tuple(ident["field_order"]) != data.FIELDS
        or tuple(ident["controls"]) != data.CONTROLS
        or ident["history"] != 4
        or settings["horizon"] != 1
        or settings["run"] != run
        # Original B4 runs encode loss in the pinned run/revision, not an objective field.
        or settings.get("objective", "mse" if run == MSE else run)
        != ("mse" if run == MSE else "relative")
        or settings["startup"] != startup.policy(180783)
        or settings["batch"] != batch
        or settings["train_ids"] != [c.sid for c in e5_panel.training()]
        or settings["proofs"]["cache/scales.json"] != files["panel/scales.json"]["sha256"]
        or settings["proofs"]["draws.json"] != files["panel/draws.json"]["sha256"]
        or end["step"] != 400000
        or end["examples"] != 400000 * batch
        or end["checkpoint_sha256"] != proof["sha256"]
    ):
        raise ValueError("Unexpected model, scale or schedule")
    return ident, proof


def restore(root, name, path):
    run = MODELS[name]
    ident, proof = identity(root, run)
    exports.verify_file(path, proof)
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if (
        state["step"] != 400000
        or state["run"] != run
        or json.loads(json.dumps(state["identity"])) != ident
    ):
        raise ValueError("Changed checkpoint identity")
    model = xxl_deep.build(xxl_deep.SIZE) if run == DEEP else e5.build("xxl")
    model.load_state_dict(state["model"], strict=True)
    return model.eval(), ident


def history(frames, origin):
    """Use observed predecessors only. Pad with literal post-normalization zeros."""
    if not 0 <= origin < len(frames):
        raise ValueError("Missing origin")
    h = frames[max(0, origin - 3) : origin + 1]
    x = torch.zeros((4, *h.shape[1:]), dtype=frames.dtype)
    x[-len(h) :] = h
    return x


def volumes(geo):
    spacing = np.prod([np.diff(geo[k])[0] for k in "xyz"])
    w = np.asarray(geo["jacobgeo"], dtype=float) * spacing
    if not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError("Invalid cell volume")
    return w


def measure(x, base, geo, std):
    """Signed changes in cell-mean moment integrals over the simulated sector, not heat input."""
    w = volumes(geo)
    delta = x.astype(float) - base
    du = (delta[4:6] + delta[6:8]) * np.array([MASS["elc"], MASS["ion"]])[:, None, None, None] * 0.5 * w
    out = {}
    for i, sp in enumerate(("e", "i")):
        out["dK_" + sp] = du[i].sum()
        out["dK_inner3_" + sp] = du[i, :3].sum()
        out["dN_" + sp] = np.sum(delta[i] * w)
    out["step_rms"] = np.sqrt(np.mean((delta / std[:, None, None, None]) ** 2))
    out["invalid_density"] = int(moment9.nonpositive(x[None])[:, :2].sum())
    tr = sm.trace(x[None], geo)[0]
    for i, cell in enumerate((5, 12, 26)):
        for k in ("Ti", "Te"):
            val = tr[i, sm.TRACE.index(k)]
            out[f"{k}_{cell}"] = val if np.isfinite(val) else None
    return out


def input_data(inputs, case, ident):
    run = data.load(inputs, case)
    index = exports.cohort("validation").index(case)
    if run.marker_sha256 != ident["settings"]["validation_markers"][index]:
        raise ValueError("Changed validation run")
    with np.load(inputs / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
        geo = dict(g)
    return run, geo


@torch.inference_mode()
def evaluate(name, root, path, inputs, dest, guard, device="cpu"):
    guard()
    model, ident = restore(root, name, path)
    model = model.to(device)
    norm = {
        k: Transform(**{a: np.array(b) for a, b in v.items()}) for k, v in ident["transforms"].items()
    }
    f = norm["fields"]
    results, checks = [], []
    for case in CASES:
        guard()
        run, geo = input_data(inputs, case, ident)
        frames = torch.from_numpy(f.apply(run.fields[: max(ORIGINS) + 1], 1))
        g = torch.from_numpy(norm["geometry"].apply(run.geometry, 0))[None]
        ctrl = torch.from_numpy(
            norm["controls"].apply(np.array([[case.kappa, case.delta, p] for p in POWERS]), 1)
        )
        if not torch.equal(ctrl[:, :2], ctrl[0, :2].expand(4, 2)) or not torch.all(
            ctrl[1:, 2] > ctrl[:-1, 2]
        ):
            raise ValueError("Control mismatch")
        g, ctrl = g.to(device), ctrl.to(device)
        for origin in ORIGINS:
            h = history(frames, origin)[None].to(device)
            start = h.clone()
            static = g.clone()
            predictions = []
            for i in range(len(POWERS)):
                guard()
                y = model(h, g, ctrl[i : i + 1])[0].cpu()
                if (
                    y.dtype != torch.float32
                    or not torch.isfinite(y).all()
                    or not torch.equal(h, start)
                    or not torch.equal(g, static)
                ):
                    raise ValueError("Invalid prediction or input mutation")
                predictions.append(y.numpy().copy())
            for p, pred in zip(POWERS, predictions, strict=True):
                x = pred * f.std[:, None, None, None] + f.mean[:, None, None, None]
                row = {
                    "run": case.sid,
                    "kappa": case.kappa,
                    "delta": case.delta,
                    "origin": origin,
                    "model": name,
                    "power_MW": p,
                }
                row.update(measure(x, run.fields[origin], geo, f.std))
                row["rms_vs_1MW"] = np.sqrt(np.mean((pred.astype(float) - predictions[2]) ** 2))
                results.append(row)
            if origin == 0:
                # Compare the unmodified control with the independent archived GPU replay.
                key = f"{MODELS[name]}/metrics/{case.sid}.npz"
                evidence = root / "post/evidence" / key
                exports.verify_file(evidence, load(root / "w01/result.json")["artifacts"][key])
                with np.load(evidence, allow_pickle=False) as z:
                    for i, cell in enumerate((5, 12, 26)):
                        for k in ("Ti", "Te"):
                            # Retain tight ratio mismatches explicitly. Temperature divides by
                            # density and is ill-conditioned in the far SOL; it is not dK.
                            value = results[-2][f"{k}_{cell}"]
                            ref = z["cold_trace"][0, i, sm.TRACE.index(k)]
                            if (value is None) != np.isnan(ref):
                                raise ValueError("Changed density support")
                            checks.append(
                                {
                                    "run": case.sid,
                                    "model": name,
                                    "cell": cell,
                                    "field": k,
                                    "observed": value,
                                    "archived": ref if np.isfinite(ref) else None,
                                    "tight": int(np.isclose(value, ref, rtol=2e-4, atol=0.01))
                                    if value is not None
                                    else None,
                                }
                            )
            print(name, case.sid, origin, len(results), flush=True)
        del run, frames
    guard()
    dest.mkdir(exist_ok=True, parents=True)
    for key, rows in ((name + "-checks", checks), (name, results)):
        with (dest / f"{key}.csv").open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, choices=MODELS)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    for k in ("root", "path", "inputs", "dest"):
        parser.add_argument("--" + k, required=True, type=Path)
    args = parser.parse_args()

    def guard():
        for p in (args.root, args.inputs, args.dest, args.path.parent, Path.cwd(), Path.cwd().parent):
            if any((p / f).exists() for f in ("HOLD", "STOP")):
                raise RuntimeError("Stopped")

    torch.set_num_threads(6)
    evaluate(**vars(args), guard=guard)


if __name__ == "__main__":
    main()
