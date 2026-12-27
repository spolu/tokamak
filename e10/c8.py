"""E10: frozen C8 FAFT. Read only the pinned checkpoint, validation tails and warm archive."""

import argparse
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from forecast import data, e5_inputs, e5_panel, exports
from forecast.mixers import SpatialAblation
from forecast.model import AxialT
from freerun import fidelity, inputs, setup

from . import probe
from .xl import temporal_gates

RUN = "xl-c8-boost"
REVISION = "5507d3e42705330446df91607d824f517169da50"
CHECKPOINT = "2be50fd4dfe03ec460d0c7ee8ae4a43b375dd98ef8464a5adfa85461d7a45aac"
LEDGER = "0b7d4efce8faa90ff863ab1e62cec84dd86faafb52bd3f5eaec1e069d55d0790"
ORIGINS = (49, 99, 149)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def guard(root, out):
    repo = exports.SPLIT.parent
    folders = (
        root,
        root / "xls5",
        out,
        out.parent,
        repo,
        repo / "e1",
        repo / "e10",
        repo / "results/E10",
        repo / "results/E10/c8",
    )
    if any(os.path.lexists(p / name) for p in folders for name in ("STOP", "HOLD")):
        raise RuntimeError("Stopped")


def archive(root):
    post = root / "xls5/post"
    ledger = post / "terminal-result.json"
    require(exports.digest(ledger) == LEDGER, "Changed archive manifest")
    report = json.loads(ledger.read_bytes())
    require(report["revision"] == REVISION and report["status"] == "complete", "Incomplete fit")
    files = report["artifacts"]
    key = f"{RUN}/selection.json"
    selection = post / "evidence" / key
    exports.verify_file(selection, files[key])
    q = json.loads(selection.read_bytes())
    require(
        q["terminal"] == q["selected"]
        and q["terminal"]["step"] == 400000
        and q["terminal"]["examples"] == 3200000
        and q["terminal"]["checkpoint_sha256"] == CHECKPOINT,
        "Wrong endpoint",
    )
    return files


def model_template():
    # The eight-frame architecture in xl_start.build at REVISION. No distributed launcher.
    model = AxialT(width=544, heads=17, depth=6, history=8)
    for i, block in enumerate(model.blocks):
        model.blocks[i] = SpatialAblation(block, "faft-zero")
    model.variant = "faft-zero"
    return model


def restore(path, files, markers):
    proof = files[f"{RUN}/recover/400000.pt"]
    require(proof["sha256"] == CHECKPOINT, "Checkpoint pin")
    exports.verify_file(path, proof)
    state = torch.load(path, weights_only=True, map_location="cpu")
    ident = state["identity"]
    settings = ident["settings"]
    require(
        state["run"] == settings["run"] == RUN
        and state["step"] == settings["updates"] == 400000
        and state["world"] == settings["world"] == 2,
        "Wrong run",
    )
    require(
        ident["revision"] == REVISION
        and ident["split"] == exports.PIN
        and ident["panel"] == "train220"
        and tuple(ident["field_order"]) == data.FIELDS
        and tuple(ident["static"]) == tuple(data.STATIC.items())
        and tuple(ident["controls"]) == data.CONTROLS,
        "Input layout",
    )
    require(
        ident["model"]
        == {"grid": data.GRID, "width": 544, "heads": 17, "depth": 6, "variant": "faft-zero"},
        "Unexpected architecture",
    )
    require(
        ident["history"] == settings["history"] == 8
        and settings["batch"] == 8
        and settings["horizon"] == 1
        and settings["seed"] == 17
        and settings["objective"] == "relative"
        and settings["startup_mix"] is True
        and settings["startup"]["sampling"]
        == "uniform_run_then_85pct_all_10pct_first100_5pct_first20",
        "Not reweighted C8 B8",
    )
    require(
        tuple(settings["validation_markers"]) == markers
        and tuple(settings["train_ids"]) == tuple(c.sid for c in e5_panel.training()),
        "Cohort mismatch",
    )
    info = dict(panel=ident["panel"], markers=ident["inputs"], **ident["transforms"])
    h = hashlib.sha256(json.dumps(info, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(
        h == files["panel/scales.json"]["sha256"] == settings["proofs"]["cache/scales.json"],
        "Transform mismatch",
    )
    model = model_template()
    model.load_state_dict(state["model"], strict=True)
    require(
        sum(p.numel() for p in model.parameters()) == 28049704
        and all(torch.isfinite(p).all() for p in model.parameters()),
        "Nonfinite or incomplete weights",
    )
    return model.eval().requires_grad_(False), e5_inputs.restore_scales(info)


def warm(root, files, run):
    key = f"{RUN}/warm/{run.case.sid}.npz"
    path = root / "xls5/post/fields" / key
    exports.verify_file(path, files[key])
    with np.load(path, allow_pickle=False) as rec:
        require(
            str(rec["checkpoint"]) == RUN
            and str(rec["sha256"]) == CHECKPOINT
            and str(rec["sid"]) == run.case.sid
            and str(rec["marker"]) == run.marker_sha256
            and int(rec["origin"]) == run.frame[99]
            and not str(rec["failure"]),
            "Wrong warm record",
        )
        for k, a in (("frame", run.frame), ("time_s", run.time_s)):
            np.testing.assert_array_equal(rec[k], a[-100:])
        z = rec["standardized"]
    require(
        z.dtype == np.float32 and z.shape == (100, 9, *data.GRID) and np.isfinite(z).all(),
        "Incomplete warm trajectory",
    )
    return z


def weight_summary(model):
    # Orthonormal sum and difference directions in standardized input coordinates.
    w = model.encoder.weight.detach().cpu().double().numpy()
    decoder = model.decoder.weight.detach().cpu().double().numpy().T
    basis = np.kron(np.eye(9), probe.directions())
    coords = w @ basis
    even = [probe.AXES.index(k) for k in ("mean", "x", "y", "xy")]
    _, s, v = np.linalg.svd(coords, full_matrices=False)
    top = v[:4]
    phi = top[:, 64:][:, even]
    pieces = {"potential": phi}
    for label, sign in (("difference", -1), ("common", 1)):
        pieces[label] = (top[:, 8:16] + sign * top[:, :8])[:, even] / np.sqrt(2)
    overlap = {name: float(np.sum(a**2) / 4) for name, a in pieces.items()}
    readout = np.linalg.svd(decoder @ basis, full_matrices=False)[2][:4]
    return {
        "singular": s[:4].tolist(),
        "fraction": float(np.sum(s[:4] ** 2) / np.sum(s**2)),
        "overlap": overlap,
        "right_vectors": top.tolist(),
        "decoder_fraction": ((readout.reshape(4, 9, 8) ** 2).sum(axis=(0, 2)) / 4).tolist(),
        "gains": probe.inspect(w)["gain"].tolist(),
    }


@contextmanager
def without_gradients(model):
    """Remove exactly the two pure perpendicular potential contrasts from the encoder."""
    w = model.encoder.weight
    saved = w.clone()
    q = torch.as_tensor(probe.potential_basis("x", "y"), dtype=w.dtype, device=w.device)
    try:
        w.sub_((saved @ q) @ q.T)
        yield
    finally:
        w.copy_(saved)


def shortened(model, args, n):
    """RoPE uses relative positions. Drop keys, queries and values before the suffix."""
    x, g, c = args
    old = model.history
    try:
        model.history = n
        return model(x[:, -n:], g, c)
    finally:
        model.history = old


def density_edits(x, fields, std, fraction):
    # Both edits have the same pointwise magnitude per channel even after normalization.
    imbalance = probe.fluctuations((fields[1].astype(float) - fields[0]) / 2)
    amplitude = torch.as_tensor(fraction * imbalance, dtype=x.dtype, device=x.device)
    for name, sign in (("difference", -1), ("common", 1)):
        delta = torch.zeros_like(x)
        delta[:, -1, 0] = sign * amplitude / float(std[0])
        delta[:, -1, 1] = amplitude / float(std[1])
        yield name, delta


def fields_mse(pred, truth):
    return (pred.double() - truth.double()).square().mean((0, 2, 3, 4)).numpy()


def moments(response, target):
    return probe.moments(response, target)[:, 0]


@torch.inference_mode()
def observe(model, run, scale, geo, t, device, guard_fn):
    x, g, c = args = tuple(
        torch.from_numpy(a[None]).to(device)
        for a in (
            scale.fields.apply(run.fields[t - 7 : t + 1], 1),
            scale.geometry.apply(run.geometry, 0),
            scale.controls.apply(run.controls, 0),
        )
    )
    guard_fn()
    full = model(*args).cpu()
    preds = {"full": full, "persist": x[:, -1].cpu()}
    for n in (1, 2, 4):
        preds[f"suffix_{n}"] = shortened(model, args, n).cpu()
    for layer in (*range(6), None):
        gates = torch.zeros((6, 17), device=device)
        gates[slice(None) if layer is None else layer] = -1
        with temporal_gates(model, gates):
            edited = model(*args).cpu()
        if layer is None:
            self_diff = float((edited - preds["suffix_1"]).square().mean().sqrt())
            require(self_diff < 5e-5, "Self-only attention did not recover single-frame output")
        else:
            preds[f"block_{layer + 1}"] = edited
    result = {"self_diff": np.array(self_diff), "full": full[0].numpy()}

    def response(delta):
        plus, minus = (
            model(v, g, c).cpu().numpy()[0].astype(float) for v in (x + delta, x - delta)
        )
        return (plus - minus) / 2

    for fraction in (10, 5) if t == 99 else (10,):
        for name, delta in density_edits(x, run.fields[t], scale.fields.std, fraction / 100):
            diff = response(delta)
            result[f"{name}_{fraction}"] = np.mean(diff**2, axis=(1, 2, 3))

    for axis, key in enumerate(("x", "y")):
        guard_fn()
        potential = probe.drive(axis)
        template = geo.tangent(result["full"][:1], potential, axis)
        parallel = geo.tangent(result["full"][:1], potential, axis, parallel_control=True)
        delta = torch.zeros_like(x)
        delta[:, :, probe.PHI] = torch.as_tensor(
            potential / scale.fields.std[probe.PHI], dtype=x.dtype, device=x.device
        )
        diff = probe.fluctuations(response(delta)[:1])
        result[key] = moments(diff, template)
        result[key + "_parallel"] = moments(diff, parallel)
        with without_gradients(model):
            if axis == 0:
                preds["no_xy"] = model(*args).cpu()
            result[key + "_cut"] = moments(probe.fluctuations(response(delta)[:1]), template)
        delta[:, :-1] = 0
        result[key + "_last"] = moments(probe.fluctuations(response(delta)[:1]), template)

    truth = torch.from_numpy(scale.fields.apply(run.fields[t + 1], 0)[None])
    for key, pred in preds.items():
        result["mse_" + key] = fields_mse(pred, truth)
    require(all(np.isfinite(a).all() for a in result.values()), "Nonfinite probe")
    return result


def run(root, weights, out, device, group):
    guard(root, out)
    torch.set_num_threads(3)
    setup.frozen()
    receipts = root / "h1/receipts"
    markers = inputs.prepare(receipts).validation
    files = archive(root)
    model, scale = restore(weights, files, markers)
    summary = weight_summary(model)
    model.to(device)
    cases = exports.cohort(group)
    require(group in ("pilot", "validation"), "Unsupported panel")
    if group == "validation":
        proofs = fidelity.tails(root / "fig11", cases)
    else:
        markers = dict(zip(e5_panel.training(), scale.markers, strict=True))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    records = {}
    start = time.monotonic()
    for i, case in enumerate(cases):
        guard(root, out)
        if group == "validation":
            item = fidelity.window(receipts, root / "fig11", case, markers[i], proofs[case.sid])
            saved = warm(root, files, item)
        else:
            item = data.load(root / "inputs", case)
            require(item.marker_sha256 == markers[case], "Pilot input mismatch")
        geo = probe.Geometry.from_export(receipts / case.prefix / "core/geometry.npz")
        for pos in ORIGINS if group == "validation" else (99,):
            t = len(item.frame) - 200 + pos
            row = observe(model, item, scale, geo, t, device, lambda: guard(root, out))
            pred = row.pop("full")
            if group == "validation" and pos == 99:
                delta = float(np.sqrt(np.mean((pred.astype(float) - saved[0]) ** 2)))
                require(delta < 5e-5, "Warm replay mismatch")
                row["replay_diff"] = np.array(delta)
            path = out / f"{case.sid}-{pos}.npz"
            with path.open("xb") as f:
                np.savez(f, **row)
            records[path.name] = exports.digest(path)
            print(
                path.stem,
                "reset",
                row["mse_full"].mean(),
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    with (out / "done.json").open("x") as f:
        json.dump(
            {
                "checkpoint": CHECKPOINT,
                "device": device,
                "group": group,
                "weights": summary,
                "files": records,
            },
            f,
            sort_keys=True,
            allow_nan=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--group", choices=("pilot", "validation"), required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(**vars(parser.parse_args()))
