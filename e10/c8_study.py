"""E10: pilot calibration, new validation histories and fully causal four-step replacement."""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from forecast import exports

from . import c8, probe
from . import c8_formulas as laws
from . import c8_heads as hd
from . import c8_stencil as st
from . import c8_subspace as sub
from .c8 import require

FEEDBACK = ("intact", "self", "lag1", "lag7")


def geometry(root, item):
    return probe.Geometry.from_export(root / "h1/receipts" / item.case.prefix / "core/geometry.npz")


def features(tape, args, item, pos, geo):
    return laws.inputs(
        tape, args[0][0].cpu().numpy(), item.fields[-200:][pos - 1 : pos + 1, 8], geo
    )


def compare(x, y):
    rms = float(np.sqrt(np.mean((x - y) ** 2)))
    require(rms < 5e-5, "Direct and cached forecast disagree")
    return rms


def energy(a):
    return np.mean(a * a, axis=(1, 2, 3))


def calibrate(root, model, scales, device, out, check):
    check()
    start = time.monotonic()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    projection = np.linalg.qr(sub.projection(model, st.HEAD))[1]
    sums = {}
    direct, reconstruction, seen = [], [], []
    for item in st.pilots(root, scales, check):
        geo = geometry(root, item)
        for p in hd.POSITIONS:
            check()
            args = st.arguments(item, p, scales, device)
            tape = st.capture(model, args)
            replacement = np.zeros_like(tape.message)
            baseline = tape.predict(replacement)
            if p == 99:
                direct.append(compare(tape.direct(args, replacement), baseline))
            reconstruction.append(tape.reconstruction)
            f = features(tape, args, item, p, geo)
            for k, v in laws.sufficient(tape, f, projection, baseline).items():
                if k not in sums:
                    sums[k] = np.zeros_like(v)
                sums[k] += v
        seen.append(item.case.sid)
        print(item.case.sid, "calibration seconds", round(time.monotonic() - start, 1), flush=True)
    require(seen == [c.sid for c in exports.cohort("pilot")], "Wrong calibration cohort")
    params = laws.fit(sums)
    check()
    manifest = {
        "params.npz": hd.persist(out, "params.npz", **params),
        "fit.npz": hd.persist(out, "fit.npz", **sums, direct=direct, reconstruction=reconstruction),
    }
    hd.save(out, "pilot", device, manifest, positions=hd.POSITIONS, seen=seen)
    print("mean", params["mean"], "lag1", params["lag1"], "lag7", params["lag7"], flush=True)


def read_fit(folder):
    meta = json.loads((folder / "done.json").read_bytes())
    require(
        meta["checkpoint"] == c8.CHECKPOINT
        and meta["group"] == "pilot"
        and meta["seen"] == [c.sid for c in exports.cohort("pilot")]
        and tuple(meta["positions"]) == hd.POSITIONS
        and set(meta["files"]) == {"params.npz", "fit.npz"},
        "Not a pilot fit",
    )
    for file, h in meta["files"].items():
        require(exports.digest(folder / file) == h, "Changed fit")
    with np.load(folder / "fit.npz", allow_pickle=False) as rec:
        stats = dict(rec)
    with np.load(folder / "params.npz", allow_pickle=False) as rec:
        params = dict(rec)
    rebuilt = laws.fit(stats)
    require(set(rebuilt) == set(params), "Missing coefficients")
    for name in rebuilt:
        np.testing.assert_allclose(params[name], rebuilt[name], rtol=1e-8, atol=1e-11)
    return params, stats


def measure(model, item, pos, scales, device, params, geo, projection, check):
    args = st.arguments(item, pos, scales, device)
    tape = st.capture(model, args)
    f = features(tape, args, item, pos, geo)
    candidates = laws.replacements(tape, f, params)
    latest = tape.forecast
    direct = [compare(tape.predict(tape.message), latest)]
    truth = scales.fields.apply(item.fields[-200:][pos + 1], 0).astype(float)
    forecast, correction, messages = [energy(latest - truth)], [], []
    for name, value in candidates.items():
        check()
        pred = tape.predict(value)
        if (pos == st.ORIGINS[0] and name in ("self", "lag1", "lag7")) or (
            item.case == exports.cohort("validation")[0] and pos == st.ORIGINS[0]
        ):
            direct.append(compare(tape.direct(args, value), pred))
        if name == "self":
            density = laws.density_errors(f, params, latest[0] - pred[0])
        messages.append(np.sum(((value - tape.message) @ projection.T) ** 2))
        forecast.append(energy(pred - truth))
        correction.append(energy(pred - latest))
    # Absolute attention and projected differences are separate diagnostics.
    lag_energy = np.square((tape.lagged * tape.attention[1:, :, None]) @ projection.T).sum((1, 2))
    return {
        "forecast": np.stack(forecast),
        "correction": np.stack(correction),
        "messages": np.array(messages),
        "density": density,
        "direct": max(direct),
        "attention": tape.attention.mean(1),
        "attention_sq": (tape.attention**2).mean(1),
        "lag_energy": lag_energy,
        "reconstruction": tape.reconstruction,
    }


def rollout(model, args, coeff, check):
    x, g, c = args
    result = []
    context = nullcontext() if coeff is None else st.fixed(model, coeff)
    with context:
        for _ in range(4):
            check()
            pred = model(x, g, c)
            result.append(pred[0].cpu().double().numpy())
            x = torch.cat((x[:, 1:], pred[:, None]), 1)
    return np.stack(result)


def feedback(model, item, warm, scales, device, params, check):
    args = st.arguments(item, 99, scales, device)
    preds = np.stack(
        [rollout(model, args, coefs, check) for coefs in (None, (), params["lag1"], params["lag7"])]
    )
    replay = compare(preds[0, 0], warm)
    truth = scales.fields.apply(item.fields[-200:][100:104], 1).astype(float)
    # Confirm the old one-query intervention separately: modifying earlier queries is different.
    tape = st.capture(model, args)
    zeros = np.zeros_like(tape.message)
    check_self = energy(tape.direct(args, zeros) - truth[0])
    return {
        "truth": np.square(preds - truth).mean(axis=(-3, -2, -1)),
        "difference": np.square(preds[1:] - preds[0]).mean(axis=(-3, -2, -1)),
        "warm_self": check_self,
        "replay": replay,
    }


def evaluate(root, model, scales, markers, files, device, folder, group, check):
    params, _ = read_fit(folder / "pilot")
    out = folder / group
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    projection = np.linalg.qr(sub.projection(model, st.HEAD))[1]
    manifest = {}
    for item, _, warm in hd.histories(root, "heads", scales, markers, files, check):
        check()
        geo = geometry(root, item)
        if group == "feedback":
            name = f"{item.case.sid}-99.npz"
            manifest[name] = hd.persist(
                out, name, **feedback(model, item, warm, scales, device, params, check)
            )
        else:
            for p in st.ORIGINS:
                name = f"{item.case.sid}-{p}.npz"
                row = measure(model, item, p, scales, device, params, geo, projection, check)
                manifest[name] = hd.persist(out, name, **row)
        print(item.case.sid, group, "seconds", round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(
        out,
        "heads",
        device,
        manifest,
        fit=exports.digest(folder / "pilot/done.json"),
        group_type=group,
        rules=FEEDBACK if group == "feedback" else laws.RULES,
    )


@torch.inference_mode()
def run(root, weights, folder, device, group):
    def check():
        st.guard(root, folder / group)

    check()
    model, scales, markers, files = hd.prepare(root, weights, device)
    if group == "pilot":
        calibrate(root, model, scales, device, folder / group, check)
    else:
        evaluate(root, model, scales, markers, files, device, folder, group, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--group", choices=("pilot", "replacement", "feedback"), required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(**vars(parser.parse_args()))
