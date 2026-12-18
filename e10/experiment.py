"""E10 pilot, weight-guided perturbations on real histories. No fit or rollout feedback."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from forecast.exports import cohort

from .probe import (
    AMPLITUDE_V,
    FIELDS,
    GRID,
    HISTORY,
    PHI,
    SOURCES,
    drive,
    fluctuations,
    fresh_model,
    inspect,
    interventions,
    model_and_identity,
    moments,
    pilot,
    samples,
    split_pair,
    transform,
)


def write(path, values):
    with path.open("x") as f:
        json.dump(values, f, default=lambda a: a.tolist(), allow_nan=False, sort_keys=True)


class Forecast:
    """One history, static geometry and control. Truth never enters forecasts."""

    def __init__(self, model, device, history, geometry, controls, phi_std):
        self.model = model
        self.x, self.g, self.c = (
            torch.from_numpy(a[None]).to(device) for a in (history, geometry, controls)
        )
        self.phi_std = phi_std

    def predict(self, x=None):
        p = self.model(self.x if x is None else x, self.g, self.c)
        fields = p[0].cpu().numpy().astype("f8")
        if not np.isfinite(fields).all():
            raise FloatingPointError("Nonfinite prediction")
        return fields

    def response(self, phi, age=None):
        # Only phi changes. A None age is a coherent change at all eight lags.
        change = torch.as_tensor(phi / self.phi_std, dtype=self.x.dtype, device=self.x.device)
        h = torch.zeros_like(self.x)
        if age is None:
            h[:, :, PHI] = change
        else:
            h[:, HISTORY - 1 - age, PHI] = change
        diff = (self.predict(self.x + h) - self.predict(self.x - h)) * 0.5
        return fluctuations(diff)

    def set_encoder(self, value):
        self.model.encoder.weight.copy_(
            torch.as_tensor(value, dtype=self.x.dtype, device=self.x.device)
        )


def squared_error(y, truth):
    return ((y - truth) ** 2).mean(axis=(1, 2, 3))


def observe(f, metric, truth, edits, *, detailed):
    p = f.predict()
    out = {"terms": {}, "edits": {}, "mse": squared_error(p, truth)}
    terms = out["terms"]
    for axis, name in enumerate(("x", "y")):
        v = drive(axis)
        target = metric.tangent(p, v, axis)
        delta = f.response(v)
        terms[name] = moments(delta, target)
        terms[name + "_parallel"] = moments(
            delta, metric.tangent(p, v, axis, parallel_control=True)
        )
        if not detailed:
            continue
        half = 2 * f.response(0.5 * v)
        terms[name + "_half"] = moments(half, target)
        terms[name + "_linearity"] = moments(half - delta, delta)
        average, contrast = split_pair(v, axis)
        terms[name + "_mean"] = moments(f.response(average), target)
        terms[name + "_contrast"] = moments(f.response(contrast), target)
        out[name + "_input_fraction"] = float(np.sum(contrast**2) / np.sum(v**2))
    if not detailed:
        return out
    # Compare against a shift with no spatial gradient, matched in input RMS.
    x = drive(0)
    target = metric.tangent(p, x, 0)
    terms["constant"] = moments(f.response(np.full_like(x, AMPLITUDE_V / np.sqrt(2))), target)
    for i in range(HISTORY):
        terms[f"age{i}"] = moments(f.response(x, age=i), target)
    # Spatial sign reversals, same pointwise response rule and no refit.
    for n in (2, 4, 8):
        v = drive(0, n)
        terms[f"mode{n}"] = moments(f.response(v), metric.tangent(p, v, 0))
    # Moving the native input by one cell changes the patch partition. Two cells do not.
    for j in (1, 2, 4):
        shifted = np.roll(f.predict(f.x.roll(j, 4)), -j, 2)
        terms[f"shift{j}"] = moments(shifted - p, fluctuations(p))
    # Localized, energy-matched counterfactuals either inside or crossing patch boundaries.
    for j in (6, 7, 10, 11):
        pulse = np.zeros((GRID[0], 1, 1))
        pulse[j : j + 2, 0, 0] = [-AMPLITUDE_V, AMPLITUDE_V]
        response = f.response(pulse)
        out[f"pulse{j}"] = np.sum(response**2, axis=(2, 3))
    # Change weights only; evaluate the true next state. No perturbation of input or label.
    try:
        for name, value in edits.items():
            f.set_encoder(value)
            out["edits"][name] = (
                squared_error(f.predict(), truth) if name != "intact" else out["mse"]
            )
    finally:
        f.set_encoder(edits["intact"])
    return out


@torch.inference_mode()
def run(args):
    torch.set_num_threads(6)
    begin = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    initial = fresh_model()
    init = initial.encoder.weight.cpu().numpy().astype("f8")
    models = {"initial": initial}
    identity = None
    for name in SOURCES:
        model, metadata = model_and_identity(name, *getattr(args, name))
        if identity is not None and any(
            identity[k] != metadata[k] for k in ("inputs", "transforms")
        ):
            raise ValueError("Checkpoints disagree on data")
        models[name] = model
        identity = metadata
    scales = transform(identity)
    weights = {name: m.encoder.weight.cpu().numpy().astype("f8") for name, m in models.items()}
    report = {k: {"weight": inspect(a)} for k, a in weights.items()}
    for name in SOURCES:
        report[name]["update"] = inspect(weights[name] - init)
    write(args.output / "weights.json", report)
    edits = dict(interventions(weights["h1"], init))
    for model in models.values():
        model.to(args.device)
    print("verified all checkpoint weights", args.device, flush=True)
    for case in cohort("pilot"):
        sample, metric = pilot(args.inputs, case, identity)
        for t, h, g, c, truth in samples(sample, scales):
            rows = {}
            for name in ("h1", "warm", "scratch", "initial"):
                f = Forecast(models[name], args.device, h, g, c, scales["fields"].std[PHI])
                rows[name] = observe(f, metric, truth, edits, detailed=name == "h1")
            rows["persistence"] = squared_error(h[-1], truth)
            write(args.output / f"{case.sid}-{t}.json", rows)
            print(
                case.sid,
                t,
                "MSE",
                round(float(np.mean(rows["h1"]["mse"])), 5),
                round(time.monotonic() - begin, 2),
                "s",
                flush=True,
            )
    write(
        args.output / "done.json",
        {
            "seconds": time.monotonic() - begin,
            "device": args.device,
            "torch": str(torch.__version__),
            "fields": FIELDS,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    for key in SOURCES:
        parser.add_argument("--" + key, metavar=("CHECKPOINT", "SHA256"), nargs=2, required=True)
    args = parser.parse_args()
    for key in SOURCES:
        path, sha = getattr(args, key)
        setattr(args, key, (Path(path), sha))
    run(args)
