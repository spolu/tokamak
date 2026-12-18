"""Check the head hypothesis on disjoint late windows, not the attribution origins."""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch
from forecast.exports import cohort

from .circuit import trace
from .experiment import Forecast, squared_error, write
from .probe import (
    PHI,
    drive,
    fluctuations,
    fresh_model,
    interventions,
    model_and_identity,
    moments,
    pilot,
    samples,
    transform,
)

# One-based temporal block and head indices. Fixed after the first gradient pass.
TARGET = ((1, 3), (2, 5), (2, 6))
CHECK_OFFSETS = (196, 146, 96, 46)
HEAD_OFFSET = 96


def triples():
    for a in range(1, 7):
        for b, c in itertools.combinations(range(1, 7), 2):
            yield ((1, a), (2, b), (2, c))


def mask_for(model, triple, device):
    n = len(model.blocks)
    v = torch.zeros((n, model.blocks[0].time.heads), dtype=torch.bool)
    for layer, head in triple:
        v[layer - 1, head - 1] = True
    return v.to(device)


def cut_heads(f, metric, truth, baseline):
    # Use the intact forecast as a *fixed* projection direction for every intervention.
    v = drive(0)
    target = metric.tangent(baseline, v, 0)
    change = torch.zeros_like(f.x)
    change[:, -2, PHI] = torch.tensor(v / f.phi_std, device=f.x.device, dtype=f.x.dtype)
    rows = []
    for triple in [(), *triples()]:
        mask = mask_for(f.model, triple, f.x.device)

        def predict(x, mask=mask):
            y = trace(f.model, x, f.g, f.c, replace=mask)[0]
            return y[0].cpu().numpy().astype("f8")

        pred = predict(f.x)
        if not triple:
            np.testing.assert_allclose(pred, baseline, atol=1e-5, rtol=1e-5)
        diff = fluctuations(predict(f.x + change) - predict(f.x - change)) * 0.5
        rows.append({"mse": squared_error(pred, truth), "terms": moments(diff, target)})
    return rows


def contrast(f, metric, truth, edits):
    p = f.predict()
    out = {}
    for j in (1, 2):
        shifted = np.roll(f.predict(f.x.roll(j, 4)), -j, 2)
        out[f"shift{j}"] = squared_error(shifted, truth)
        out[f"average{j}"] = squared_error((p + shifted) / 2, truth)
    v = drive(0)
    target = metric.tangent(p, v, 0)
    try:
        # Keep the original direction fixed even if the altered model becomes less accurate.
        for key in ("intact", "x", "y", "xy_pair", "mean", "z", *(f"null{i}" for i in range(4))):
            f.set_encoder(edits[key])
            out[key] = {
                "terms": moments(f.response(v), target),
                "mse": squared_error(f.predict(), truth),
            }
    finally:
        f.set_encoder(edits["intact"])
    return out


@torch.inference_mode()
def run(args):
    torch.set_num_threads(6)
    model, identity = model_and_identity("h1", args.checkpoint, args.sha256)
    edits = dict(
        interventions(
            model.encoder.weight.numpy().astype("f8"),
            fresh_model().encoder.weight.numpy().astype("f8"),
        )
    )
    model.to(args.device)
    scales = transform(identity)
    begin = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    for case in cohort("pilot"):
        sample, metric = pilot(args.inputs, case, identity)
        for offset, (t, h, g, c, truth) in zip(
            CHECK_OFFSETS, samples(sample, scales, CHECK_OFFSETS), strict=True
        ):
            f = Forecast(model, args.device, h, g, c, scales["fields"].std[PHI])
            obs = contrast(f, metric, truth, edits)
            if offset == HEAD_OFFSET:
                obs["heads"] = cut_heads(f, metric, truth, f.predict())
            write(args.output / f"{case.sid}-{t}.json", obs)
            print(case.sid, t, round(time.monotonic() - begin, 2), flush=True)
    write(args.output / "done.json", {"seconds": time.monotonic() - begin, "device": args.device})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(parser.parse_args())
