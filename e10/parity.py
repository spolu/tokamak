"""Check the patch-origin artifact on a separate systematic pilot sample."""

import argparse
from pathlib import Path

import numpy as np
import torch
from forecast.data import origins
from forecast.exports import cohort

from .experiment import Forecast, squared_error, write
from .probe import PHI, fluctuations, model_and_identity, pilot, samples, transform
from .rule import remaining

COUNT = 32


def offsets(frame):
    eligible = origins(frame)
    free = remaining(eligible)
    picks = free[((np.arange(COUNT) + 0.5) * len(free) / COUNT).astype(int)]
    if (np.diff(picks) < 9).any():
        raise ValueError("Overlapping parity sample")
    return len(eligible) - np.searchsorted(eligible, picks)


def compare(f, truth):
    p = f.predict()
    q, r = (np.roll(f.predict(f.x.roll(i, 4)), -i, 2) for i in (1, 2))
    predictions = {
        "intact": p,
        "shift1": q,
        "shift2": r,
        "average1": (p + q) / 2,
        "average2": (p + r) / 2,
    }
    return {
        k: np.stack(
            [
                squared_error(y, truth),
                np.mean(fluctuations(y) ** 2, axis=(1, 2, 3)),
                np.mean(fluctuations(truth) ** 2, axis=(1, 2, 3)),
            ]
        )
        for k, y in predictions.items()
    }


@torch.inference_mode()
def run(args):
    torch.set_num_threads(6)
    model, identity = model_and_identity("h1", args.checkpoint, args.sha256)
    model.to(args.device)
    scales = transform(identity)
    args.output.mkdir(parents=True, exist_ok=False)
    by_run = []
    for case in cohort("pilot"):
        sample, _ = pilot(args.inputs, case, identity)
        if np.any(np.ptp(sample.geometry, axis=-2) != 0):
            raise ValueError("Geometry varies across y")
        rows = []
        for _, h, g, c, truth in samples(sample, scales, offsets(sample.frame)):
            f = Forecast(model, args.device, h, g, c, scales["fields"].std[PHI])
            rows.append(compare(f, truth))
        means = {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}
        by_run.append(means)
        print(case.sid, means["intact"][0].mean(), means["average1"][0].mean(), flush=True)
    stats = {"count_per_run": COUNT, "runs": [case.sid for case in cohort("pilot")]}
    for k in by_run[0]:
        mse, power, truth = np.stack([r[k] for r in by_run], axis=1)
        stats[k] = {
            "mse": mse.mean(axis=1),
            "by_field": mse.mean(axis=0),
            "relative_rms": np.sqrt(power).mean(axis=0) / np.sqrt(truth).mean(axis=0),
        }
    write(args.output / "parity.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(parser.parse_args())
