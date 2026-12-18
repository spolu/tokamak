"""Does the inferred time kernel help a tiny forecast of real density fluctuations?"""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.data import origins
from forecast.exports import cohort

from .ablate import CHECK_OFFSETS
from .experiment import write
from .probe import (
    DT,
    OFFSETS,
    PHI,
    REGIONS,
    centered,
    fluctuations,
    model_and_identity,
    pilot,
    samples,
    transform,
)


def translate(field, cells):
    """Periodic y shift by prescribed cells per x,z. Nyquist uses the real cosine."""
    n = field.shape[-2]
    k = 2 * np.pi * np.fft.rfftfreq(n)
    spectrum = np.fft.rfft(field, axis=-2)
    return np.fft.irfft(spectrum * np.exp(-1j * cells * k[:, None]), n=n, axis=-2)


def score(pred, truth):
    # Evaluate fluctuations, equal cells within each region separately.
    e = fluctuations(pred - truth)
    return np.stack([(e[:, s] ** 2).mean((1, 2, 3)) for s in REGIONS.values()])


def compare(history, truth, metric, phi_std, kernel):
    # Only d_x <phi>_y drives this surrogate. No future measurements. No fit.
    if np.ptp(metric.factor, axis=1).max() != 0:
        raise ValueError("This translation requires y-independent geometry")
    h = history[::-1].astype("f8")
    potential = h[:, PHI].mean(axis=-2, keepdims=True) * phi_std
    cells = DT * metric.factor[:, :1] * centered(potential, 1, metric.dx) / metric.dy
    current = cells[0]
    memory = np.einsum("t,txyz->xyz", kernel, cells)
    shifts = {
        "instant": current,
        "reversed": -current,
        "static_gain": current * kernel.sum(),
        "two_lag": kernel[0] * current + kernel[1] * cells[1],
        "kernel": memory,
        "reversed_kernel": -memory,
    }
    return {
        "copy": score(h[0], truth),
        "zero": score(np.zeros_like(h[0]), truth),
        **{name: score(translate(h[0], d), truth) for name, d in shifts.items()},
    }


def read(path):
    return json.loads(path.read_bytes())


def extract(trace):
    read(trace / "done.json")
    pooled = []
    for case in cohort("pilot"):
        records = [read(p) for p in sorted(trace.glob(case.sid + "-*.json"))]
        if len(records) != 4:
            raise ValueError("Incomplete discovery panel")
        pooled.append(
            np.sum([r["lag_projection"] for r in records], axis=0)
            / sum(r["denominator"] for r in records)
        )
    return np.mean(pooled, axis=0)


def remaining(eligible):
    # A sample spans [t-7,t+1]. Exclude every window touching discovery or check.
    used = eligible[-np.asarray((*OFFSETS, *CHECK_OFFSETS))]
    return eligible[(np.abs(eligible[:, None] - used) > 8).all(axis=1)]


def followup(sample, metric, scales, kernel):
    """Fixed unit-DC time rules, on all remaining pilot origins. Electron M0 only."""
    field = scales["fields"]
    density = (sample.fields[:, 0].astype("f8") - field.mean[0]) / field.std[0]
    phi = sample.fields[:, PHI].mean(axis=-2, keepdims=True, dtype="f8")
    velocity = DT * metric.factor[:, :1] * centered(phi, 1, metric.dx) / metric.dy
    eligible = remaining(origins(sample.frame))
    scores = {}
    for start in range(0, len(eligible), 16):
        t = eligible[start : start + 16]
        cur, prev = velocity[t], velocity[t - 1]
        memory = np.einsum("l,tlxyz->txyz", kernel, velocity[t[:, None] - np.arange(8)])
        shifts = {
            "instant": cur,
            "reversed": -cur,
            "static_gain": kernel.sum() * cur,
            "kernel": memory,
            "unit_kernel": memory / kernel.sum(),
            "unit_two_lag": (kernel[0] * cur + kernel[1] * prev) / (kernel[0] + kernel[1]),
            "half_ahead": 1.5 * cur - 0.5 * prev,
            "full_ahead": 2 * cur - prev,
            "half_behind": 0.5 * (cur + prev),
        }
        now, truth = density[t], density[t + 1]
        current = {
            "copy": score(now, truth),
            "zero": score(np.zeros_like(now), truth),
            **{k: score(translate(now, d), truth) for k, d in shifts.items()},
        }
        for name, value in current.items():
            scores[name] = scores.get(name, 0) + value.sum(axis=1)
    return {"origins": len(eligible), "mse": {k: v / len(eligible) for k, v in scores.items()}}


def run(args):
    import torch

    torch.set_num_threads(6)
    model, identity = model_and_identity("h1", args.checkpoint, args.sha256)
    scales = transform(identity)
    kernel = extract(args.trace)
    args.output.mkdir(parents=True, exist_ok=False)
    for case in cohort("pilot"):
        sample, metric = pilot(args.inputs, case, identity)
        extra = followup(sample, metric, scales, kernel)
        write(args.output / f"follow-{case.sid}.json", extra)
        print(case.sid, extra["origins"], "origins", flush=True)
        for t, h, g, c, truth in samples(sample, scales, CHECK_OFFSETS):
            results = compare(h, truth, metric, scales["fields"].std[PHI], kernel)
            with torch.inference_mode():
                pred = (
                    model(*(torch.from_numpy(a[None]) for a in (h, g, c)))[0].numpy().astype("f8")
                )
            results["h1"] = score(pred, truth)
            results["cpu_mse"] = ((pred - truth) ** 2).mean(axis=(1, 2, 3))
            write(args.output / f"{case.sid}-{t}.json", results)
    write(args.output / "done.json", {"kernel": kernel})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("trace", type=Path)
    run(parser.parse_args())
