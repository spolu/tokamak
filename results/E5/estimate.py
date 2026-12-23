"""Offline E5 estimates. No cloud calls, data loading, optimizer updates or GPU allocation."""

import argparse
import math

from forecast import e5
from forecast.data import FIELDS, GRID

TRAIN = 224
VALID = 16
VALID_FRAMES = 12_656
FRAME_BYTES = math.prod(GRID) * len(FIELDS) * 4
RATE = 27.4  # XL targets/s, H100 PCIe, physical batch four.
EVAL_RATE = 58.0  # BF16 forward predictions/s, estimated from E4b.
CHECKPOINT_S = 8.1  # XL non-training, non-scoring overhead per recovery interval.
FIXED_H = 2.0  # Per-fit allowance: staging, preflight, terminal physics and verification.
HOURLY = 2.8665  # EUR before tax, H100-1-80G, Paris 2 catalog on 23 December.


def dense(width, inner):
    # Per token: time QKV/out + MLP, down/up, radial and parallel QKV/out.
    return 12 * width**2 + 2 * width * inner + 8 * inner**2


def factors(size):
    if size == "xl":
        return (1.0, 1.0, 1.0)
    if size != "xxl":
        raise ValueError("Expected XL or XXL")
    linear = 1024 / 544
    quadratic = dense(1024, 512) / dense(544, 288)
    return linear, math.sqrt(linear * quadratic), quadratic


def hours(run, frames, multiplier):
    plan = e5.schedule(run)
    size, targets = e5.RUNS[run]
    checks = plan.updates // plan.recover_every
    # Monitor both panels at reset and only validation on four free leads.
    monitor = 16 * (TRAIN + VALID + 4 * VALID)
    validation = (VALID_FRAMES - 32 * VALID) + 4 * (VALID_FRAMES - 35 * VALID)
    score_frames = (checks + 1) * monitor + len(plan.select_at) * validation + frames - 32 * TRAIN
    train = targets / RATE * multiplier / 3600
    scoring = score_frames / EVAL_RATE * multiplier / 3600
    storage = checks * CHECKPOINT_S * e5.PARAMETERS[size] / e5.PARAMETERS["xl"] / 3600
    return train, train + scoring + storage + FIXED_H


def main(frames):
    if frames <= 35 * TRAIN:
        raise ValueError("Insufficient train224 frames")
    print(
        f"{frames:,} frames, {frames - TRAIN:,} targets; {(frames + VALID_FRAMES) * FRAME_BYTES / 2**30:.2f} GiB with validation"
    )
    print("run              nominal passes     training h     worker h     GPU EUR")
    for run, (size, targets) in e5.RUNS.items():
        print(f"{run:<17}{targets / (frames - TRAIN):>7.2f}")
        for scenario, factor in zip(("linear", "central", "dense"), factors(size), strict=True):
            if size == "xl" and scenario != "central":
                continue
            train, total = hours(run, frames, factor)
            print(f"  {scenario:<26} {train:>15.2f} {total:>12.2f} {HOURLY * total:>11.2f}")
    for i, scenario in enumerate(("linear", "central", "dense")):
        a, b, c = [hours(k, frames, factors(s)[i])[1] for k, (s, _) in e5.RUNS.items()]
        print(
            f"{scenario}: {a + b + c:.1f} GPU-h, EUR {(a + b + c) * HOURLY:.0f} compute only; "
            f"2 GPUs {max(a + b, c):.1f} h, 3 GPUs {max(a, b, c):.1f} h"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train-frames", type=int, default=TRAIN * 820)
    main(cli.parse_args().train_frames)
