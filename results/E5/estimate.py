"""E5 single-node planning. No cloud calls, data loading, optimizer updates or GPU allocation."""

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

from forecast import e5
from forecast.data import FIELDS, GRID
from forecast.e5_panel import TRAIN, VALID

TRAIN_FRAMES = 181_003  # E0 train220 closeout, 23 December.
VALID_FRAMES = 12_656
FRAME_BYTES = math.prod(GRID) * len(FIELDS) * 4
RATE = 27.4  # XL targets/s, H100 PCIe, global batch four.
EVAL_RATE = 58.0  # BF16 forward predictions/s, estimated from E4b.
CHECKPOINT_S = 8.1  # XL non-training, non-scoring overhead per recovery interval.
FIXED_H = 2.0  # Allowance per concurrent lane: shared staging, preflight, physics and audit.
NODE_HOURLY = 25.3308  # EUR before tax, entire H100-SXM-8-80G, Paris 2, 23 December.
GPUS = 8


def dense(width, inner):
    # Per token: time QKV/out + MLP, down/up, radial and parallel QKV/out.
    return 12 * width**2 + 2 * width * inner + 8 * inner**2


LINEAR = 1024 / 544
DENSE = dense(1024, 512) / dense(544, 288)
CENTRAL = math.sqrt(LINEAR * DENSE)
# Relative to the single-PCIe estimates, not measured DDP efficiencies.
SCENARIOS = {
    "central": (1.6, 2.6, CENTRAL),
    "faster groups": (1.7, 3.0, CENTRAL),
    "slower groups": (1.5, 2.4, CENTRAL),
    "dense XXL, slower groups": (1.5, 2.4, DENSE),
    "dense XXL, weak scaling": (1.3, 1.8, DENSE),
}


@dataclass(frozen=True)
class Rates:
    train: float  # Global targets/s, NOT per rank.
    score: float  # Global predictions/s, including all leads.
    checkpoint: float  # Seconds per immutable save, including readback.

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in (self.train, self.score, self.checkpoint)):
            raise ValueError("Expected positive finite rates and checkpoint time")


def assumed(pair, quad, slowdown):
    return {
        "xl": Rates(RATE * pair, EVAL_RATE * pair, CHECKPOINT_S),
        "xxl": Rates(
            RATE * quad / slowdown,
            EVAL_RATE * quad / slowdown,
            CHECKPOINT_S * e5.PARAMETERS["xxl"] / e5.PARAMETERS["xl"],
        ),
    }


def measured():
    """Conservative per-column rates from the simultaneous 2 + 2 + 4 train32 probe."""
    with Path(__file__).with_name("benchmark.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["phase"] == "concurrent"]
    if sorted(r["run"] for r in rows) != sorted(e5.RUNS):
        raise ValueError("Missing or repeated concurrent benchmark")
    for r in rows:
        n = len(e5.DEVICES[r["run"]])
        if (
            int(r["gpus"]) != n
            or int(r["local_batch"]) * n != 4
            or int(r["steps"]) < 100
            or r["resume_exact"] != "True"
            or not float(r["gradient_cosine"]) >= 0.98
            or not float(r["relative_loss_delta"]) <= 0.02
        ):
            raise ValueError("Unmatched probe configuration or failed parity")
    result = {}
    for size in e5.PARAMETERS:
        group = [r for r in rows if e5.RUNS[r["run"]][0] == size]
        result[size] = Rates(
            min(float(r["targets_s"]) for r in group),
            min(float(r["predictions_s"]) for r in group),
            max(float(r["save_s"]) for r in group),
        )
    return result


def hours(run, frames, rates, fixed=FIXED_H):
    if frames <= 35 * TRAIN or not math.isfinite(fixed) or fixed < 0:
        raise ValueError("Invalid frame count or overhead")
    plan = e5.schedule(run)
    _, targets = e5.RUNS[run]
    checks = plan.updates // plan.recover_every
    # Monitor both panels at reset and only validation on four free leads.
    monitor = 16 * (TRAIN + VALID + 4 * VALID)
    validation = (VALID_FRAMES - 32 * VALID) + 4 * (VALID_FRAMES - 35 * VALID)
    score_frames = (checks + 1) * monitor + len(plan.select_at) * validation + frames - 32 * TRAIN
    train = targets / rates.train / 3600
    scoring = score_frames / rates.score / 3600
    storage = checks * rates.checkpoint / 3600
    return train, train + scoring + storage + fixed


@dataclass(frozen=True)
class Node:
    lanes: dict[str, tuple[float, float]]

    @property
    def elapsed(self):
        return max(total for _, total in self.lanes.values())

    @property
    def paid_gpu_hours(self):
        return GPUS * self.elapsed

    @property
    def idle_tail(self):
        return sum(len(e5.DEVICES[k]) * (self.elapsed - t) for k, (_, t) in self.lanes.items())

    @property
    def compute_eur(self):
        return NODE_HOURLY * self.elapsed


def project(frames, rates, fixed=FIXED_H):
    devices = [gpu for run in e5.RUNS for gpu in e5.DEVICES[run]]
    if sorted(devices) != list(range(GPUS)):
        raise ValueError("Overlapping or unused GPU assignment")
    return Node({run: hours(run, frames, rates[size], fixed) for run, (size, _) in e5.RUNS.items()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train-frames", type=int, default=TRAIN_FRAMES)
    cli.add_argument("--fixed-hours", type=float, default=FIXED_H)
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--prior", action="store_true", help="Show the pre-probe scenarios.")
    source.add_argument(
        "--rates",
        type=float,
        nargs=6,
        metavar=("XL_TRAIN", "XL_SCORE", "XL_SAVE", "XXL_TRAIN", "XXL_SCORE", "XXL_SAVE"),
        help="Concurrent group targets/s, predictions/s and seconds/save; use the slower XL group.",
    )
    args = cli.parse_args()
    frames = args.train_frames
    if args.prior:
        configs = {k: assumed(*v) for k, v in SCENARIOS.items()}
    elif args.rates is not None:
        configs = {
            "supplied group rates": {"xl": Rates(*args.rates[:3]), "xxl": Rates(*args.rates[3:])}
        }
    else:
        rates = measured()
        configs = {"train32 probe rates": rates}
        for factor in (0.9, 0.8):
            configs[f"{factor:.0%} of probe throughput"] = {
                size: Rates(r.train * factor, r.score * factor, r.checkpoint)
                for size, r in rates.items()
            }
    print(
        f"{frames:,} frames, {frames - TRAIN:,} targets; {(frames + VALID_FRAMES) * FRAME_BYTES / 2**30:.2f} GiB with validation"
    )
    for i, (name, rates) in enumerate(configs.items()):
        node = project(frames, rates, args.fixed_hours)
        if not i:
            print("run           GPUs   passes     training h    finish h")
            for run, (train, total) in node.lanes.items():
                passes = e5.RUNS[run][1] / (frames - TRAIN)
                print(
                    f"{run:<14}{len(e5.DEVICES[run]):>4} {passes:>8.2f} {train:>14.2f} {total:>11.2f}"
                )
        print(
            f"{name}: {node.elapsed:.2f} h, {node.paid_gpu_hours:.1f} GPU-h incl. "
            f"{node.idle_tail:.1f} idle tail, EUR {node.compute_eur:.2f} compute only"
        )


if __name__ == "__main__":
    main()
