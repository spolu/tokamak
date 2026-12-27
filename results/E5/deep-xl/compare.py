"""Paired Deep XL B8/C8 forecasts from authenticated off-host scores, not training losses."""

import argparse
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from results.E5.grid.curves import load, write
from results.E5.startup import compare

PIN = "ebbaa3f0242a689e303987511f07820060db0086"
LABELS = {
    "dxl-mse": ("MSE", "#1566a5"),
    "dxl-relative": ("Relative L2", "#b7470d"),
}
A, B = LABELS


def check_pair(source, ids):
    import deep_xl as dx
    from forecast import e5_repeat, exports, startup

    draws = source / "panel/draws.json"
    streams = load(draws)
    if (
        set(streams) != set(LABELS)
        or streams[A] != streams[B]
        or set(streams[A]) != {str(step) for step in range(10_000, 400_001, 10_000)}
    ):
        raise ValueError("Unpaired draws")
    proof = load(source / "panel/preflight.json")
    initial = proof["initial"][dx.SIZE]
    if proof["revision"] != PIN or not re.fullmatch("[0-9a-f]{64}", initial):
        raise ValueError("Wrong deployment")
    contracts = []
    for run in LABELS:
        data = load(source / run / "identity.json")
        cfg = data["settings"]
        probe = proof["rows"][run]
        for k, v in asdict(dx.schedule(run)).items():
            if cfg[k] != (list(v) if isinstance(v, tuple) else v):
                raise ValueError(f"Changed setting: {k}")
        if (
            data["revision"] != PIN
            or data["split"] != exports.PIN
            or data["history"] != 8
            or data["panel"] != "train220"
            or data["model"]["depth"] != 12
            or data["model"]["width"] != 736
            or data["model"]["heads"] != 23
            or data["model"]["variant"] != "faft-zero"
            or cfg["mlp_width"] != 2656
            or cfg.pop("run") != run
            or cfg.pop("devices") != list(dx.DEVICES[run])
            or cfg.pop("objective") != dx.LOSSES[run]
            or probe["objective"] != dx.LOSSES[run]
            or cfg["world"] != 4
            or cfg["deterministic"] != e5_repeat.policy()
            or cfg["startup"] != startup.policy(180783, mix=True)
            or cfg["train_ids"] != ids
            or cfg["proofs"]["draws.json"] != exports.digest(draws)
            or cfg["initial_sha256"] != initial
            or probe["initial_sha256"] != initial
        ):
            raise ValueError("Wrong Deep XL contract")
        contracts.append(data)
    if contracts[0] != contracts[1]:
        raise ValueError("Unmatched inputs or settings")


def export(source, dest):
    import deep_xl as dx

    rows, scores = compare.collect(source, dx, check_pair)
    np.testing.assert_array_equal(scores[A, "monitor", 0], scores[B, "monitor", 0])
    zero = [row["train"] for row in rows if not row["step"]]
    if len(zero) != 2 or zero[0] != zero[1]:
        raise ValueError("Different initial training monitors")
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "progress.csv", rows)
    paired = list(compare.comparisons(scores, pairs=((A, B),)))
    if paired:
        write(dest / "matched.csv", paired)


def plot(dest):
    compare.plot(
        dest,
        labels=LABELS,
        gpus=4,
        name="Deep XL",
        title="MSE vs relative L2 with eight history frames",
        caption="12 blocks · 96.0M parameters · B8 · identical reweighted draws. All curves show standardized MSE, irrespective of the training loss.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--dest", type=Path, default=Path(__file__).parent)
    args = cli.parse_args()
    if args.source:
        export(args.source, args.dest)
    plot(args.dest)
