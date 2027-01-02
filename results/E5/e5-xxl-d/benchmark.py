"""Calculate projected optimizer time from the two fixed-layout disposable probes."""

import argparse
import math
from importlib import import_module
from pathlib import Path

from forecast import e5_panel, e5_repeat

from results.E5.grid.curves import load, write

compare = import_module("results.E5.e5-xxl-d.compare")


def measurement(run, row):
    plan = compare.xxd.schedule(run)
    ranks = row["ranks"]
    rate = row["targets_s"]
    compare.require(
        row["run"] == run
        and ranks == 8
        and row["local_batch"] == 1
        and row["steps"] == 100
        and row["warmup"] == 8
        and math.isclose(rate * row["seconds"], 800)
        and all(
            0 < row[key] < math.inf
            for key in ("seconds", "targets_s", "predictions_s", "save_s", "device_bytes")
        )
        and 0 < row["peak_bytes"] < 0.90 * row["device_bytes"]
        and row["resume_exact"]
        and row["resume_max_abs"] == 0
        and row["restart_checks"] == {k: [] for k in e5_repeat.CHECKS},
        f"Invalid probe: {run}",
    )
    hours = plan.batch * plan.updates / rate / 3600
    return {
        "run": run,
        "ranks": ranks,
        "local_batch": row["local_batch"],
        "targets": plan.batch * plan.updates,
        "warmup_updates": plan.warmup,
        "probe_steps": row["steps"],
        "probe_seconds": row["seconds"],
        "targets_s": rate,
        "predictions_s": row["predictions_s"],
        "save_s": row["save_s"],
        "peak_gib": row["peak_bytes"] / 2**30,
        "relative_loss_delta": row["parity"]["relative"],
        "gradient_cosine": row["parity"]["cosine"],
        "resume_exact": row["resume_exact"],
        "optimizer_h_projected": hours,
        "optimizer_gpu_h_projected": hours * ranks,
    }


def export(dfr, long, short, dest, deployment):
    compare.verify_layout()
    ids = [case.sid for case in e5_panel.training()]
    _, stream, first = compare.overlap.verify(dfr, compare.D, ids)
    compare.require(first == compare.FIRST108, "Wrong reference draws")
    reference = load(dfr / compare.D / "identity.json")
    rows = []
    for run, source in zip(compare.RUNS, (long, short), strict=True):
        compare.verify_panel(source, run, deployment, reference, stream)
        rows.append(measurement(run, load(source / "panel/preflight.json")["rows"][run]))
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "benchmark.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dfr", "long", "short", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--deployment", required=True, help="Full Git SHA of the two XXL-D fits")
    export(**vars(parser.parse_args()))
