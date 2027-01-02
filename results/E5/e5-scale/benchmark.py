"""Export matched, disposable rank probes; no training or checkpoint access."""

import argparse
import math
from importlib import import_module
from pathlib import Path

from forecast import e5_panel, e5_repeat

from results.E5.grid.curves import load, write

compare = import_module("results.E5.e5-scale.compare")
require = compare.require


def measurements(probe):
    """Report throughput per fit, not per host. Use the fixed physical batch."""
    records = []
    baseline = {}
    last = 0
    for phase, ranks in (("two", 2), ("rows", 4)):
        rows = probe[phase]
        require(set(rows) == set(compare.PAIR), "Wrong benchmark roster")
        starts = [row["started"] for row in rows.values()]
        ends = [row["started"] + row["seconds"] for row in rows.values()]
        shortest = min(row["seconds"] for row in rows.values())
        require(
            min(starts) > last and min(ends) - max(starts) > 0.9 * shortest,
            "Expected simultaneous probes, two ranks first",
        )
        last = max(ends)
        for run in compare.PAIR:
            row = rows[run]
            rate = row["targets_s"]
            require(
                row["run"] == run
                and row["ranks"] == ranks
                and ranks * row["local_batch"] == 8
                and row["warmup"] == 8
                and row["steps"] == 100
                and math.isclose(rate * row["seconds"], 800)
                and all(
                    math.isfinite(row[k]) and row[k] > 0
                    for k in ("targets_s", "predictions_s", "seconds", "save_s")
                )
                and row["resume_exact"]
                and row["resume_max_abs"] == 0
                and row["restart_checks"] == {k: [] for k in e5_repeat.CHECKS},
                f"Invalid probe: {run}",
            )
            speedup = rate / baseline.setdefault(run, rate)
            records.append(
                {
                    "run": run,
                    "ranks": ranks,
                    "local_batch": row["local_batch"],
                    "training_seconds": row["seconds"],
                    "targets_s": rate,
                    "targets_s_per_gpu": rate / ranks,
                    "speedup_vs_two": speedup,
                    "efficiency_vs_two": speedup * 2 / ranks,
                    "optimizer_h_projected": 3_200_000 / rate / 3600,
                    "optimizer_gpu_h_projected": 3_200_000 * ranks / rate / 3600,
                    "predictions_s": row["predictions_s"],
                    "save_s": row["save_s"],
                    "peak_gib": row["peak_bytes"] / 2**30,
                    "relative_loss_delta": row["parity"]["relative"],
                    "gradient_cosine": row["parity"]["cosine"],
                    "resume_exact": row["resume_exact"],
                }
            )
    return records


def export(dfr, pair, deployment, dest):
    ids = [case.sid for case in e5_panel.training()]
    _, draws, first = compare.overlap.verify(dfr, compare.D, ids)
    ref = load(dfr / compare.D / "identity.json")
    compare.verify_panel(pair, deployment, ref, draws, first)
    rows = measurements(load(pair / "panel/preflight.json"))
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "benchmark.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dfr", "pair", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--deployment", required=True, help="Full campaign deployment SHA")
    export(**vars(parser.parse_args()))
