"""Replot published XXL terminal measurements on the XL C4 flux axes."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from results.E5 import endpoints
from results.E5.startup.interim import plot_pair

ROOT = Path(__file__).parent
PIN = "6f3ac871f99ebf16b365510b847d6808dec6984c4e7bf58c347c8735f5d327b5"
DEEP = "xxl-d12-relative-b8"
CONTROLS = {"xxl-1.6m": ("mse", "XXL · MSE B4"), "relative": ("relative", "XXL · relative L2 B4")}


def render(source, dest):
    if hashlib.sha256(source.read_bytes()).hexdigest() != PIN:
        raise ValueError("Changed Deep XXL flux table")
    with source.open() as f:
        rows = list(csv.DictReader(f))
    current = endpoints.load(ROOT / "c4", "separatrix")

    def references(table):
        return {(r["run"], r["window"]): r for r in table if r["model"] == "Gkeyll"}

    ref = references(rows)
    if len(ref) != 48 or ref != references(current):
        raise ValueError("Different Gkeyll reference windows")
    ratios = [float(r["ratio"]) for r in current if r["ratio"]]
    limits = min(-0.15, min(ratios) * 1.25), max(1.6, max(ratios) * 1.2)
    dest.mkdir(exist_ok=True, parents=True)
    for key, (tag, label) in CONTROLS.items():
        models = {key: (label, "#315882"), DEEP: ("Deep XXL · relative L2 B8", "#c45311")}
        panel = [r for r in rows if r["model"] in ("Gkeyll", *models)]
        for row in panel:
            base = ref[row["run"], row["window"]]
            if any(row[k] != base[k] for k in ("kappa", "delta", "power_MW")):
                raise ValueError("Different validation case")
            value = float(row["exb_turb"]) / float(base["exb_turb"])
            if (
                not np.isfinite(value)
                or value != float(row["ratio"])
                or int(row["half"]) != int(value >= 0.5)
            ):
                raise ValueError("Flux ratio mismatch")
        plot_pair(
            panel,
            dest / f"deep-vs-{tag}.png",
            models,
            "XXL · Turbulent particle transport",
            "Cold: G₀ alone, then feedback. Warm: 4 observed frames, then 100 predictions. Both: 400k updates. B4: 1.6M targets. B8: 3.2M. Negative ratios point inward.",
            limits=limits,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--dest", type=Path, default=ROOT / "xxl")
    args = cli.parse_args()
    render(args.source, args.dest)
