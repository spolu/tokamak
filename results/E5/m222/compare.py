"""Join the two preregistered M222 panels at their verified terminal checkpoints."""

import argparse
from importlib import import_module
from itertools import combinations
from pathlib import Path

from forecast import exports
from freerun import e5_replay

from results.E5 import scorecard, site_errors
from results.E5.grid.curves import load, write

fg = import_module("results.E5.m-fghi.compare")
real = import_module("results.E5.m-real.compare")
replays = import_module("results.E5.m-overlap.replays")
FG_REV = "284e29e7bf1a15f906d0a40c4aad095b7406c73c"
REAL_REV = "d711f628823cbdfbd48fb996297bbba0a61c8750"
MODELS = {
    "m222": ("A", "MSE", "#356bc3"),
    "mf-f": ("F", "Relative L2", "#00786c"),
    "mf-g": ("G", "Radial MSE", "#c84d0e"),
    "mf-h": ("H", "Temperature variance", "#904495"),
    "mf-i": ("I", "Ion heat flux", "#966315"),
    "mr-010": ("λ 0.1", "Realizability", "#0886ac"),
    "mr-030": ("λ 0.3", "Realizability", "#69791c"),
    "mo-d": ("D · λ 1", "Realizability", "#bb305c"),
}


def verified(controls, df, pair, quad):
    first, _, left = fg.reduce(controls, quad, FG_REV, tuple(fg.LABELS))
    second, _, right = real.reduce(controls, df, pair, REAL_REV, tuple(real.LABELS))
    if left.keys() & right.keys() != {"m222"} or left.keys() | right.keys() != MODELS.keys():
        raise ValueError("Wrong terminal roster")
    if [r for r in first if r["run"] == "m222"] != [r for r in second if r["run"] == "m222"]:
        raise ValueError("Control mismatch")
    rows = first + [r for r in second if r["run"] != "m222"]
    sources = {m: (left | right)[m] for m in MODELS}
    return rows, sources


def collect(controls, df, pair, quad, dest):
    rows, sources = verified(controls, df, pair, quad)
    cases = exports.cohort("validation")
    ids = [c.sid for c in cases]
    full = {r["run"]: r for r in rows if r["scope"] == "full"}
    clocks, panels, ends, scores, seen = {}, {}, {}, {}, set()
    for name, src in sources.items():
        folder = src / name
        selection = load(folder / "selection.json")
        t = ends[name] = selection["terminal"]
        if (
            full[name]["step"] != t["step"]
            or t["step"] != 400_000
            or selection["selected"] != t
            or t["checkpoint_sha256"] in seen
        ):
            raise ValueError("Unexpected endpoint, selection or duplicate checkpoint")
        seen.add(t["checkpoint_sha256"])
        panel = panels[name] = site_errors.endpoint(src, name, cases, full[name], clocks)
        persistence = load(src / "panel/persistence.json")["validation"]["mse"]
        limits = load(src / "panel/calibration.json")
        index = load(folder / "physics.json")
        if e5_replay.summary(folder, index["reports"], t["valid_loss"], persistence, limits) != index:
            raise ValueError("Replay summary changed")
        physics = scorecard.physics(src, name, cases, panel)
        passes = t["valid_loss"] < persistence
        if physics["warm_eligible"] != (
            passes and physics["warm_stable"] == 16 and physics["warm_power_pass"] == 21
        ):
            raise ValueError("Eligibility mismatch")
        scores[name] = {
            "label": MODELS[name][0],
            "objective": MODELS[name][1],
            "train_mse": full[name]["train"],
            "four_step_mse": t["valid_h4_loss"],
            "future_mse_8us": t["valid_lead_4"],
            "ranks": full[name]["ranks"],
            "optimizer_h100h": full[name]["optimizer_gpu_h"],
            "beats_persistence": passes,
            **physics,
        }
    available = site_errors.publish(dest, ids, panels, ends)
    summary, _ = site_errors.summarize(ids, panels, full)
    for support, data in (
        ("available", available),
        ("matched", site_errors.final_rows(summary, "matched")),
    ):
        write(dest / f"{support}.csv", [r | scores[r["model"]] for r in data])
    contrasts = [
        row
        for table, row in replays.site_contrasts(ids, panels, pairs=tuple(combinations(MODELS, 2)))
        if table == "site-pairs"
    ]
    if len(contrasts) != 28 * 9:
        raise ValueError("Expected every site and window for all 28 pairs")
    write(dest / "pairs.csv", contrasts)
    write(dest / "progress.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controls", "df", "pair", "quad", "dest"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    collect(args.controls, args.df, args.pair, args.quad, args.dest)
