"""E5 M222: compare F–I with A at equal exposure, preserving each fit's optimizer clock."""

import argparse
import csv
import re
from importlib import import_module
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import m_fghi
import m_patch
import numpy as np
from forecast import e5_panel, exports

from results.E5 import site_errors
from results.E5.grid.curves import load, write
from results.E5.progress import METRICS
from results.E5.startup.compare import collect, comparisons

real = import_module("results.E5.m-real.compare")
overlap = real.overlap
require = overlap.require
A = overlap.A
RUNS = ("mf-f", "mf-g", "mf-h", "mf-i")
LABELS = {
    A: ("A   MSE", "#405673"),
    "mf-f": ("F   Relative", "#007b75"),
    "mf-g": ("G   Radial MSE", "#ca5310"),
    "mf-h": ("H   MSE + temperature variance", "#a54679"),
    "mf-i": ("I   MSE + ion heat", "#5444ae"),
}


def verify_panel(source, deployment, reference, stream, probe_draw):
    from forecast import fghi

    panel = source / "panel"
    probe = load(panel / "preflight.json")
    draws = load(panel / "draws.json")
    require(
        probe["revision"] == deployment and set(probe["rows"]) == set(draws) == set(RUNS),
        "Wrong F–I panel or deployment",
    )
    path = panel / "fghi.json"
    info = load(path)
    fghi.validate(info)
    digest = exports.digest(path)
    settings = reference["settings"]
    proofs = {key: exports.digest(panel / Path(key).name) for key in settings["proofs"]}
    for key, value in proofs.items():
        if key != "draws.json":
            require(settings["proofs"][key] == value, f"Changed {key}")
    for run in RUNS:
        policy = m_fghi.policy(run, info, digest)
        cfg = settings | {
            "run": run,
            "world": 2,
            "devices": list(m_fghi.DEVICES[run]),
            "objective": m_fghi.LOSSES[run],
            "proofs": proofs,
            "fghi_policy": policy,
        }
        row = probe["rows"][run]
        require(
            row["run"] == row["size"] == run
            and row["history"] == 4
            and row["startup_mix"] is True
            and row["ranks"] == 2
            and row["local_batch"] == 4
            and row["concurrent"] is True
            and row["resume_exact"] is True
            and row["warmup"] == 8
            and row["steps"] == 100
            and 0 <= row["parity"]["relative"] <= 0.02
            and row["parity"]["cosine"] >= 0.98
            and 0 < row["peak_bytes"] < 0.9 * row["device_bytes"]
            and row["objective"] == cfg["objective"]
            and row["fghi_policy"] == policy
            and "overlap_policy" not in row
            and row["deterministic"] == cfg["deterministic"]
            and row["initial_sha256"] == probe["initial"][run] == cfg["initial_sha256"]
            and row["draw_sha256"] == probe_draw
            and draws[run] == stream,
            f"Wrong preflight, initialization or startup draws: {run}",
        )
        identity = source / run / "identity.json"
        if identity.exists():
            expected = reference | {"revision": deployment, "settings": cfg}
            require(load(identity) == expected, f"Changed fit contract: {run}")


def initial_errors(folder):
    record = load(folder / "monitor/000000.json")
    return [
        np.asarray([row["errors"] for row in record[key]["by_run"]])
        for key in ("train", "validation", "four")
    ]


def reduce(controls, new, deployment, physics=()):
    require(re.fullmatch("[0-9a-f]{40}", deployment), "Expected a full deployment SHA")
    require(deployment not in (overlap.SPLIT, overlap.DEPLOYMENT), "Historical deployment")
    require(
        m_fghi.RUNS == RUNS
        and m_fghi.DEVICES == {run: (2 * i, 2 * i + 1) for i, run in enumerate(RUNS)}
        and m_fghi.PARAMETERS == dict.fromkeys(RUNS, m_patch.PARAMETERS[A])
        and all(m_fghi.schedule(run) == m_patch.schedule(A) for run in RUNS),
        "Wrong F–I roster, model or schedule",
    )
    ids = [case.sid for case in e5_panel.training()]
    _, stream, probe_draw = overlap.verify(controls, A, ids)
    reference = load(controls / A / "identity.json")
    require("overlap_policy" not in reference["settings"], "Unexpected overlap control")
    real.verify_panel(controls, (A,), overlap.SPLIT, reference, stream, probe_draw)
    if new.exists() and any(new.iterdir()):
        verify_panel(new, deployment, reference, stream, probe_draw)

    sources = {A: controls, **dict.fromkeys(RUNS, new)}
    rows, scores, origins, seen = [], {}, {}, set()
    initial = initial_errors(controls / A)
    for run, source in sources.items():
        folder = source / run
        # Selection precedes terminal replay. A live snapshot can still lack a fit ledger.
        complete = run == A or run in physics or (source.parent / f"{run}-fit.ledger").is_file()
        if complete:
            require((folder / "selection.json").is_file(), f"Missing endpoint: {run}")
        elif not (folder / "monitor/000000.json").exists():
            require(
                not any(folder.glob("monitor/*.json"))
                and not any(folder.glob("scores/*.json"))
                and not (folder / "selection.json").exists()
                and not (folder / "terminal_train.json").exists(),
                f"Missing initial monitor: {run}",
            )
            continue
        require((folder / "identity.json").is_file(), f"Missing identity: {run}")
        config = SimpleNamespace(RUNS=[run], schedule=m_patch.schedule if run == A else m_fghi.schedule)
        part, values = collect(source, config, lambda *_: None)
        real.checkpoints(source, run, part, complete, seen)
        overlap.chronology(folder, part, stream, origins)
        if run != A:
            for actual, expected in zip(initial_errors(folder), initial, strict=True):
                np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=0, err_msg=run)
            # chronology assumes four ranks. F–I use two; never rescale training_s.
            for row in part:
                row.update(ranks=2, optimizer_gpu_h=row["training_s"] * 2 / 3600)
        scores.update(values)
        rows.extend(part)
    matched = list(comparisons(scores, pairs=tuple(combinations(LABELS, 2))))
    return rows, matched, {run: sources[run] for run in LABELS if run in physics}


def plot(rows, dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ink = overlap.INK
    trained = {run: [r for r in rows if r["run"] == run and r["step"]] for run in LABELS}

    def series(ax, run, key, color, clock="targets", ls="-"):
        for scope in ("monitor", "full"):
            scan = [r for r in trained[run] if r["scope"] == scope and r[key] is not None]
            x = [r[clock] * (1e-6 if clock == "targets" else 1) for r in scan]
            y = [r[key] for r in scan]
            if scope == "full":
                ax.scatter(x, y, color=color, edgecolors="white", lw=0.8, s=46, zorder=4)
            else:
                ax.plot(x, y, color=color, ls=ls, lw=1.7, marker="." if len(x) < 3 else None)

    def save(fig, name, title, labels, caption):
        for ax in fig.axes:
            overlap.style(ax)
            ax.set_yscale("log")
            ticks = [a * 10.0**p for p in range(-5, 2) for a in (1, 1.5, 2, 3, 4, 6, 8)]
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        labels.append(Line2D([], [], marker="o", ls="", color=ink, label="Full scan"))
        fig.subplots_adjust(left=0.085, right=0.98, top=0.79, bottom=0.15, wspace=0.17, hspace=0.52)
        fig.text(0.055, 0.94, f"M222   /   {title}", family="serif", fontsize=20, color=ink)
        fig.legend(
            handles=labels,
            loc="upper left",
            bbox_to_anchor=(0.048, 0.91),
            ncol=len(labels),
            frameon=False,
            labelcolor=ink,
        )
        fig.text(0.055, 0.03, caption, fontsize=10, color=ink)
        fig.savefig(dest / name, dpi=160)
        plt.close(fig)

    fig, grid = plt.subplots(2, 3, figsize=(14, 8), sharey="col")
    for i, clock in enumerate(("targets", "optimizer_gpu_h")):
        for j, (metric, title) in enumerate(METRICS.items()):
            ax = grid[i, j]
            for run, (_, color) in LABELS.items():
                series(ax, run, metric, color, clock)
            ax.set_title(title, loc="left", family="serif", fontsize=14, color=ink)
            ax.set_xlabel("Training targets (millions)" if not i else "Optimizer H100-hours", color=ink)
            if not j:
                ax.set_ylabel("MSE  ·  log scale", color=ink)
    save(
        fig,
        "progress.png",
        "Validation by exposure and compute",
        [Line2D([], [], color=c, label=l) for run, (l, c) in LABELS.items() if trained[run]],
        "Lines: 256 fixed origins.   Dots: 12,144 reset or 12,096 rollout origins.   Initialization omitted.   H100s per fit: A × 4, F–I × 2.",
    )

    fig, grid = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    grid[1, 2].remove()
    colors = {"train": "#225c8b", "reset": "#c85016"}
    for i, (run, (label, color)) in enumerate(LABELS.items()):
        ax = grid.flat[i]
        ax.set_title(label, loc="left", family="serif", fontsize=14, color=color)
        if not trained[run]:
            ax.text(0.5, 0.46, "No trained monitor yet", ha="center", color=ink, transform=ax.transAxes)
        for key, c in colors.items():
            series(ax, run, key, c, ls="--" if key == "train" else "-")
        if i >= 2:
            ax.tick_params(labelbottom=True)
            ax.set_xlabel("Training targets (millions)", color=ink)
        if not i % 3:
            ax.set_ylabel("Reset MSE  ·  log scale", color=ink)
    save(
        fig,
        "train-valid.png",
        "Training and validation at +2 µs",
        [
            Line2D([], [], color=colors["train"], ls="--", label="Training monitor"),
            Line2D([], [], color=colors["reset"], label="Validation monitor"),
        ],
        "16 fixed origins per simulation.   220 training and 16 validation simulations.   Full training scan at termination only.   MSE excludes auxiliary losses.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controls", "new", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--deployment", required=True, help="Full Git SHA of the F–I deployment")
    parser.add_argument(
        "--physics",
        nargs="+",
        choices=tuple(LABELS),
        default=[],
        help="Terminal fits with complete replay ledgers",
    )
    args = parser.parse_args()
    if len(set(args.physics)) != len(args.physics):
        parser.error("Specify each replay once")
    records, pairs, replays = reduce(args.controls, args.new, args.deployment, args.physics)
    args.dest.mkdir(parents=True, exist_ok=False)
    if replays:
        site_errors.export(replays, records, args.dest)
    write(args.dest / "progress.csv", records)
    if pairs:
        write(args.dest / "matched.csv", pairs)
    else:
        fields = ["scope", "step", "targets", "baseline", "alternative"]
        fields.extend(f"{key}_{stat}" for key in METRICS for stat in ("change", "wins"))
        with (args.dest / "matched.csv").open("w", newline="") as out:
            csv.writer(out, lineterminator="\n").writerow(fields)
    plot(records, args.dest)
