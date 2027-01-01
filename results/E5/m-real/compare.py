"""E5 M222: compare realizability weights at matched exposure, not matched wall time."""

import argparse
import re
from importlib import import_module
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import m_overlap as mo
import m_patch
import numpy as np
from forecast import e5_panel, exports

from results.E5 import site_errors
from results.E5.grid.curves import load, write
from results.E5.progress import METRICS
from results.E5.startup.compare import collect, comparisons

overlap = import_module("results.E5.m-overlap.compare")
require = overlap.require
A, D = overlap.A, overlap.D
PAIR = mo.WEIGHT_PAIR
DEVICES = overlap.DEVICES | mo.Panel(PAIR).DEVICES
LABELS = {
    A: ("A   λ = 0", "#405673"),
    "mr-010": ("mr-010   λ = 0.1", "#007b75"),
    "mr-030": ("mr-030   λ = 0.3", "#ca5310"),
    D: ("D   λ = 1", "#a54679"),
}


def verify_panel(source, runs, revision, reference, stream, probe_draw):
    """Only revision, lane, objective, penalty and the panel-wide draw file may differ from A."""
    panel = source / "panel"
    probe = load(panel / "preflight.json")
    draws = load(panel / "draws.json")
    if runs == PAIR:
        require(set(probe["rows"]) == set(draws) == set(PAIR), "Wrong weight panel")
    proofs = {key: exports.digest(panel / Path(key).name) for key in reference["settings"]["proofs"]}
    for key, value in proofs.items():
        if key != "draws.json":
            require(reference["settings"]["proofs"][key] == value, f"Changed {key}")
    for run in runs:
        cfg = reference["settings"] | {
            "run": run,
            "proofs": proofs,
            "devices": list(DEVICES[run]),
            "objective": "mse" if run == A else "mse+realizability",
        }
        if run != A:
            policy = mo.policy(D)
            if run in PAIR:
                policy["penalty"]["weight"] = mo.WEIGHTS[run]
            require(mo.policy(run) == policy, f"Changed penalty or codec: {run}")
            cfg["overlap_policy"] = policy
        row = probe["rows"][run]
        require(
            probe["revision"] == revision
            and row["run"] == row["size"] == run
            and row["history"] == 4
            and row["startup_mix"] is True
            and row["ranks"] == 4
            and row["local_batch"] == 2
            and row["concurrent"] is True
            and row["resume_exact"] is True
            and row["warmup"] == 8
            and row["steps"] == 100
            and 0 <= row["parity"]["relative"] <= 0.02
            and row["parity"]["cosine"] >= 0.98
            and 0 < row["peak_bytes"] < 0.9 * row["device_bytes"]
            and row["objective"] == cfg["objective"]
            and row.get("overlap_policy") == (cfg["overlap_policy"] if run in PAIR else None)
            and row["deterministic"] == cfg["deterministic"]
            and row["initial_sha256"] == probe["initial"][run] == cfg["initial_sha256"]
            and row["draw_sha256"] == probe_draw
            and draws[run] == stream,
            f"Wrong preflight, initialization or startup draws: {run}",
        )
        identity = source / run / "identity.json"
        if identity.exists() or run not in PAIR:
            expected = reference | {"revision": revision, "settings": cfg}
            require(load(identity) == expected, f"Changed fit contract: {run}")


def checkpoints(source, run, rows, complete, seen):
    """Live snapshots lack fit ledgers. Never accept a checkpoint twice across fits or steps."""
    files = site_errors.fit_ledger(source, run) if complete else None
    if complete:
        for name in ("identity.json", "selection.json", "terminal_train.json"):
            exports.verify_file(source / run / name, files[f"{run}/{name}"])
    for row in rows:
        step = row["step"]
        monitor = row["scope"] == "monitor"
        key = f"{run}/{'monitor' if monitor else 'scores'}/{step:06}.json"
        if complete:
            exports.verify_file(source / key, files[key])
        if monitor and step:
            sha = load(source / key)["curve"]["checkpoint_sha256"]
            require(sha not in seen, f"Reused checkpoint: {key}")
            seen.add(sha)
            if complete:
                require(sha == files[f"{run}/recover/{step:06}.pt"]["sha256"], f"Wrong recovery: {key}")


def reduce(controls, df, pair, deployment, physics=()):
    require(re.fullmatch("[0-9a-f]{40}", deployment), "Expected a full deployment SHA")
    require(deployment not in (overlap.SPLIT, overlap.DEPLOYMENT), "Historical deployment")
    require(PAIR == ("mr-010", "mr-030") and mo.WEIGHTS == dict(zip(PAIR, (0.1, 0.3))), "Wrong pair")
    ids = [case.sid for case in e5_panel.training()]
    _, stream, probe_draw = overlap.verify(controls, A, ids)
    reference = load(controls / A / "identity.json")
    verify_panel(controls, (A,), overlap.SPLIT, reference, stream, probe_draw)
    verify_panel(df, (D,), overlap.DEPLOYMENT, reference, stream, probe_draw)
    if pair.exists() and any(pair.iterdir()):
        verify_panel(pair, PAIR, deployment, reference, stream, probe_draw)

    sources = {A: controls, D: df, **dict.fromkeys(PAIR, pair)}
    rows, scores, origins, seen = [], {}, {}, set()
    for run in LABELS:
        source = sources[run]
        folder = source / run
        complete = run in (A, D) or run in physics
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
        config = SimpleNamespace(RUNS=[run], schedule=lambda _: m_patch.schedule(A))
        part, values = collect(source, config, lambda *_: None)
        checkpoints(source, run, part, complete, seen)
        overlap.chronology(folder, part, stream, origins)
        scores.update(values)
        np.testing.assert_array_equal(scores[run, "monitor", 0], scores[A, "monitor", 0])
        if rows:
            require(part[0]["train"] == rows[0]["train"], f"Different training initialization: {run}")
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
            ax.set_xlabel("Training targets (millions)" if not i else "Optimizer GPU-hours", color=ink)
            if not j:
                ax.set_ylabel("MSE  ·  log scale", color=ink)
    save(
        fig,
        "progress.png",
        "Validation by exposure and compute",
        [Line2D([], [], color=c, label=l) for run, (l, c) in LABELS.items() if trained[run]],
        "Lines: 256 fixed origins.   Dots: 12,144 reset or 12,096 rollout origins.   Initialization omitted.   Scores exclude the penalty.",
    )

    fig, grid = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    colors = {"train": "#225c8b", "reset": "#c85016"}
    for i, (run, (label, color)) in enumerate(LABELS.items()):
        ax = grid.flat[i]
        ax.set_title(label, loc="left", family="serif", fontsize=14, color=color)
        if not trained[run]:
            ax.text(0.5, 0.46, "No trained monitor yet", ha="center", color=ink, transform=ax.transAxes)
        for key, c in colors.items():
            series(ax, run, key, c, ls="--" if key == "train" else "-")
        if i >= 2:
            ax.set_xlabel("Training targets (millions)", color=ink)
        if not i % 2:
            ax.set_ylabel("Reset MSE  ·  log scale", color=ink)
    save(
        fig,
        "train-valid.png",
        "Training and validation at +2 µs",
        [
            Line2D([], [], color=colors["train"], ls="--", label="Training monitor"),
            Line2D([], [], color=colors["reset"], label="Validation monitor"),
        ],
        "16 fixed origins per simulation.   220 training and 16 validation simulations.   Full training scan at termination only.   MSE excludes the penalty.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controls", "df", "pair", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--deployment", required=True, help="Full Git SHA of the new weight pair")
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
    records, pairs, replays = reduce(args.controls, args.df, args.pair, args.deployment, args.physics)
    args.dest.mkdir(parents=True, exist_ok=False)
    if replays:
        site_errors.export(replays, records, args.dest)
    write(args.dest / "progress.csv", records)
    write(args.dest / "matched.csv", pairs)
    plot(records, args.dest)
