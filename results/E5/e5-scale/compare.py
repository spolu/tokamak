"""E5 scale: compare M-D, L-D and XL-D at matched exposure and evaluation scope."""

import argparse
import csv
import re
from importlib import import_module
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import e5_scale
import m_overlap as mo
from forecast import data, e5_panel, exports

from results.E5 import site_errors
from results.E5.grid.curves import load, write
from results.E5.progress import METRICS
from results.E5.startup.compare import collect, comparisons

real = import_module("results.E5.m-real.compare")
overlap = real.overlap
require = overlap.require
D = mo.D
PAIR = ("scale-l", "scale-xl")
LABELS = {
    D: ("M-D", "#a54679"),
    "scale-l": ("L-D", "#007b75"),
    "scale-xl": ("XL-D", "#ca5310"),
}


def verify_probe(row, run, ranks, settings, probe_draw):
    # The historical D probe predates recording overlap_policy in probe metrics.
    policy = settings["overlap_policy"]
    require(
        row["run"] == row["size"] == run
        and row["history"] == 4
        and row["startup_mix"] is True
        and row["ranks"] == ranks
        and row["local_batch"] == 8 // ranks
        and row["concurrent"] is True
        and row["resume_exact"] is True
        and row["warmup"] == 8
        and row["steps"] == 100
        and 0 <= row["parity"]["relative"] <= 0.02
        and row["parity"]["cosine"] >= 0.98
        and 0 < row["peak_bytes"] < 0.9 * row["device_bytes"]
        and row["objective"] == settings["objective"] == "mse+realizability"
        and row.get("overlap_policy", policy if run == D else None) == policy
        and row["deterministic"] == settings["deterministic"]
        and row["initial_sha256"] == settings["initial_sha256"]
        and re.fullmatch("[0-9a-f]{64}", row["initial_sha256"])
        and row["draw_sha256"] == probe_draw,
        f"Wrong preflight: {run} on {ranks} ranks",
    )


def verify_panel(source, deployment, reference, stream, probe_draw):
    """Only width/head count, initialization, lane, revision and panel draw file may change."""
    panel = source / "panel"
    probe = load(panel / "preflight.json")
    draws = load(panel / "draws.json")
    require(
        probe["revision"] == deployment
        and set(probe["rows"]) == set(probe.get("two", {})) == set(draws) == set(PAIR),
        "Wrong scale panel, probe layouts or deployment",
    )
    settings = reference["settings"]
    proofs = {key: exports.digest(panel / Path(key).name) for key in settings["proofs"]}
    for key, value in proofs.items():
        if key != "draws.json":
            require(settings["proofs"][key] == value, f"Changed {key}")
    initial = {settings["initial_sha256"]}
    layout = e5_scale.Panel()
    for run, width in zip(PAIR, (320, 544), strict=True):
        sha = probe["initial"][run]
        require(sha not in initial, f"Reused initialization: {run}")
        initial.add(sha)
        require(draws[run] == stream, f"Changed startup draws: {run}")
        cfg = settings | {
            "run": run,
            "proofs": proofs,
            "devices": list(layout.DEVICES[run]),
            "initial_sha256": sha,
        }
        verify_probe(probe["rows"][run], run, 4, cfg, probe_draw)
        verify_probe(probe["two"][run], run, 2, cfg, probe_draw)
        identity = source / run / "identity.json"
        if identity.exists():
            model = reference["model"] | {"width": width, "heads": width // 32}
            expected = reference | {"revision": deployment, "model": model, "settings": cfg}
            require(load(identity) == expected, f"Changed fit contract: {run}")


def reduce(dfr, pair, deployment, physics=()):
    require(re.fullmatch("[0-9a-f]{40}", deployment), "Expected a full deployment SHA")
    require(deployment not in (overlap.SPLIT, overlap.DEPLOYMENT), "Historical deployment")
    require(len(set(physics)) == len(physics) and set(physics) <= LABELS.keys(), "Wrong replay roster")
    require(
        e5_scale.RUNS == PAIR
        and e5_scale.WEIGHTS == dict.fromkeys(PAIR, 1.0)
        and e5_scale.PARAMETERS == {"scale-l": 9_711_752, "scale-xl": 28_049_704}
        and e5_scale.LOSSES == dict.fromkeys(PAIR, mo.LOSSES[D])
        and e5_scale.Panel().DEVICES == {"scale-l": (0, 1, 2, 3), "scale-xl": (4, 5, 6, 7)}
        and e5_scale.Panel(ranks=2).DEVICES == {"scale-l": (0, 1), "scale-xl": (4, 5)}
        and all(
            e5_scale.schedule(run) == mo.schedule(D)
            and e5_scale.grid(run) == mo.grid(D)
            and e5_scale.policy(run) == mo.policy(D)
            for run in PAIR
        ),
        "Wrong scale roster, model, objective or schedule",
    )
    ids = [case.sid for case in e5_panel.training()]
    _, stream, probe_draw = overlap.verify(dfr, D, ids)
    reference = load(dfr / D / "identity.json")
    settings = reference["settings"]
    require(
        reference["split"] == exports.PIN
        and reference["controls"] == list(data.CONTROLS)
        and reference["field_order"] == list(data.FIELDS)
        and settings["overlap_policy"]["penalty"]["weight"] == 1.0
        and re.fullmatch("[0-9a-f]{64}", probe_draw),
        "Wrong historical inputs or penalty",
    )
    verify_probe(load(dfr / "panel/preflight.json")["rows"][D], D, 4, settings, probe_draw)
    probed = (pair / "panel/preflight.json").is_file()
    if probed:
        verify_panel(pair, deployment, reference, stream, probe_draw)

    sources = {D: dfr, **dict.fromkeys(PAIR, pair)}
    rows, scores, origins, seen = [], {}, {}, set()
    for run, source in sources.items():
        folder = source / run
        # A live snapshot can include selection before replay and ledger publication.
        complete = run == D or run in physics or (source.parent / f"{run}-fit.ledger").is_file()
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
        require(run == D or probed, f"Missing scale preflight: {run}")
        require((folder / "identity.json").is_file(), f"Missing identity: {run}")
        config = SimpleNamespace(RUNS=[run], schedule=mo.schedule if run == D else e5_scale.schedule)
        part, values = collect(source, config, lambda *_: None)
        real.checkpoints(source, run, part, complete, seen)
        overlap.chronology(folder, part, stream, origins)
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
        fig.text(0.055, 0.94, f"E5 scale   /   {title}", family="serif", fontsize=20, color=ink)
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

    fig, grid = plt.subplots(1, 3, figsize=(14, 5), sharex=True, sharey=True)
    colors = {"train": "#225c8b", "reset": "#c85016"}
    for i, (run, (label, color)) in enumerate(LABELS.items()):
        ax = grid.flat[i]
        ax.set_title(label, loc="left", family="serif", fontsize=14, color=color)
        if not trained[run]:
            ax.text(0.5, 0.46, "No trained monitor yet", ha="center", color=ink, transform=ax.transAxes)
        for key, c in colors.items():
            series(ax, run, key, c, ls="--" if key == "train" else "-")
        ax.set_xlabel("Training targets (millions)", color=ink)
        if not i:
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


def export(dfr, pair, dest, deployment, physics=()):
    records, pairs, replays = reduce(dfr, pair, deployment, physics)
    dest.mkdir(parents=True, exist_ok=False)
    if replays:
        site_errors.export(replays, records, dest)
    write(dest / "progress.csv", records)
    if pairs:
        write(dest / "matched.csv", pairs)
    else:
        # A historical-only snapshot has no shared trained step yet.
        fields = ["scope", "step", "targets", "baseline", "alternative"]
        fields.extend(f"{metric}_{key}" for metric in METRICS for key in ("change", "wins"))
        with (dest / "matched.csv").open("w", newline="") as out:
            csv.writer(out, lineterminator="\n").writerow(fields)
    plot(records, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dfr", "pair", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--deployment", required=True, help="Full Git SHA of the L-D and XL-D fits")
    parser.add_argument(
        "--physics",
        nargs="+",
        choices=tuple(LABELS),
        default=[],
        help="Terminal fits with complete replay ledgers",
    )
    args = parser.parse_args()
    export(args.dfr, args.pair, args.dest, args.deployment, args.physics)
