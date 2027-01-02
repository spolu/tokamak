"""E5 XXL-D: compare two independent schedules with M-D, L-D and XL-D at equal exposure."""

import argparse
import math
import re
from dataclasses import replace
from importlib import import_module
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import e5_scale
import e5_xxl_d as xxd
import m_overlap as mo
from forecast import data, e5_panel, exports, fit

from results.E5 import site_errors
from results.E5.grid.curves import load, write
from results.E5.progress import METRICS
from results.E5.scorecard import SCALE_DEPLOYMENT
from results.E5.startup.compare import collect, comparisons

scale = import_module("results.E5.e5-scale.compare")
overlap = scale.overlap
require = overlap.require
D = mo.D
LONG, SHORT = RUNS = ("xxd-32", "xxd-16")
LABELS = scale.LABELS | {
    LONG: ("XXL-D · 3.2M", "#5444ae"),
    SHORT: ("XXL-D · 1.6M", "#1766ad"),
}
# Frozen E5 seed-17 XXL weights and the first 8 + 100 global startup-weighted B8 draws.
INITIAL = "7c0b10ec0b8c1e008eb6085055e5b6ab217c52948366fe00641fd0529967993b"
FIRST108 = "1c06db08628be169c072987bd8fdf253cffb220655a9e0f8d1e44988e6b53b6b"


def verify_panel(source, run, deployment, reference, stream):
    """The short cosine changes budget and warmup, not the sampler or scoring cadence."""
    panel = source / "panel"
    probe = load(panel / "preflight.json")
    require(
        probe["revision"] == deployment
        and set(probe["rows"]) == {run}
        and "two" not in probe
        and probe["initial"] == {"xxl": INITIAL, run: INITIAL},
        f"Wrong XXL-D panel, deployment or initialization: {run}",
    )
    settings = reference["settings"]
    row = probe["rows"][run]
    require(
        row["run"] == row["size"] == run
        and row["history"] == 4
        and row["startup_mix"] is True
        and row["ranks"] == 8
        and row["local_batch"] == 1
        and row["concurrent"] is False
        and row["resume_exact"] is True
        and row["warmup"] == 8
        and row["steps"] == 100
        and 0 <= row["parity"]["relative"] <= 0.02
        and row["parity"]["cosine"] >= 0.98
        and 0 < row["peak_bytes"] < 0.9 * row["device_bytes"]
        and row["objective"] == settings["objective"]
        and row.get("overlap_policy") == settings["overlap_policy"]
        and row["deterministic"] == settings["deterministic"]
        and row["initial_sha256"] == INITIAL
        and row["draw_sha256"] == FIRST108,
        f"Wrong XXL-D preflight: {run}",
    )
    plan = xxd.schedule(run)
    prefix = {k: v for k, v in stream.items() if int(k) <= plan.updates}
    require(load(panel / "draws.json") == {run: prefix}, f"Changed startup draws: {run}")
    proofs = {key: exports.digest(panel / Path(key).name) for key in settings["proofs"]}
    for key, value in proofs.items():
        if key != "draws.json":
            require(settings["proofs"][key] == value, f"Changed {key}")
    identity = source / run / "identity.json"
    if identity.exists():
        cfg = settings | {
            "run": run,
            "world": 8,
            "devices": list(range(8)),
            "updates": plan.updates,
            "warmup": plan.warmup,
            "select_at": list(plan.select_at),
            "proofs": proofs,
            "initial_sha256": INITIAL,
        }
        model = reference["model"] | {"width": 1024, "heads": 32}
        expected = reference | {"revision": deployment, "model": model, "settings": cfg}
        require(load(identity) == expected, f"Changed fit contract: {run}")


def chronology(folder, rows, plan, ranks, stream, origins):
    """As in m-overlap, but the budget and optimizer GPU clock are fit-specific."""
    curves = []
    last_s = -1
    stop = mo.Panel.STOP
    for row in sorted(rows, key=lambda r: (r["step"], r["scope"] == "full")):
        full = row["scope"] == "full"
        step, t = row["step"], row["training_s"]
        record = load(folder / ("scores" if full else "monitor") / f"{step:06}.json")
        require(not stop.triggered(curves), "Continued after early stop")
        require(math.isfinite(t) and (t > 0 if step else t == 0), "Invalid training clock")
        if full:
            require(t == last_s, "Two optimizer clocks for a checkpoint")
            for key in ("validation", "four"):
                counts = [v["origins"] for v in record[key]["by_run"]]
                require(origins.setdefault(key, counts) == counts, "Different validation windows")
        else:
            require(t > last_s, "Non-increasing training clock")
        last_s = t
        curves.append(record["curve"])
        row.update(ranks=ranks, optimizer_gpu_h=t * ranks / 3600)
    if (folder / "selection.json").exists():
        sel = load(folder / "selection.json")
        end = curves[-1]["step"]
        budget = end == plan.updates
        require(
            curves[-1]["scope"] == "full"
            and sel["terminal"] == curves[-1]
            and sel["selected"] == fit.select(curves)
            and sel["draws"] == stream[str(end)]
            and (budget or stop.triggered(curves))
            and sel["reason"] == ("budget" if budget else "early_stop"),
            "Unexpected endpoint",
        )


def verify_layout():
    for run, steps in ((LONG, 400_000), (SHORT, 200_000)):
        layout = xxd.Panel(run)
        plan = replace(
            mo.schedule(D),
            updates=steps,
            warmup=steps // 50,
            select_at=tuple(range(50_000, steps + 1, 50_000)),
        )
        require(
            xxd.RUNS == RUNS
            and layout.RUNS == {run: (run, steps * 8)}
            and layout.DEVICES == {run: tuple(range(8))}
            and layout.SEQUENTIAL is True
            and layout.PARAMETERS[run] == 95_958_088
            and layout.LOSSES[run] == mo.LOSSES[D]
            and layout.STOP == mo.Panel.STOP
            and layout.schedule(run) == xxd.schedule(run) == plan
            and xxd.grid(run) == mo.grid(D)
            and xxd.policy(run) == mo.policy(D)
            and xxd.WEIGHTS[run] == 1.0,
            f"Wrong XXL-D roster, model, objective or schedule: {run}",
        )


def reduce(dfr, pair, long, short, deployment, physics=()):
    require(re.fullmatch("[0-9a-f]{40}", deployment), "Expected a full deployment SHA")
    require(
        deployment not in (overlap.SPLIT, overlap.DEPLOYMENT, SCALE_DEPLOYMENT),
        "Historical deployment",
    )
    require(len(set(physics)) == len(physics) and set(physics) <= LABELS.keys(), "Wrong replay roster")
    verify_layout()
    ids = [case.sid for case in e5_panel.training()]
    _, stream, first = overlap.verify(dfr, D, ids)
    reference = load(dfr / D / "identity.json")
    settings = reference["settings"]
    require(
        reference["split"] == exports.PIN
        and reference["controls"] == list(data.CONTROLS)
        and reference["field_order"] == list(data.FIELDS)
        and settings["overlap_policy"]["penalty"]["weight"] == 1.0
        and first == FIRST108,
        "Wrong historical inputs, first 108 draws or penalty",
    )
    scale.verify_probe(load(dfr / "panel/preflight.json")["rows"][D], D, 4, settings, first)
    scale.verify_panel(pair, SCALE_DEPLOYMENT, reference, stream, first)
    sources = {D: dfr, **dict.fromkeys(scale.PAIR, pair), LONG: long, SHORT: short}
    for run in RUNS:
        source = sources[run]
        if (source / "panel/preflight.json").is_file():
            verify_panel(source, run, deployment, reference, stream)
        else:
            require(not (source / run / "identity.json").exists(), f"Missing XXL-D preflight: {run}")

    rows, scores, origins, seen = [], {}, {}, set()
    for run, source in sources.items():
        folder = source / run
        new = run in RUNS
        # A live snapshot can include selection before replay and ledger publication.
        ledger = source.parent / f"{run}-fit.ledger"
        complete = not new or run in physics or ledger.is_file()
        if complete:
            require((folder / "selection.json").is_file(), f"Missing endpoint: {run}")
            require(ledger.is_file(), f"Missing fit ledger: {run}")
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
        schedule = xxd.schedule if new else (mo.schedule if run == D else e5_scale.schedule)
        config = SimpleNamespace(RUNS=[run], schedule=schedule)
        part, values = collect(source, config, lambda *_: None)
        scale.real.checkpoints(source, run, part, complete, seen)
        chronology(folder, part, schedule(run), 8 if new else 4, stream, origins)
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
        fig.text(0.055, 0.94, f"E5 XXL-D   /   {title}", family="serif", fontsize=20, color=ink)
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
        "16 fixed origins per simulation.   220 training and 16 validation simulations.   Full training scan at termination only.   MSE excludes the penalty.",
    )


def export(dfr, pair, long, short, dest, deployment, physics=()):
    records, pairs, replays = reduce(dfr, pair, long, short, deployment, physics)
    dest.mkdir(parents=True, exist_ok=False)
    if replays:
        site_errors.export(replays, records, dest)
    write(dest / "progress.csv", records)
    write(dest / "matched.csv", pairs)
    plot(records, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dfr", "pair", "long", "short", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--deployment", required=True, help="Full Git SHA of the two XXL-D fits")
    parser.add_argument(
        "--physics",
        nargs="+",
        choices=tuple(LABELS),
        default=[],
        help="Terminal fits with complete replay ledgers",
    )
    export(**vars(parser.parse_args()))
