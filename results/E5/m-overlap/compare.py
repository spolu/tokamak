"""E5 M: match the two completed controls to verified overlap and realizability scores."""

import argparse
import json
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import m_overlap as mo
import m_pair
import m_patch
import numpy as np
from forecast import e5_repeat, fit, startup
from forecast.exports import digest

from results.E5.grid.curves import load, write
from results.E5.progress import METRICS
from results.E5.startup.compare import collect, comparisons

A, B = "m222", "m122"
C, D, E, F = mo.RUNS
CONTROLS = (A, B)
ROSTERS = (CONTROLS, mo.CE, mo.DF)
SPLIT = "b4e60900f897904a189559e56c74424c4883cef4"
DEPLOYMENT = "9dbfc75dbf7cc9697e34e4eef817cf92fc4a90f5"
DEVICES = m_pair.Panel().DEVICES | mo.Panel(mo.CE).DEVICES | mo.Panel(mo.DF).DEVICES
PAIRS = ((A, B), (A, C), (B, C), (A, D), (C, E), (D, E), (A, F), (C, F))
LABELS = {
    A: ("A   222", "#405673"),
    B: ("B   122", "#8e7754"),
    C: ("C   O222", "#007b75"),
    D: ("D   222 + R", "#a54679"),
    E: ("E   O222 + R", "#ca5310"),
    F: ("FCN3-style", "#5444ae"),
}
INK, GRID = "#19334b", "#dae4e9"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(source, run, ids):
    """Check every treatment-specific difference before comparing the remaining contract."""
    old = run in CONTROLS
    rev = SPLIT if old else DEPLOYMENT
    plan = m_patch.schedule(run) if old else mo.schedule(run)
    panel = source / "panel"
    info = load(source / run / "identity.json")
    cfg = info["settings"]
    probe = load(panel / "preflight.json")
    row = probe["rows"][run]
    objective = "mse" if old else mo.LOSSES[run]
    require(
        info.pop("revision") == probe["revision"] == rev
        and info["history"] == 4
        and info["panel"] == "train220"
        and info["model"]
        == {"depth": 6, "width": 192, "heads": 6, "variant": "faft-zero", "grid": [36, 24, 16]}
        and row["run"] == run
        and row["ranks"] == 4
        and row["local_batch"] == 2
        and row["concurrent"]
        and row["resume_exact"]
        and row["objective"] == objective
        and row["initial_sha256"] == probe["initial"][run]
        and row["deterministic"] == e5_repeat.policy(),
        f"Unexpected fit or preflight: {run}",
    )
    if run in mo.CE:
        require(probe["initial"][C] == probe["initial"][E], "Different O222 initialization")
    patch = m_patch.PATCHES[run] if old else (2, 2, 2)
    grid = (36, 12, 8) if run == B else ((18, 12, 8) if old else mo.grid(run))
    specific = {
        "run": run,
        "devices": list(DEVICES[run]),
        "objective": objective,
        "patch": list(patch),
        "token_grid": list(grid),
        "initial_sha256": probe["initial"][run],
    }
    if not old:
        specific["overlap_policy"] = mo.policy(run)
    for key, value in specific.items():
        require(cfg.pop(key) == value, f"Unexpected {key}: {run}")
    common = json.loads(json.dumps(asdict(plan)))
    common.update(
        world=4,
        bf16=True,
        recompute=False,
        train_ids=ids,
        monitor_per_run=16,
        startup=startup.policy(180783, mix=True),
        deterministic=e5_repeat.policy(),
        early_stop=asdict(m_patch.STOP),
    )
    require(all(cfg[k] == v for k, v in common.items()), f"Changed schedule: {run}")
    for name in ("cache/scales.json", "cache/persistence.json", "calibration.json", "draws.json"):
        require(digest(panel / Path(name).name) == cfg["proofs"][name], f"Changed {name}")
    cfg["proofs"].pop("draws.json")
    stream = load(panel / "draws.json")[run]
    require(set(stream) == {str(n) for n in range(10_000, 400_001, 10_000)}, "Incomplete draw plan")
    return info, stream, row["draw_sha256"]


def chronology(folder, part, stream, origins):
    curves = []
    last_s = -1
    for r in sorted(part, key=lambda x: (x["step"], x["scope"] == "full")):
        full = r["scope"] == "full"
        record = load(folder / ("scores" if full else "monitor") / f"{r['step']:06d}.json")
        c = record["curve"]
        require(not m_patch.STOP.triggered(curves), "Continued after early stop")
        t = r["training_s"]
        require(np.isfinite(t) and (t == 0 if not r["step"] else t > 0), "Invalid training clock")
        if full:
            require(t == last_s, "Two optimizer clocks for a checkpoint")
            for key, n in (("validation", 12144), ("four", 12096)):
                counts = [v["origins"] for v in record[key]["by_run"]]
                require(
                    sum(counts) == n and origins.setdefault(key, counts) == counts,
                    "Different validation windows",
                )
        else:
            require(t > last_s, "Non-increasing training clock")
        last_s = t
        curves.append(c)
        r.update(ranks=4, optimizer_gpu_h=t * 4 / 3600)
    if (folder / "selection.json").exists():
        sel = load(folder / "selection.json")
        end = curves[-1]["step"]
        require(
            curves[-1]["scope"] == "full"
            and sel["terminal"] == curves[-1]
            and sel["selected"] == fit.select(curves)
            and sel["draws"] == stream[str(end)]
            and (end == 400_000 or m_patch.STOP.triggered(curves))
            and sel["reason"] == ("budget" if end == 400_000 else "early_stop"),
            "Unexpected endpoint",
        )


def interactions(scores):
    """Absolute MSE interaction, not a difference of ratios with different denominators."""
    for scope, step in sorted({(s, n) for _, s, n in scores if n}):
        keys = [(run, scope, step) for run in (A, C, D, E)]
        if not all(k in scores for k in keys):
            continue
        a, c, d, e = (scores[k] for k in keys)
        delta = (e - c) - (d - a)
        require(delta.shape == (3, 16) and np.isfinite(delta).all(), "Invalid interaction")
        row = {"scope": scope, "step": step, "targets": step * 8}
        for name, changes in zip(METRICS, delta, strict=True):
            row[name + "_interaction"] = changes.mean()
            row[name + "_negative"] = int((changes < 0).sum())
        yield row


def reduce(controls, ce, df):
    rows, scores, origins, contracts, initial = [], {}, {}, [], {}
    for source, roster in zip((controls, ce, df), ROSTERS, strict=True):
        for run in roster:
            folder = source / run
            if run not in CONTROLS and not (folder / "monitor/000000.json").exists():
                require(
                    not any(folder.glob("monitor/*.json")) and not any(folder.glob("scores/*.json")),
                    "Missing initial monitor",
                )
                continue
            if run in CONTROLS:
                require((folder / "selection.json").exists(), "Missing historical endpoint")
            config = SimpleNamespace(
                RUNS=[run], schedule=m_patch.schedule if run in CONTROLS else mo.schedule
            )
            part, values = collect(
                source, config, lambda root, ids, k=run: contracts.append(verify(root, k, ids))
            )
            require(contracts[-1] == contracts[0], "Different inputs, draws or optimization controls")
            initial[run] = load(source / "panel/preflight.json")["initial"][run]
            chronology(folder, part, contracts[-1][1], origins)
            rows.extend(part)
            scores.update(values)
    for x, y in ((A, D), (C, E)):
        if x in initial and y in initial:
            require(initial[x] == initial[y], "Loss comparison changed initialization")
    return rows, list(comparisons(scores, pairs=PAIRS)), list(interactions(scores))


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=INK, length=0, labelsize=9, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xlim(left=0)


def plot(rows, dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    def axis(ax):
        ax.set_yscale("log")
        ticks = [a * 10.0**p for p in range(-5, 2) for a in (1, 1.5, 2, 3, 4, 6, 8)]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        style(ax)

    def draw(fig, name, title, legend, caption):
        fig.text(0.055, 0.939, title, fontsize=20, family="serif", color=INK)
        fig.legend(
            handles=legend,
            loc="upper left",
            bbox_to_anchor=(0.048, 0.91),
            ncol=len(legend),
            frameon=False,
            labelcolor=INK,
            fontsize=10,
            columnspacing=1.6,
        )
        fig.text(0.055, 0.03, caption, fontsize=10, color=INK)
        fig.savefig(dest / name, dpi=160)
        plt.close(fig)

    def series(run, scope):
        return [r for r in rows if r["run"] == run and r["scope"] == scope and r["step"]]

    fig, grid = plt.subplots(2, 3, figsize=(14, 8), sharey="col")
    fig.subplots_adjust(left=0.085, right=0.98, top=0.79, bottom=0.15, wspace=0.16, hspace=0.52)
    handles = []
    for run, (label, color) in LABELS.items():
        if not series(run, "monitor"):
            continue
        handles.append(Line2D([], [], lw=2, color=color, label=label))
        for i, (clock, factor) in enumerate((("targets", 1e-6), ("optimizer_gpu_h", 1))):
            for j, metric in enumerate(METRICS):
                for scope in ("monitor", "full"):
                    scan = series(run, scope)
                    x = [r[clock] * factor for r in scan]
                    y = [r[metric] for r in scan]
                    if scope == "full":
                        grid[i, j].scatter(x, y, c=color, s=46, edgecolors="white", lw=0.75, zorder=4)
                    else:
                        grid[i, j].plot(x, y, color=color, lw=1.6, marker="." if len(x) < 3 else None)
    for i, axes in enumerate(grid):
        for j, (ax, title) in enumerate(zip(axes, METRICS.values(), strict=True)):
            axis(ax)
            ax.set_title(
                f"{chr(97 + 3 * i + j)}    {title}",
                loc="left",
                family="serif",
                fontsize=14,
                color=INK,
            )
            ax.set_xlabel("Training targets (millions)" if not i else "Optimizer H100-hours", color=INK)
            if not j:
                ax.set_ylabel("MSE  ·  log scale", color=INK)
    handles.append(Line2D([], [], marker="o", ls="", color=INK, label="Full scan"))
    draw(
        fig,
        "progress.png",
        "M overlap   /   Validation by exposure and compute",
        handles,
        "Lines: 256 fixed origins.   Dots: 12,144 reset or 12,096 rollout origins.   R: realizability penalty during training only.   Initialization omitted.",
    )

    fig, grid = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.79, bottom=0.15, wspace=0.12, hspace=0.35)
    colors = {"train": "#225c8b", "reset": "#c85016"}
    for i, run in enumerate((A, C, F, D, E, B)):
        ax = grid.flat[i]
        ax.set_title(
            f"{chr(97 + i)}    {LABELS[run][0]}", loc="left", family="serif", fontsize=14, color=INK
        )
        if not series(run, "monitor"):
            ax.text(0.5, 0.46, "No trained monitor yet", ha="center", color=INK, transform=ax.transAxes)
        for key, color in colors.items():
            for scope in ("monitor", "full"):
                scan = [r for r in series(run, scope) if r[key] is not None]
                x = [r["targets"] * 1e-6 for r in scan]
                y = [r[key] for r in scan]
                if scope == "full":
                    ax.scatter(x, y, c=color, marker="D", s=42, zorder=4, edgecolors="white", lw=0.8)
                else:
                    ax.plot(
                        x,
                        y,
                        color=color,
                        ls="--" if key == "train" else "-",
                        lw=1.8,
                        marker=".",
                        ms=3,
                    )
        axis(ax)
        if i >= 3:
            ax.set_xlabel("Training targets (millions)", color=INK)
        if i % 3 == 0:
            ax.set_ylabel("Reset MSE  ·  log scale", color=INK)
    handles = [
        Line2D([], [], color=colors["train"], ls="--", label="Training monitor"),
        Line2D([], [], color=colors["reset"], label="Validation monitor"),
        Line2D([], [], color=INK, ls="", marker="D", label="Full scan"),
    ]
    draw(
        fig,
        "train-valid.png",
        "M overlap   /   Training and validation at +2 µs",
        handles,
        "16 fixed origins per simulation.   220 training and 16 validation simulations.   Full training scan at termination only.   All curves exclude the penalty.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controls", "ce", "df", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--physics",
        nargs="+",
        choices=tuple(LABELS),
        help="Terminal fits with verified replay ledgers. Always include both controls.",
    )
    args = parser.parse_args()
    if args.physics and (
        len(set(args.physics)) != len(args.physics) or not set(CONTROLS) <= set(args.physics)
    ):
        parser.error("Specify each replay once, including m222 and m122")
    records, pairs, effects = reduce(args.controls, args.ce, args.df)
    args.dest.mkdir(parents=True, exist_ok=False)
    write(args.dest / "progress.csv", records)
    write(args.dest / "matched.csv", pairs)
    if effects:
        write(args.dest / "interaction.csv", effects)
    plot(records, args.dest)
    if args.physics:
        sources = {
            run: root
            for roster, root in zip(ROSTERS, (args.controls, args.ce, args.df), strict=True)
            for run in roster
            if run in args.physics
        }
        import_module("results.E5.m-overlap.sites").export(sources, records, args.dest)
