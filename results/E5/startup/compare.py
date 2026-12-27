"""XL context × startup sampling: matched forecasts with identical training and scoring clocks."""

import argparse
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from results.E5.grid.curves import load, read, write
from results.E5.progress import METRICS, reduce_record
from results.E5.train_valid import training

ROOT = Path(__file__).parent
PIN = "5507d3e42705330446df91607d824f517169da50"
LABELS = {
    "xl-c4-base": ("C4 · default", "#315882"),
    "xl-c4-boost": ("C4 · startup", "#c45311"),
    "xl-c8-base": ("C8 · default", "#713f90"),
    "xl-c8-boost": ("C8 · startup", "#008171"),
}
A, B, C, D = LABELS


def check_pair(source, ids):
    import xl_start as xs
    from forecast.exports import digest
    from forecast.startup import policy

    draw_file = source / "panel/draws.json"
    streams = load(draw_file)
    contract = []
    if set(streams) != set(xs.RUNS) or set(streams) != set(LABELS):
        raise ValueError("Wrong factorial panel")
    for run in xs.RUNS:
        data = load(source / run / "identity.json")
        cfg = data["settings"]
        plan = xs.schedule(run)
        for k, expected in asdict(plan).items():
            if cfg[k] != (list(expected) if isinstance(expected, tuple) else expected):
                raise ValueError(f"Changed setting: {k}")
        if (
            data["revision"] != PIN
            or data["panel"] != "train220"
            or data["model"]["depth"] != 6
            or data["model"]["variant"] != "faft-zero"
            or data["model"]["width"] != 544
            or cfg["objective"] != "relative"
            or cfg.pop("run") != run
            or cfg.pop("devices") != list(xs.DEVICES[run])
            or cfg["world"] != 2
            or data.pop("history") != plan.history
            or cfg.pop("startup") != policy(180783, mix=plan.startup_mix)
            or cfg["train_ids"] != ids
            or cfg["proofs"]["draws.json"] != digest(draw_file)
            or set(streams[run]) != {str(step) for step in range(10_000, 400_001, 10_000)}
        ):
            raise ValueError("Wrong XL startup comparison")
        cfg.pop("history")
        cfg.pop("startup_mix")
        contract.append(data)
    if any(v != contract[0] for v in contract[1:]):
        raise ValueError("Input or initialization mismatch")
    for step in streams[A]:
        for first, second in ((A, C), (B, D)):
            for key in ("interval", "sampler", "draw_sha256", "age_bands", "per_run", "unique"):
                if streams[first][step][key] != streams[second][step][key]:
                    raise ValueError("Draw streams diverge across contexts")
        if [r[0] for r in streams[A][step]["per_run"]] != [
            r[0] for r in streams[B][step]["per_run"]
        ]:
            raise ValueError("Different simulation draws")


def comparisons(scores, pairs=((A, B), (C, D), (A, C), (B, D), (A, D))):
    """Negative change favors the alternative. Never pair monitors with full evaluations."""
    for scope, step in sorted({(s, n) for _, s, n in scores if n}):
        for base, alt in pairs:
            x, y = [scores.get((run, scope, step)) for run in (base, alt)]
            if x is None or y is None:
                continue
            if (
                x.shape != (3, 16)
                or y.shape != (3, 16)
                or not np.isfinite([x, y]).all()
                or np.min([x, y]) < 0
                or (x.mean(1) <= 0).any()
            ):
                raise ValueError("Invalid pair")
            row = {
                "scope": scope,
                "step": step,
                "targets": step * 8,
                "baseline": base,
                "alternative": alt,
            }
            for k, a, b in zip(METRICS, x, y, strict=True):
                row[k + "_change"] = b.mean() / a.mean() - 1
                row[k + "_wins"] = int((b < a).sum())
            yield row


def collect(source, config, check):
    """Reduce C4/C8 startup studies at B8, preserving the original validation support."""
    from forecast import e5_panel, exports

    ids = [c.sid for c in exports.cohort("validation")]
    train_ids = [c.sid for c in e5_panel.training()]
    shared = [c.sid for c in exports.cohort("train32")]
    check(source, train_ids)
    rows, scores, origins = [], {}, {}
    for run in config.RUNS:
        folder = source / run
        plan = config.schedule(run)
        if plan.batch != 8:
            raise ValueError("Expected physical B8")
        links = {}
        for name, scope in (("monitor", "monitor"), ("scores", "full")):
            full = scope == "full"
            files = sorted((folder / name).glob("*.json"))
            steps = plan.select_at if full else range(0, plan.updates + 1, plan.recover_every)
            if [f.name for f in files] != [f"{s:06}.json" for s in steps[: len(files)]]:
                raise ValueError("Missing or unexpected score")
            if (not full and not files) or (
                full and len(files) < sum(s < max(links) for s in steps)
            ):
                raise ValueError("Missing earlier measurements")
            for f in files:
                step = int(f.stem)
                data = load(f)
                c = data["curve"]
                h = c["checkpoint_sha256"]
                if (c["scope"], c["step"], c["examples"]) != (scope, step, step * plan.batch):
                    raise ValueError("Incorrect step or target count")
                if (not step and h is not None) or (
                    step and not re.fullmatch("[0-9a-f]{64}", h or "")
                ):
                    raise ValueError("Unexpected checkpoint")
                if full and links.get(step) != h:
                    raise ValueError("Unmatched monitor and full checkpoint")
                links[step] = h
                values = reduce_record(data, ids, full)
                for key in ("validation", "four"):
                    counts = [r["origins"] for r in data[key]["by_run"]]
                    if origins.setdefault((scope, key), counts) != counts or (
                        not full and counts != [16] * 16
                    ):
                        raise ValueError("Different validation windows")
                scores[run, scope, step] = values
                panel = data["train"]
                if full:
                    if panel is not None or c["train_loss"] is not None:
                        raise ValueError("Unexpected training scan")
                    if (folder / "selection.json").exists() and load(folder / "selection.json")[
                        "terminal"
                    ] == c:
                        panel = load(folder / "terminal_train.json")
                train = None
                if panel is not None:
                    train = training(panel, train_ids, shared, np.ones(9), full)[0]
                if not full:
                    np.testing.assert_allclose(train, c["train_loss"], rtol=1e-12)
                rows.append(
                    {
                        "run": run,
                        "context": plan.history,
                        "boost": int(plan.startup_mix),
                        "scope": scope,
                        "step": step,
                        "targets": c["examples"],
                        "training_s": c["training_s"],
                        "train": train,
                        **dict(zip(METRICS, values.mean(1), strict=True)),
                    }
                )
    return rows, scores


def export(source, dest):
    import xl_start

    rows, scores = collect(source, xl_start, check_pair)
    for a, b in ((A, B), (C, D)):
        np.testing.assert_array_equal(scores[a, "monitor", 0], scores[b, "monitor", 0])
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "progress.csv", rows)
    paired = list(comparisons(scores))
    if paired:
        write(dest / "matched.csv", paired)


def compute_plot(dest, records, *, labels=LABELS, gpus=2, name="XL"):
    """The same errors on two clocks. Never interpolate a paired result."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ink = "#142e4a"
    fig, grid = plt.subplots(2, 2, figsize=(13, 8), sharex="col", sharey="row")
    fig.subplots_adjust(left=0.09, right=0.975, top=0.79, bottom=0.125, hspace=0.16, wspace=0.10)
    for i, key in enumerate(("reset", "lead4")):
        ticks = (
            np.array([2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100]) / 1000
        )
        for j, (clock, factor, title) in enumerate(
            (
                ("targets", 1e-6, "Sampled targets (millions)"),
                ("training_s", gpus / 3600, "Optimizer GPU-hours"),
            )
        ):
            ax = grid[i, j]
            for run, (_, color) in labels.items():
                for scope in ("monitor", "full"):
                    rows = [r for r in records if r["run"] == run and r["scope"] == scope]
                    x = np.array([float(r[clock]) * factor for r in rows])
                    y = [float(r[key]) for r in rows]
                    if scope == "monitor":
                        ax.plot(x, y, color=color, lw=1.8, marker="." if len(x) < 3 else None)
                    else:
                        ax.scatter(x, y, color=color, edgecolor="white", s=48, zorder=3)
            if i == 0:
                ax.set_title(title, loc="left", weight="bold", color=ink, pad=12)
            if j == 0:
                ax.set_ylabel(METRICS[key] + " MSE", color=ink, weight="bold")
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xlim(left=0)
            ax.grid(axis="y", color="#dce6eb")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, colors="#425974")
            ax.set_axisbelow(True)
    fig.text(
        0.035,
        0.94,
        f"{name} · Forecast error by exposure and compute",
        size=19,
        weight="bold",
        color=ink,
    )
    fig.legend(
        handles=[Line2D([], [], label=k, color=c, lw=2.4) for k, c in labels.values()],
        ncols=len(labels),
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.026, 0.887),
        fontsize=11,
    )
    fig.text(
        0.97,
        0.883,
        "Fixed monitors: lines    /    Full validation: dots",
        ha="right",
        color="#425974",
    )
    count = {2: "two", 4: "four"}[gpus]
    fig.text(
        0.5,
        0.042,
        f"Same validation scores in each column. Log MSE scale. GPU-hours = {count} GPUs × training hours per model; excludes evaluation and staging.",
        ha="center",
        color=ink,
    )
    fig.savefig(dest / "compute.png", dpi=154)
    plt.close(fig)


def plot(
    dest,
    *,
    labels=LABELS,
    gpus=2,
    name="XL",
    title="Does a longer history or more startup sampling help?",
    caption="C4 and C8 use four and eight history slots. Startup mixes 85% original draws, 10% from frames 1–100 and 5% from 1–20. Lines end at the last measured checkpoint.",
):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    records = [r for r in read(dest / "progress.csv") if int(r["step"])]
    if not records:
        raise ValueError("No trained checkpoints")
    fig = plt.figure(figsize=(15.4, 8.5))
    grid = fig.add_gridspec(
        2, 12, left=0.068, right=0.982, top=0.79, bottom=0.133, wspace=1.28, hspace=0.58
    )
    top = [fig.add_subplot(grid[0, j : j + 4]) for j in (0, 4, 8)]
    width = 12 // len(labels)
    bottom = [fig.add_subplot(grid[1, j : j + width]) for j in range(0, 12, width)]
    ink = "#142e4a"
    handles = []
    for i, (run, (label, col)) in enumerate(labels.items()):
        handles.append(Line2D([], [], label=label, color=col, lw=2.4))
        for full in (False, True):
            subset = [r for r in records if r["run"] == run and (r["scope"] == "full") == full]
            x = np.array([int(r["targets"]) / 1e6 for r in subset])
            for ax, key in zip(top, METRICS, strict=True):
                y = [float(r[key]) for r in subset]
                if full:
                    ax.scatter(x, y, s=47, color=col, edgecolors="white", zorder=4)
                else:
                    ax.plot(x, y, color=col, lw=1.95, marker="." if len(x) < 7 else None)
            if not full:
                ax = bottom[i]
                for key, style in (("train", "--"), ("reset", "-")):
                    ax.plot(
                        x,
                        [float(r[key]) for r in subset],
                        ls=style,
                        lw=2,
                        color=col,
                        marker="." if len(x) < 7 else None,
                    )
                subtitle = label
                if subset:
                    r = subset[-1]
                    subtitle += f"    {float(r['reset']) / float(r['train']):.2f}×"
                ax.set_title(subtitle, loc="left", weight="bold", color=col, fontsize=11, pad=9)
    for ax, metric in zip(top, METRICS.values(), strict=True):
        ax.set_title(metric, loc="left", color=ink, weight="bold", fontsize=12, pad=9)
    for ax in top + bottom:
        ax.grid(axis="y", color="#dce6eb")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=4, colors="#425974")
        ax.set_axisbelow(True)
        ax.set_xlim(0, max(float(r["targets"]) for r in records) * 1.04e-6)
    for group in (top, bottom):
        group[0].set_ylabel("Standardized MSE", color=ink)
    lo = min(a.get_ylim()[0] for a in bottom if a.has_data())
    hi = max(a.get_ylim()[1] for a in bottom if a.has_data())
    for ax in bottom:
        ax.set_ylim(lo, hi)
    fig.text(
        0.035,
        0.937,
        f"{name} · {title}",
        size=20,
        color=ink,
        weight="bold",
    )
    fig.legend(
        handles=handles,
        ncols=len(labels),
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.027, 0.878),
        fontsize=11.4,
    )
    fig.text(
        0.97,
        0.875,
        "Fixed validation monitors: lines    /    Full validation: dots",
        ha="right",
        color="#425974",
    )
    fig.text(
        0.04,
        0.44,
        "Reset monitors    /    validation: solid    ·    training: dashed    ·    latest validation / training ratio for each fit",
        color=ink,
        size=11.2,
        weight="bold",
    )
    fig.text(
        0.52,
        0.063,
        "Sampled targets (millions)    ·    80,000 targets = 10,000 AdamW updates",
        ha="center",
        color=ink,
        weight="bold",
    )
    fig.text(
        0.52,
        0.022,
        caption,
        ha="center",
        color="#425974",
        size=10,
    )
    fig.savefig(dest / "progress.png", dpi=154)
    plt.close(fig)
    compute_plot(dest, records, labels=labels, gpus=gpus, name=name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--dest", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.source:
        export(args.source, args.dest)
    plot(args.dest)
