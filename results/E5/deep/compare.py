"""Deep XXL: compare verified one-step and four-step MSE by updates and by targets."""

import argparse
import re
from pathlib import Path

import numpy as np

from results.E5.grid.curves import load, read, write
from results.E5.progress import METRICS, reduce_record
from results.E5.train_valid import training

HERE = Path(__file__).parent
DEEP = "xxl-d12-relative-b8"
C = "relative"
XL = "xl-relative-b8"
# Revision, depth, width, temporal heads, batch, physical GPU ordinals.
DESIGNS = {
    DEEP: ("b06296db4bb7a89785e23057802abd12e536f8fa", 12, 1024, 32, 8, list(range(8))),
    C: ("4dd5822b899f95e6276e3657d4d28d2b3a2de154", 6, 1024, 32, 4, [0, 1]),
    XL: ("fee5d7c32bb8126bd2fb9179df7d5bc5543cac00", 6, 544, 17, 8, [4, 5, 6, 7]),
}
STYLES = {
    DEEP: ("XXL · 12 blocks · B8", "#0b736b"),
    C: ("XXL · 6 blocks · B4", "#9e4866"),
    XL: ("XL · 6 blocks · B8", "#526e9e"),
}


def controls(folders, ids):
    """Check model, layout, schedule, draw grouping and the deep fit's numerical policy."""
    from forecast import e5_repeat
    from forecast.exports import digest

    common = None
    manifests = {}
    for folder in folders:
        name = folder.name
        rev, depth, width, heads, batch, devices = DESIGNS[name]
        identity = load(folder / "identity.json")
        cfg = identity["settings"]
        model = identity["model"]
        draws = folder.parent / "panel/draws.json"
        if (
            identity.pop("revision") != rev
            or identity["panel"] != "train220"
            or identity["history"] != 4
            or model["variant"] != "faft-zero"
            or (model.pop("depth"), model.pop("width"), model.pop("heads")) != (depth, width, heads)
            or cfg.pop("run") != name
            or cfg["train_ids"] != ids
            or cfg["seed"] != 17
            or cfg["updates"] != 400_000
            or cfg["warmup"] != 8_000
            or cfg.pop("devices") != devices
            or cfg.pop("world") != len(devices)
            or cfg.pop("batch") != batch
            or cfg.pop("peak_lr") != 3e-4 * (batch / 4) ** 0.5
            or (name != C and cfg.pop("objective") != "relative")
            or (name == DEEP and cfg.pop("deterministic") != e5_repeat.policy())
            or not re.fullmatch("[0-9a-f]{64}", cfg.pop("initial_sha256"))
            or cfg["proofs"].pop("draws.json") != digest(draws)
        ):
            raise ValueError(f"Unexpected configuration for {name}")
        if common is not None and common != identity:
            raise ValueError("Training inputs, calibration or evaluation controls changed")
        common = identity
        raw = load(draws)
        manifests[name] = raw if name == C else raw[name]
    if XL in manifests and manifests[XL] != manifests[DEEP]:
        raise ValueError("B8 draw streams differ")
    for i in range(10_000, 200_001, 10_000):
        a, b = manifests[DEEP][str(i)], manifests[C][str(2 * i)]
        for k in (
            "sampler",
            "unique",
            "per_run",
            "padded_by_target",
            "padded_unique",
            "targets_4_to_31",
        ):
            if a[k] != b[k]:
                raise ValueError("Mismatch at equal exposure")


def series(folder, valid_ids, train_ids, shared):
    name = folder.name
    batch = DESIGNS[name][4]
    links = {}
    selection = folder / "selection.json"
    terminal = load(selection)["terminal"] if selection.is_file() else None
    for sub, scope, start, stride in (
        ("monitor", "monitor", 0, 10000),
        ("scores", "full", 50000, 50000),
    ):
        full = scope == "full"
        paths = sorted((folder / sub).glob("*.json"))
        if not full and not paths:
            raise ValueError("Missing initial monitor")
        if full and len(paths) < (max(links) - 1) // stride:
            raise ValueError("Missing earlier full score")
        for i, path in enumerate(paths):
            step = start + i * stride
            data = load(path)
            curve = data["curve"]
            sha = curve["checkpoint_sha256"]
            if (
                step > 400000
                or path.name != f"{step:06}.json"
                or (curve["step"], curve["scope"], curve["examples"]) != (step, scope, step * batch)
                or (step == 0 and sha is not None)
                or (step > 0 and not re.fullmatch("[0-9a-f]{64}", sha or ""))
                or (full and links.get(step) != sha)
            ):
                raise ValueError("Score support or checkpoint changed")
            if not full:
                links[step] = sha
            x = reduce_record(data, valid_ids, full)
            support = tuple(
                tuple(r["origins"] for r in data[k]["by_run"]) for k in ("validation", "four")
            )
            panel = data["train"]
            if full and (panel is not None or curve["train_loss"] is not None):
                raise ValueError("Unexpected interleaved full training score")
            if full and terminal is not None and step == terminal["step"]:
                if terminal != curve:
                    raise ValueError("Terminal score changed")
                panel = load(folder / "terminal_train.json")
            train = None if panel is None else training(panel, train_ids, shared, np.ones(9), full)[0]
            if not full:
                np.testing.assert_allclose(train, curve["train_loss"], rtol=1e-12)
            row = {"model": name, "scope": scope, "step": step, "targets": step * batch, "train": train}
            row.update(zip(METRICS, x.mean(axis=1), strict=True))
            yield row, x, support


def pairs(records):
    """Every pair shares validation cases, scoring scope and origin counts, never interpolation."""
    for axis in ("step", "targets"):
        controls = {(r["model"], r["scope"], r[axis]): (r, x, s) for r, x, s in records}
        if len(controls) != len(records):
            raise ValueError("Duplicate curve coordinate")
        for r, x, support in records:
            if r["model"] != DEEP or not r["step"]:
                continue
            for name in (C, XL):
                key = name, r["scope"], r[axis]
                if key not in controls or (name == XL and axis == "targets"):
                    continue  # Equal B8 updates also mean equal targets.
                old, y, other = controls[key]
                if other != support:
                    raise ValueError("Different validation windows")
                row = {
                    "match": axis,
                    "scope": r["scope"],
                    "step": r["step"],
                    "targets": r["targets"],
                    "against": name,
                    "other_step": old["step"],
                    "other_targets": old["targets"],
                }
                for j, k in enumerate(METRICS):
                    row[k + "_change_pct"] = 100 * (x[j].mean() / y[j].mean() - 1)
                    row[k + "_wins"] = int((x[j] < y[j]).sum())
                yield row


def reset_components(panel, fields, cases, *, validation):
    """Split the full reset MSE into orthogonal binormal mean and fluctuation errors."""
    rows = panel["by_run"]
    if [r["sid"] for r in rows] != [c.sid for c in cases] or fields[-1] != "phi":
        raise ValueError("Wrong reset panel")
    total = np.array([r["errors"][0] for r in rows])
    mean = np.array([r["details"]["mean_mse"] for r in rows])
    fluct = np.array([r["details"]["fluctuation_mse"] for r in rows])
    np.testing.assert_allclose(total, mean + fluct, rtol=1e-10)
    groups = {"all": list(range(len(cases)))}
    if validation:
        for i, case in enumerate(cases):
            groups.setdefault(case.group, []).append(i)
    for group, index in groups.items():
        for label, cols in (("all", slice(None)), *zip(fields, range(len(fields)), strict=True)):
            yield {
                "split": "validation" if validation else "train",
                "group": group,
                "runs": len(index),
                "field": label,
                "reset": total[index, cols].mean(),
                "mean_mse": mean[index, cols].mean(),
                "fluctuation_mse": fluct[index, cols].mean(),
            }


def export(folders, dest):
    from forecast import data, e5_panel, exports

    if [p.name for p in folders] not in ([DEEP, C], [DEEP, C, XL]):
        raise ValueError("Expected deep XXL, C, optionally XL B8")
    train = [c.sid for c in e5_panel.training()]
    valid = [c.sid for c in exports.cohort("validation")]
    shared = [c.sid for c in exports.cohort("train32")]
    controls(folders, train)
    records = [r for f in folders for r in series(f, valid, train, shared)]
    published = {
        (r["scope"], int(r["step"])): r
        for r in read(HERE.parent / "norms/forecasts.csv")
        if r["model"] == C
    }
    for row, _, _ in records:
        if row["model"] == C:
            ref = published.pop((row["scope"], row["step"]))
            for k in METRICS:
                np.testing.assert_allclose(row[k], float(ref[k]), rtol=1e-12)
    if published:
        raise ValueError("Incomplete historical control")
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "progress.csv", [r for r, _, _ in records])
    comparisons = list(pairs(records))
    if comparisons:
        write(dest / "pairs.csv", comparisons)
    if all((f / "selection.json").is_file() for f in folders):
        components = []
        for folder in folders:
            end = load(folder / "selection.json")["terminal"]
            score = load(folder / "scores" / f"{end['step']:06}.json")
            if score["curve"] != end:
                raise ValueError("Wrong terminal score")
            for panel, cases, validation in (
                (load(folder / "terminal_train.json"), e5_panel.training(), False),
                (score["validation"], exports.cohort("validation"), True),
            ):
                for r in reset_components(panel, data.FIELDS, cases, validation=validation):
                    components.append({"model": folder.name, "step": end["step"], **r})
        write(dest / "reset-components.csv", components)


def reset_monitors(rows, through):
    """Pair fixed-origin MSEs only; even the terminal full score uses different origins."""
    return sorted(
        (int(r["step"]) / 1000, float(r["train"]), float(r["reset"]))
        for r in rows
        if r["scope"] == "monitor" and 0 < int(r["step"]) <= through
    )


def plot(dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

    data = read(dest / "progress.csv")
    # The reference is complete. Do not compress an early deep run against 400k steps.
    through = {k: max(int(r[k]) for r in data if r["model"] == DEEP) for k in ("step", "targets")}
    fig = plt.figure(figsize=(13.6, 10.6))
    layout = fig.add_gridspec(
        2, 1, left=0.07, right=0.98, bottom=0.066, top=0.868, height_ratios=(4.9, 2.1), hspace=0.43
    )
    axes = layout[0].subgridspec(2, 3, wspace=0.2, hspace=0.34).subplots(sharey="col", sharex="row")
    models = [name for name in STYLES if any(r["model"] == name for r in data)]
    reset_grid = layout[1].subgridspec(1, len(models), wspace=0.2)
    resets = reset_grid.subplots(sharey=True, sharex=True, squeeze=False)[0]
    legend = []
    train_color = "#526375"
    for name, panel in zip(models, resets, strict=True):
        label, color = STYLES[name]
        rows = [r for r in data if r["model"] == name and int(r["step"])]
        legend.append(Line2D([], [], lw=2.4, color=color, label=label))
        panel.set_title(label, loc="left", weight="bold", color=color)
        points = reset_monitors(rows, through["step"])
        if points:
            steps, train, valid = zip(*points, strict=True)
            marker = "x" if len(steps) == 1 else None
            panel.plot(steps, train, color=train_color, ls="--", lw=1.7, marker=marker)
            panel.plot(steps, valid, color=color, lw=2, marker=marker)
            panel.fill_between(steps, train, valid, color=color, alpha=0.09, linewidth=0)
            ratio = valid[-1] / train[-1]
            panel.set_title(f"{ratio:.2f}×", loc="right", weight="bold", color=color)
        for axis, group in zip(("step", "targets"), axes, strict=True):
            for scope in ("monitor", "full"):
                subset = [r for r in rows if r["scope"] == scope and int(r[axis]) <= through[axis]]
                x = [int(r[axis]) / 1000 for r in subset]
                for ax, metric in zip(group, METRICS, strict=True):
                    y = [float(r[metric]) for r in subset]
                    if scope == "monitor":
                        ax.plot(x, y, color=color, lw=1.8, marker="x" if len(x) == 1 else None)
                    else:
                        ax.scatter(
                            x, y, color=color, edgecolors="white", s=48, linewidths=0.8, zorder=4
                        )
    for ax, title in zip(axes[0], METRICS.values(), strict=True):
        ax.set_title(title, loc="left", weight="bold", color="#1a3348")
    for i, group in enumerate((*axes, resets)):
        group[0].set_ylabel("Reset MSE · log scale" if i == 2 else "Validation MSE · log scale")
        for ax in group:
            ax.set_xlabel("Training targets (k)" if i == 1 else "AdamW updates (k)")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, steps=[1, 2, 4, 5, 10]))
            if i != 1 and through["step"] <= 60_000:
                ax.set_xticks(range(10, through["step"] // 1000 + 1, 10))
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 3, 4, 6, 8)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(axis="y", which="both", color="#e0e6ea", lw=0.7)
            ax.spines[:].set_visible(False)
            ax.tick_params(which="both", length=0, pad=5, colors="#456076")
            ax.set_axisbelow(True)
    fig.text(
        0.055,
        0.962,
        f"Relative L2 training  /  through {through['step'] // 1000}k deep XXL updates",
        fontsize=18,
        weight="bold",
        color="#18334c",
    )
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.045, 0.947), ncol=3, frameon=False)
    fig.text(0.98, 0.927, "Lines: fixed monitor     Dots: full validation", ha="right", color="#456076")
    fig.text(
        0.055,
        0.32,
        "Train vs validation  /  reset at +2 µs",
        fontsize=15,
        weight="bold",
        color="#18334c",
    )
    fig.legend(
        handles=[
            Line2D([], [], lw=1.7, color=train_color, ls="--", label="Train"),
            Line2D([], [], lw=2, color=train_color, label="Validation"),
        ],
        loc="center",
        bbox_to_anchor=(0.55, 0.326),
        ncol=2,
        frameon=False,
    )
    fig.text(0.98, 0.32, "Last monitor: validation / train", ha="right", color="#456076")
    fig.savefig(dest / "progress.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", nargs="+", type=Path)
    cli.add_argument("--dest", type=Path, default=HERE)
    args = cli.parse_args()
    if args.source:
        export(args.source, args.dest)
    plot(args.dest)
