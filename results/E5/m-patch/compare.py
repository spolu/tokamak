"""Reduce verified native and split-node score caches, never the retired control."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import m_pair
import m_patch
import numpy as np
from forecast.exports import digest
from forecast.startup import policy

from results.E5.grid.curves import load, write
from results.E5.progress import METRICS
from results.E5.startup.compare import collect, comparisons

NATIVE = "0167f7a7b1391168701fc8b61d02308edd2d00f5"
SPLIT = "b4e60900f897904a189559e56c74424c4883cef4"
PAIRS = (("m222", "m122"), ("m122", "m112"), ("m112", "m111"), ("m222", "m111"))
DEVICES = m_pair.Panel().DEVICES | {"m111": tuple(range(8))}
INK = "#19334b"
COLORS = {"m222": "#526984", "m122": "#c85b13", "m112": "#75499a", "m111": "#008174"}


def verify(source, run, ids):
    info = load(source / run / "identity.json")
    cfg = info["settings"]
    patch = m_patch.PATCHES[run]
    plan = m_patch.schedule(run)
    expected = json.loads(json.dumps(asdict(plan)))
    expected.update(
        run=run,
        train_ids=ids,
        objective="mse",
        patch=list(patch),
        token_grid=[n // d for n, d in zip((36, 24, 16), patch, strict=True)],
        devices=list(DEVICES[run]),
        world=len(DEVICES[run]),
        startup=policy(180783, mix=True),
        initial_sha256=load(source / "panel/preflight.json")["initial"][run],
    )
    if (
        info.pop("revision") != (NATIVE if run == "m111" else SPLIT)
        or info["history"] != 4
        or info["panel"] != "train220"
        or info["model"]
        != {"depth": 6, "width": 192, "heads": 6, "variant": "faft-zero", "grid": [36, 24, 16]}
        or any(cfg[k] != v for k, v in expected.items())
    ):
        raise ValueError(f"Unexpected source or training layout: {run}")
    for key in ("cache/scales.json", "cache/persistence.json", "calibration.json", "draws.json"):
        if digest(source / "panel" / Path(key).name) != cfg["proofs"][key]:
            raise ValueError(f"Input mismatch: {key}")
    stream = load(source / "panel/draws.json")[run]
    if set(stream) != {str(step) for step in range(10_000, 400_001, 10_000)}:
        raise ValueError("Incomplete draw plan")
    cfg["proofs"].pop("draws.json")
    for key in ("run", "patch", "token_grid", "initial_sha256", "devices", "world"):
        cfg.pop(key)
    return info, stream


def reduce(native, split):
    rows, scores, contracts, origins = [], {}, [], {}
    for run, devices in DEVICES.items():
        source = native if run == "m111" else split
        if not (source / run / "identity.json").exists() and run == "m112":
            continue
        config = SimpleNamespace(RUNS=[run], schedule=m_patch.schedule)
        part, values = collect(
            source, config, lambda folder, ids, k=run: contracts.append(verify(folder, k, ids))
        )
        if contracts[-1] != contracts[0]:
            raise ValueError("Different controls, training draws or optimizer schedules")
        for row in part:
            row["ranks"] = len(devices)
            row["optimizer_gpu_h"] = row["training_s"] * len(devices) / 3600
            if row["scope"] == "full":
                record = load(source / run / f"scores/{row['step']:06d}.json")
                for name, n in (("validation", 12144), ("four", 12096)):
                    counts = [(r["sid"], r["origins"]) for r in record[name]["by_run"]]
                    if origins.setdefault(name, counts) != counts or sum(c for _, c in counts) != n:
                        raise ValueError("Different full validation support")
        rows.extend(part)
        scores.update(values)
    return rows, list(comparisons(scores, pairs=PAIRS))


def draw(rows, dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    fig, grid = plt.subplots(2, 3, figsize=(13.2, 7.8), sharey="col")
    fig.subplots_adjust(left=0.085, right=0.98, top=0.79, bottom=0.155, wspace=0.23, hspace=0.60)
    labels = []
    for run, color in COLORS.items():
        selected = [r for r in rows if r["run"] == run and r["step"]]
        if not selected:
            continue
        label = "×".join(run[1:]) + f"  ({selected[0]['ranks']} GPUs)"
        labels.append(Line2D([], [], color=color, lw=2.3, label=label))
        for i, clock in enumerate(("targets", "optimizer_gpu_h")):
            for j, metric in enumerate(METRICS):
                ax = grid[i, j]
                for full in (False, True):
                    scan = [r for r in selected if (r["scope"] == "full") == full]
                    x = np.array([r[clock] for r in scan]) / (1e6 if i == 0 else 1)
                    y = [r[metric] for r in scan]
                    if full:
                        ax.scatter(x, y, color=color, edgecolor="white", s=66, linewidth=0.9, zorder=4)
                    else:
                        ax.plot(x, y, color=color, lw=1.6)
    for i, row in enumerate(grid):
        for j, ax in enumerate(row):
            ax.set_title(
                f"{chr(97 + i * 3 + j)}    {list(METRICS.values())[j]}",
                loc="left",
                family="serif",
                color=INK,
                fontsize=14,
            )
            ax.grid(axis="y", color="#e0e7eb", lw=0.75)
            ax.spines[["right", "top"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#abbac7")
            ax.tick_params(colors=INK, labelsize=9, length=3)
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Training targets (millions)" if not i else "Optimizer GPU-hours", color=INK)
            if not j:
                ax.set_ylabel("Standardized MSE", color=INK)
    fig.text(
        0.055,
        0.939,
        "M patch ladder   /   Validation error by exposure and compute",
        family="serif",
        color=INK,
        fontsize=20,
    )
    labels.append(Line2D([], [], marker="o", ls="", color=INK, label="Full validation"))
    fig.legend(
        handles=labels,
        loc="upper left",
        bbox_to_anchor=(0.05, 0.916),
        ncol=len(labels),
        frameon=False,
        labelcolor=INK,
    )
    fig.text(
        0.055,
        0.038,
        "Lines: 256 fixed origins.   Dots: 12,144 reset or 12,096 rollout origins.   16 simulations  ·  C4  ·  B8  ·  MSE  ·  seed 17.   Lower is better.",
        color=INK,
        fontsize=10,
    )
    fig.savefig(dest / "progress.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "split", "dest"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    records, paired = reduce(args.native, args.split)
    args.dest.mkdir(exist_ok=True, parents=True)
    write(args.dest / "progress.csv", records)
    write(args.dest / "matched.csv", paired)
    draw(records, args.dest)
