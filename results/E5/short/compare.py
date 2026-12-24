"""Matched XXL schedules, in train220 units. Never pair a monitor with a full score."""

import argparse
import re
from pathlib import Path

import numpy as np

from results.E5.grid.curves import load, read, write
from results.E5.progress import METRICS, reduce_record
from results.E5.train_valid import training

ROOT = Path(__file__).parent
REFERENCE = "xxl-1.6m"
REVISIONS = ("7e58071ce975a1f5208ef13ae6ea8c11d8582854", "67a291814935e8ff35b079238bfafc6062aa5715")
FIELDS = {"train": "Training reset", **METRICS}


def check_pair(folders, plans, train_ids):
    """Compare campaign/post/evidence/<run> with its pinned campaign/draws.json."""
    from forecast.exports import digest

    common = []
    draws = []
    for folder, plan, rev, world, devices in zip(
        folders, plans, REVISIONS, (2, 4), ([0, 1], [4, 5, 6, 7]), strict=True
    ):
        info = load(folder / "identity.json")
        cfg = info["settings"]
        if (
            info.pop("revision") != rev
            or info["panel"] != "train220"
            or cfg.pop("run") != folder.name
            or cfg["train_ids"] != train_ids
            or cfg.pop("updates") != plan.updates
            or cfg.pop("warmup") != plan.warmup
            or cfg.pop("select_at") != list(plan.select_at)
            or cfg.pop("world") != world
            or cfg.pop("devices") != devices
            or cfg["batch"] != 4
            or cfg["seed"] != 17
        ):
            raise ValueError("Unexpected XXL schedule or roster")
        path = folder.parents[2] / "draws.json"
        if digest(path) != cfg["proofs"].pop("draws.json"):
            raise ValueError("Draw manifest changed")
        draws.append(load(path))
        common.append(info)
    if (
        common[0] != common[1]
        or set(draws[0]) != {str(i) for i in range(10000, 250001, 10000)}
        or any(draws[1].get(k) != v for k, v in draws[0].items())
    ):
        raise ValueError("Changed inputs, initialization, configuration or draw prefix")


def paired(data, ids, full, step):
    scope = "full" if full else "monitor"
    scores = []
    for record in data:
        c = record["curve"]
        if (c["scope"], c["step"], c["examples"]) != (scope, step, 4 * step):
            raise ValueError("Wrong scoring support")
        scores.append(reduce_record(record, ids, full))
    new, ref = scores
    for key in ("validation", "four"):
        left, right = ([r["origins"] for r in record[key]["by_run"]] for record in data)
        if left != right or (not full and left != [16] * 16):
            raise ValueError("Mismatched per-run scoring support")
    if not step:
        np.testing.assert_array_equal(new, ref)
    row = {"scope": scope, "step": step, "targets": 4 * step}
    for key, x, y in zip(METRICS, new, ref, strict=True):
        row.update({key: x.mean(), key + "_ref": y.mean(), key + "_wins": int((x < y).sum())})
    return row


def export(folders, dest):
    import xxl_short
    from forecast import e5, e5_panel, exports

    if tuple(p.name for p in folders) != (xxl_short.RUN, REFERENCE):
        raise ValueError("Expected short and reference evidence directories")
    plan = xxl_short.schedule(xxl_short.RUN)
    ids = [c.sid for c in exports.cohort("validation")]
    train_ids = [c.sid for c in e5_panel.training()]
    shared = [c.sid for c in exports.cohort("train32")]
    check_pair(folders, (plan, e5.schedule(REFERENCE)), train_ids)
    old = {
        (r["scope"], int(r["step"])): r
        for r in read(ROOT.parent / "progress.csv")
        if r["run"] == REFERENCE
    }
    links = {}
    rows = []
    for name in ("monitor", "scores"):
        full = name == "scores"
        files = sorted((folders[0] / name).glob("*.json"))
        expected = (
            list(plan.select_at) if full else list(range(0, plan.updates + 1, plan.recover_every))
        )
        if [p.name for p in files] != [f"{i:06}.json" for i in expected[: len(files)]] or (
            not full and not files
        ):
            raise ValueError("Score gap or wrong cadence")
        # A monitor can precede its own full score, but not any older full score.
        if full and len(files) < sum(i < max(links) for i in expected):
            raise ValueError("Missing prior full validation")
        for path in files:
            step = int(path.stem)
            data = [load(folder / name / path.name) for folder in folders]
            digests = [r["curve"]["checkpoint_sha256"] for r in data]
            if step == 0:
                if digests != [None, None]:
                    raise ValueError("Unexpected checkpoint at initialization")
            elif any(not re.fullmatch("[0-9a-f]{64}", v or "") for v in digests):
                raise ValueError("Invalid checkpoint")
            if full and links.get(step) != digests:
                raise ValueError("Full score and monitor must use the same checkpoint")
            if not full:
                links[step] = digests
            row = paired(data, ids, full, step)
            ref = old[row["scope"], step]
            for k in METRICS:
                np.testing.assert_allclose(row[k + "_ref"], float(ref[k]), rtol=1e-12)
            for record, folder, key in zip(data, folders, ("train", "train_ref"), strict=True):
                panel = record["train"]
                if full:
                    if panel is not None or record["curve"]["train_loss"] is not None:
                        raise ValueError("Unexpected full training measurement")
                    terminal = folder / "terminal_train.json"
                    if (
                        terminal.exists()
                        and (folder / "selection.json").exists()
                        and load(folder / "selection.json")["terminal"]["step"] == step
                    ):
                        panel = load(terminal)
                row[key] = (
                    None if panel is None else training(panel, train_ids, shared, np.ones(9), full)[0]
                )
                if not full:
                    np.testing.assert_allclose(row[key], record["curve"]["train_loss"], rtol=1e-12)
            rows.append(row)
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "progress.csv", sorted(rows, key=lambda r: (r["step"], r["scope"] == "full")))


def plot(dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    records = [r for r in read(dest / "progress.csv") if int(r["step"])]
    last = max(int(r["targets"]) for r in records) // 1000
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), sharex=True)
    fig.subplots_adjust(left=0.095, right=0.972, top=0.794, bottom=0.135, hspace=0.39, wspace=0.24)
    styles = [("", "XXL 1M", "#af4b1d"), ("_ref", "XXL 1.6M", "#007b73")]
    for ax, (key, title) in zip(axes.flat, FIELDS.items(), strict=True):
        for suffix, _, color in styles:
            for scope in ("monitor", "full"):
                r = [x for x in records if x["scope"] == scope and x[key + suffix]]
                xs = [int(x["targets"]) / 1000 for x in r]
                ys = [float(x[key + suffix]) for x in r]
                if scope == "monitor":
                    ax.plot(xs, ys, lw=1.8, color=color, marker="." if last <= 400 else None, ms=6)
                else:
                    ax.scatter(xs, ys, ec="white", lw=0.8, color=color, s=62, zorder=3)
        ax.set_title(title, loc="left", weight="bold", fontsize=12, color="#17364c")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d8e1e9")
        ax.tick_params(length=0, pad=5, colors="#3c566c")
        ax.set_xticks(np.arange(40, last + 1, 40) if last <= 320 else np.arange(100, last + 1, 100))
        ax.set_axisbelow(True)
    fig.text(
        0.055,
        0.939,
        "XXL   /   Same training targets, different schedule lengths",
        weight="bold",
        color="#17364c",
        fontsize=17,
    )
    fig.legend(
        handles=[Line2D([], [], lw=2.5, color=c, label=s) for _, s, c in styles],
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.045, 0.92),
        ncol=2,
    )
    subtitle = "Lines: fixed monitors" + (
        "     Dots: full scores"
        if any(r["scope"] == "full" for r in records)
        else " only     ·     No full validation yet"
    )
    fig.text(0.973, 0.878, subtitle, ha="right", color="#405769", fontsize=10)
    fig.supxlabel("Sampled targets (thousands)   ·   four per optimizer update", y=0.033, fontsize=11)
    fig.supylabel("MSE in train220 units", x=0.012, fontsize=11)
    fig.savefig(dest / "progress.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, nargs=2, metavar=("SHORT", "REFERENCE"))
    cli.add_argument("--dest", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.source:
        export(args.source, args.dest)
    plot(args.dest)
