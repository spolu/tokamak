"""One-step reset error on each fit's train runs and the common validation panel."""

import argparse
import csv
from pathlib import Path

import numpy as np

from results.E5.versus import ORIGINALS, ROOT, STYLES, load

RUNS = ("xl-400k", "xl-1.6m", "xxl-1.6m", "xl-3.2m")
NAME = "train-valid"


def training(panel, ids, shared, weights, full):
    """Average over runs, not origins. Also retain the matched train32 subset."""
    rows = panel["by_run"]
    values = np.asarray([r["errors"] for r in rows])
    counts = np.asarray([r["origins"] for r in rows])
    mask = np.array([sid in shared for sid in ids])
    if (
        [r["sid"] for r in rows] != ids
        or len(set(ids)) != 220
        or mask.sum() != 32
        or counts.sum() != panel["origins"]
        or (counts <= 0).any()
        or (full and (counts.sum(), counts[mask].sum()) != (173963, 26102))
        or (not full and not (counts == 16).all())
        or values.shape != (220, 1, 9)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or weights.shape != (9,)
        or not np.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError("Invalid E5 train support or scales")
    np.testing.assert_allclose(values.mean(), panel["mse"], rtol=1e-12)
    mse = values[:, 0] * weights
    return mse.mean(), mse[mask].mean()


def export(evidence, xl400, dest):
    from forecast import data, e5_panel, exports, panels

    base = load(xl400 / "identity.json")
    shared = [c.sid for c in exports.cohort("train32")]
    ids = [c.sid for c in e5_panel.training()]
    if (
        base["revision"] != ORIGINALS[RUNS[0]][1]
        or exports.digest(panels.SCALE_FILE) != panels.SCALE_PIN
        or tuple(base["field_order"]) != data.FIELDS
        or base["settings"]["support_history"] != 32
    ):
        raise ValueError("Wrong XL 400k reference")
    sigma = np.asarray(load(panels.SCALE_FILE)["moment9"]["std"])
    np.testing.assert_array_equal(sigma, base["transforms"]["fields"]["std"])
    comparison = dest / "vs-xl.csv"
    with (comparison if comparison.exists() else ROOT / "vs-xl.csv").open() as f:
        valid = {
            (r["run"], r["scope"], int(r["targets"])): float(r["reset"])
            for r in csv.DictReader(f)
            if r["run"] in RUNS
        }
    rows = []

    def add(run, scope, targets, train, subset):
        val = valid.pop((run, scope, targets))
        rows.append(
            {
                "run": run,
                "scope": scope,
                "targets": targets,
                "train": train,
                "validation": val,
                "valid_over_train": val / train if train is not None else None,
                "train32_subset": subset,
            }
        )

    with (ROOT.parent / "E2d/double/losses.csv").open() as f:
        for r in csv.DictReader(f):
            if r["job"] == "xl" and int(r["examples"]) > 0:
                n = int(r["examples"])
                train = float(r["train_loss"])
                add(RUNS[0], r["scope"], n, train, train)
                if rows[-1]["validation"] != float(r["valid_loss"]):
                    raise ValueError("Changed historical validation score")

    for run in RUNS[1:]:
        folder = evidence / run
        ident = load(folder / "identity.json")
        cfg = ident["settings"]
        markers = dict(zip(ids, ident["inputs"], strict=True))
        terminal = None
        if (folder / "selection.json").exists():
            terminal = load(folder / "selection.json")["terminal"]
        steps = sorted(n // 4 for name, kind, n in valid if name == run and kind == "monitor")
        budget = 800000 if run == "xl-3.2m" else 400000
        if (
            cfg["run"] != run
            or cfg["train_ids"] != ids
            or [markers[sid] for sid in shared] != base["inputs"]
            or cfg["validation_markers"] != base["settings"]["validation_markers"]
            or cfg["startup"]["evaluation_support_history"] != 32
            or ident["field_order"] != base["field_order"]
            or cfg["updates"] != budget
            or not steps
            or steps[-1] > budget
            or steps != list(range(10000, steps[-1] + 1, 10000))
            or (terminal is None and run != "xl-3.2m")
            or (terminal is not None and terminal["step"] != steps[-1])
        ):
            raise ValueError("Mismatched panels or checkpoint coverage")
        weights = (np.asarray(ident["transforms"]["fields"]["std"]) / sigma) ** 2
        for step in steps:
            record = load(folder / f"monitor/{step:06}.json")
            curve = record["curve"]
            if curve["step"] != step or curve["train_loss"] != record["train"]["mse"]:
                raise ValueError("Mismatched monitor")
            add(run, "monitor", 4 * step, *training(record["train"], ids, shared, weights, False))
            if step % 50000 == 0:
                if (run, "full", 4 * step) not in valid:
                    if step == steps[-1] and terminal is None:
                        continue
                    raise ValueError("Missing full validation record")
                full = load(folder / f"scores/{step:06}.json")["curve"]
                if full["checkpoint_sha256"] != curve["checkpoint_sha256"]:
                    raise ValueError("Different checkpoints")
                pair = (None, None)
                if terminal is not None and step == terminal["step"]:
                    if full != terminal:
                        raise ValueError("Mismatched terminal checkpoint")
                    pair = training(load(folder / "terminal_train.json"), ids, shared, weights, True)
                add(run, "full", 4 * step, *pair)
    if valid:
        raise ValueError("Unmatched validation records")
    with (dest / f"{NAME}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    with (dest / f"{NAME}.csv").open() as f:
        rows = list(csv.DictReader(f))
    ink, muted = "#183047", "#486077"
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6), width_ratios=(1.35, 1))
    fig.subplots_adjust(left=0.07, right=0.934, bottom=0.23, top=0.73, wspace=0.19)
    fig.text(0.03, 0.91, "FAFT   /   Training and validation error", color=ink, size=19, weight="bold")
    fig.text(0.97, 0.92, "One-step forecast   ·   +2 µs", ha="right", color=muted, size=13)
    handles = [Line2D([], [], lw=3, color=STYLES[r][1], label=STYLES[r][0]) for r in RUNS]
    handles += [
        Line2D([], [], color=ink, lw=2, label="Validation"),
        Line2D([], [], color=ink, lw=2, ls="--", label="Training"),
        Line2D([], [], color=ink, marker="o", ls="", label="Full validation"),
        Line2D([], [], color=ink, marker="o", mfc="white", mew=1.6, ls="", label="Full training"),
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.835),
        ncol=8,
        frameon=False,
        labelcolor=ink,
        fontsize=11,
        columnspacing=1.2,
    )
    for ax, title in ((left, "Reset MSE"), (right, "Validation MSE / training MSE")):
        ax.set_title(title, loc="left", color=ink, size=13, weight="bold", pad=10)
        ax.set_xscale("log")
        ax.set_xlim(9, 3600)
        ticks = [10, 20, 40, 100, 200, 400, 800, 1600, 3200]
        ax.set_xticks(ticks, labels=[f"{n}k" if n < 1000 else f"{n / 1000:g}M" for n in ticks])
        ax.set_axisbelow(True)
        ax.grid(color="#e0e8ed", lw=0.8)
        ax.tick_params(length=0, pad=6, colors=muted, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.xaxis.set_minor_locator(NullLocator())
    left.set_yscale("log")
    left.set_ylim(0.0021, 0.045)
    ticks = [0.0025, 0.003, 0.004, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04]
    left.set_yticks(ticks, labels=[f"{v:g}" for v in ticks])
    left.yaxis.set_minor_locator(NullLocator())
    right.axhline(1, lw=1.1, color="#8a9eae")
    ticks = np.arange(1, 1.7, 0.1)
    right.set_yticks(ticks, labels=[f"{v:.1f}×" for v in ticks])
    for run in RUNS:
        color = STYLES[run][1]
        for key in ("validation", "train", "valid_over_train"):
            ax = right if key == "valid_over_train" else left
            train = key == "train"
            for scope in ("monitor", "full"):
                part = [r for r in rows if r["run"] == run and r["scope"] == scope and r[key]]
                x = [int(r["targets"]) / 1000 for r in part]
                y = [float(r[key]) for r in part]
                if scope == "monitor":
                    ax.plot(x, y, color=color, lw=1.9, ls="--" if train else "-", alpha=0.88)
                else:
                    ax.scatter(
                        x,
                        y,
                        s=48,
                        facecolor="white" if train else color,
                        edgecolor=color if train else "white",
                        lw=1.5 if train else 1,
                        zorder=4,
                    )
                    if ax == right and y:
                        ax.annotate(
                            f"{y[-1]:.2f}×",
                            (x[-1], y[-1]),
                            xytext={
                                "xxl-1.6m": (-22, 27),
                                "xl-1.6m": (8, -8),
                            }.get(run, (10, 4)),
                            textcoords="offset points",
                            va="center",
                            color=color,
                            weight="bold",
                            size=11,
                        )
    fig.text(0.5, 0.126, "Sampled training targets", ha="center", color=ink, size=12)
    fig.text(
        0.03,
        0.046,
        "Lines: fixed windows. Dots: full scores. Ratios use matching evaluations only.",
        color=muted,
        size=10.5,
    )
    fig.text(
        0.97, 0.046, "Original train32 scale  ·  16 validation runs", ha="right", color=muted, size=10.5
    )
    fig.savefig(dest / f"{NAME}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", nargs=2, type=Path, metavar=("E5", "XL400"))
    cli.add_argument("--dest", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.source:
        export(*args.source, args.dest)
    plot(args.dest)
