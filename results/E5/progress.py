"""E5: reduce verified run-level validation records and plot the aggregate CSV offline."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
RUNS = {
    "xl-1.6m": ("XL 1.6M", "#1766ad"),
    "xl-3.2m": ("XL 3.2M", "#c25112"),
    "xxl-1.6m": ("XXL 1.6M", "#078473"),
}
METRICS = {"reset": "Reset · +2 µs", "four": "Four-step mean", "lead4": "Fourth step · +8 µs"}


def reduce_record(record, ids, full):
    curve = record["curve"]
    result = []
    for key, horizon, expected in (("validation", 1, 12144), ("four", 4, 12096)):
        panel = record[key]
        rows = panel["by_run"]
        n = expected if full else 256
        if (
            [r["sid"] for r in rows] != ids
            or sum(r["origins"] for r in rows) != n
            or panel["origins"] != n
        ):
            raise ValueError("Unexpected validation roster or support")
        x = np.asarray([r["errors"] for r in rows])
        if x.shape != (16, horizon, 9) or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("Invalid run-level MSE")
        np.testing.assert_allclose(x.mean(axis=(0, 2)), panel["lead_mse"], rtol=1e-12)
        result.append(x.mean(axis=(1, 2)))
    result.append(x[:, -1].mean(axis=1))
    by_run = np.stack(result)
    np.testing.assert_allclose(
        by_run.mean(1),
        [curve[k] for k in ("valid_loss", "valid_h4_loss", "valid_lead_4")],
        rtol=1e-12,
    )
    return by_run


def export(source, dest):
    from forecast import e5, exports

    ids = [c.sid for c in exports.cohort("validation")]
    rows, anchor = [], {}
    for run in RUNS:
        plan = e5.schedule(run)
        links = {}
        for folder, scope in (("monitor", "monitor"), ("scores", "full")):
            files = sorted((source / run / folder).glob("*.json"))
            steps = (
                list(range(0, plan.updates + 1, plan.recover_every))
                if folder == "monitor"
                else plan.select_at
            )
            if not files or [int(p.stem) for p in files] != list(steps[: len(files)]):
                raise ValueError("Missing or unexpected score")
            for path in files:
                record = json.loads(path.read_bytes())
                curve = record["curve"]
                step = int(path.stem)
                if (curve["scope"], curve["step"], curve["examples"]) != (scope, step, 4 * step):
                    raise ValueError("Misaligned checkpoint")
                if folder == "monitor":
                    links[step] = curve["checkpoint_sha256"]
                elif not links[step] or links[step] != curve["checkpoint_sha256"]:
                    raise ValueError("Different checkpoints for monitor and full evaluation")
                x = reduce_record(record, ids, scope == "full")
                row = {
                    "run": run,
                    "scope": scope,
                    "step": step,
                    "targets": 4 * step,
                    **dict(zip(METRICS, x.mean(1), strict=True)),
                }
                if run == "xl-1.6m":
                    anchor[scope, step] = x
                for j, k in enumerate(METRICS):
                    ref = anchor.get((scope, step))
                    row[k + "_wins_vs_anchor"] = (
                        int((x[j] < ref[j]).sum()) if run != "xl-1.6m" and ref is not None else ""
                    )
                rows.append(row)
    with (dest / "progress.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with (dest / "progress.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["step"]) > 0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, wspace=0.31, top=0.75, bottom=0.22)
    for ax, (key, label) in zip(axes, METRICS.items(), strict=True):
        ax.set_title(label, loc="left", weight="bold", color="#19334a", fontsize=12, pad=10)
        for run, (_, color) in RUNS.items():
            for scope in ("monitor", "full"):
                sub = [r for r in rows if r["run"] == run and r["scope"] == scope]
                x = [int(r["targets"]) / 1000 for r in sub]
                y = [float(r[key]) for r in sub]
                if scope == "monitor":
                    ax.plot(x, y, linewidth=1.6, color=color, alpha=0.72)
                else:
                    ax.scatter(x, y, s=49, color=color, edgecolor="white", linewidth=0.9, zorder=3)
        ax.grid(axis="y", color="#d9e3eb")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#42566a")
        ax.set_axisbelow(True)
        if max(int(r["targets"]) for r in rows) == 3200000:
            ax.set_xticks(np.arange(0, 3201, 800))
        elif max(int(r["targets"]) for r in rows) <= 320000:
            ax.set_xticks(np.arange(40, 1 + max(int(r["targets"]) for r in rows) / 1000, 40))
    axes[0].set_ylabel("Validation MSE")
    fig.supxlabel("Sampled training targets (thousands)", y=0.055, fontsize=11)
    handles = [Line2D([], [], color=c, label=name, lw=2.5) for name, c in RUNS.values()]
    fig.legend(handles=handles, ncol=3, loc="upper left", bbox_to_anchor=(0.05, 0.99), frameon=False)
    fig.text(
        0.985,
        0.924,
        "Lines: fixed monitors     Dots: full validation",
        ha="right",
        color="#42566a",
        fontsize=11,
    )
    fig.savefig(dest / "progress.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--source", type=Path, help="Directory of verified private monitor and full reports"
    )
    cli.add_argument("--dest", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.source:
        export(args.source, args.dest)
    plot(args.dest)
