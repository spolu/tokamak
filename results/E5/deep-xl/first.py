"""First matched Deep XL monitor. Use the same four-step origins at every lead."""

import argparse
from pathlib import Path

import numpy as np

from results.E5.grid.curves import load, read, write
from results.E5.progress import reduce_record

from . import compare


def export(source, dest):
    from forecast import e5_panel, exports

    compare.check_pair(source, [c.sid for c in e5_panel.training()])
    ids = [c.sid for c in exports.cohort("validation")]
    rows = []
    for run in compare.LABELS:
        record = load(source / run / "monitor/010000.json")
        curve = record["curve"]
        if (curve["step"], curve["examples"], curve["scope"]) != (10000, 80000, "monitor"):
            raise ValueError("Wrong checkpoint")
        reduce_record(record, ids, False)
        for case in record["four"]["by_run"]:
            if case["origins"] != 16:
                raise ValueError("Unexpected monitor support")
            for i, value in enumerate(np.mean(case["errors"], axis=1), 1):
                rows.append({"model": run, "run": case["sid"], "lead_us": 2 * i, "mse": value})
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "first.csv", rows)


def paired(rows):
    ids = sorted({r["run"] for r in rows})
    index = {(r["model"], r["run"], int(r["lead_us"])): float(r["mse"]) for r in rows}
    if len(index) != len(rows) or len(index) != 128 or len(ids) != 16:
        raise ValueError("Missing or duplicate paired measurement")
    a, b = [
        np.array([[index[k, sid, lead] for sid in ids] for lead in (2, 4, 6, 8)])
        for k in compare.LABELS
    ]
    if not np.isfinite([a, b]).all() or np.min(a) <= 0 or np.min(b) < 0:
        raise ValueError("Invalid error")
    return a.mean(1), b.mean(1), (b < a).sum(1)


def plot(dest):
    import matplotlib.pyplot as plt

    a, b, wins = paired(read(dest / "first.csv"))
    gains = 100 * (1 - b / a)
    leads = [2, 4, 6, 8]
    ink, gray = "#142e4a", "#425974"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.7))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.23, top=0.72, wspace=0.26)
    fig.text(
        0.035,
        0.9,
        "Deep XL · MSE vs relative L2 at 80,000 targets",
        size=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.825,
        "First fixed monitor   /   10,000 updates   /   Same 256 forecast origins in 16 validation simulations",
        color=gray,
        size=11,
    )
    for (name, color), values, marker in zip(
        compare.LABELS.values(), (a, b), ("o", "s"), strict=True
    ):
        left.plot(
            leads,
            values,
            label=name,
            color=color,
            lw=2,
            marker=marker,
            ms=7 if marker == "o" else 4,
        )
    left.set_xticks(leads, [f"+{t} µs" for t in leads])
    left.set_ylim(bottom=0)
    left.legend(loc="upper left", frameon=False)
    left.set_title("Standardized validation MSE", loc="left", weight="bold", color=ink)
    right.bar(leads, gains, width=1.1, color=compare.LABELS[compare.B][1])
    right.set_xticks(leads, [f"+{t} µs\n{w}/16 wins" for t, w in zip(leads, wins, strict=True)])
    right.set_title("Error reduction with relative L2", loc="left", weight="bold", color=ink)
    right.yaxis.set_major_formatter("{x:g}%")
    right.margins(y=0.19)
    for x, gain in zip(leads, gains, strict=True):
        right.annotate(
            f"{gain:.2f}%",
            (x, gain),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            color=ink,
        )
    for ax in (left, right):
        ax.grid(axis="y", color="#dce6eb")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=gray)
    fig.text(
        0.035,
        0.045,
        "Wins count simulations with lower MSE. All leads use the four-step panel, not the separate reset panel.",
        size=10,
        color=gray,
    )
    fig.savefig(dest / "first.png", dpi=154)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--dest", type=Path, default=Path(__file__).parent)
    args = cli.parse_args()
    if args.source:
        export(args.source, args.dest)
    plot(args.dest)
