"""All six starts. Read only the aggregate benchmark CSVs."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PANEL = ("00046", "00050", "00194", "00222", "00226", "00254")
NAMES = ("primary", "shared", "orbit")
LABELS = ("Original", "Shared work", "Path sheath")
COLORS = ("#8897ab", "#e17b27", "#057d81")


def records(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def crosses(series, level):
    return next((float(r["us"]) for r in series if float(r["ny_over_n0"]) > level), None)


def extract(root):
    tables = {}
    rows = []
    for method in NAMES:
        p = root / method
        series = records(p / "onset.csv")
        # In Git, share one copy of the identical kinetic records across all arms.
        if method != "primary" and not any(r["model"] == "Gkeyll" for r in series):
            series.extend(r for sid in PANEL for r in tables[sid, "Gkeyll"])
        panel = records(p / "runs.csv")
        if tuple(sorted(r["run"] for r in panel)) != PANEL:
            raise ValueError("Unexpected panel")
        for r in panel:
            sid = r["run"]
            for model, last in (("Gkeyll", r["native_end"]), ("fluid", r["frames"])):
                selected = [a for a in series if a["run"] == sid and a["model"] == model]
                if [int(a["frame"]) for a in selected] != list(range(int(last) + 1)):
                    raise ValueError("Incomplete trace")
                key = (sid, model if model == "Gkeyll" else method)
                if tables.setdefault(key, selected) != selected:
                    raise ValueError("Different kinetic references")
            ref = tables[sid, "Gkeyll"]
            sol = tables[sid, method]
            cross = crosses(ref, 0.01)
            hit = crosses(sol, 0.01)
            signed = sum(float(r.get("exchange_" + tag, 0)) for tag in "ei")
            total = sum(float(r.get("absolute_" + tag, 0)) for tag in "ei")
            rows.append(
                {
                    "run": sid,
                    "method": method,
                    "Gkeyll_1e4_us": crosses(ref, 1e-4),
                    "fluid_1e4_us": crosses(sol, 1e-4),
                    "Gkeyll_1pct_us": cross,
                    "fluid_1pct_us": hit,
                    "ratio": hit / cross if hit is not None else None,
                    "last_saved_us": float(sol[-1]["us"]),
                    "complete_2ms": int(not r["failure"] and int(r["frames"]) == 1000),
                    "exchange": signed,
                    "absolute": total,
                    "worst_energy": r["worst_energy"],
                }
            )
    return rows, tables


def plot(tables, path):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.981, top=0.75, bottom=0.18, wspace=0.095, hspace=0.34)
    fig.text(
        0.028, 0.943, "The autonomous density fluctuations arrive late", fontsize=16, weight="bold"
    )
    fig.text(
        0.029,
        0.89,
        "First six comparisons  /  fluid input target 1/6 of deck value  /  crosses mark last output before failure",
        color="#475965",
        fontsize=10,
    )
    for ax, sid in zip(axes.flat, PANEL, strict=True):
        ax.set_title(sid, fontsize=11, loc="left", weight="bold")
        ax.axhline(0.01, color="#b7c1ca", ls="--", lw=1)
        for key, label, c in zip(
            ("Gkeyll", *NAMES), ("Gkeyll", *LABELS), ("#161c2e", *COLORS), strict=True
        ):
            data = tables[sid, key][1:]
            t = np.array([float(r["us"]) for r in data])
            amp = np.array([float(r["ny_over_n0"]) for r in data])
            ax.plot(t, amp, color=c, lw=1.15, label=label)
            if key != "Gkeyll" and len(data) < 1000:
                ax.plot(t[-1], amp[-1], color=c, marker="x", markersize=7, markeredgewidth=1.6)
        ax.set(
            xscale="log",
            yscale="log",
            ylim=(1e-16, 1.0),
            xlim=(2.0, 2200.0),
            xticks=[2, 10, 50, 200, 1000],
            yticks=[1e-15, 1e-11, 1e-7, 1e-3, 1],
        )
        ax.set_xticklabels(["2", "10", "50", "200", "1,000"])
        ax.tick_params(labelsize=8)
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.021, 0.878),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.013, 0.45, "Electron density RMS / n₀", rotation=90, ha="center", va="center", fontsize=10
    )
    fig.text(0.52, 0.095, "Time from initialization (µs)", ha="center", fontsize=10)
    fig.text(
        0.029,
        0.031,
        "Dashed line: 1% RMS after removing each ring’s instantaneous mean. Early kinetic data are float32 cell means; fluid traces use float64.",
        fontsize=8.5,
        color="#475965",
    )
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    rows, tables = extract(args.root)
    with (args.dest / "starts.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(tables, args.dest / "starts.png")
