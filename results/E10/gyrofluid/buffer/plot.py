"""Plot the autonomous B / V horizon and prescribed mode comparisons from aggregate tables."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK = "#172e39"
MUTED = "#455d64"
GREEN = "#006b61"
BLUE = "#4e71a9"
ORANGE = "#b04d08"
PALE = "#dfe6e2"


def load(folder, key):
    with (folder / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def draw(src, dest):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
        }
    )
    runs = [v for v in load(src, "runs") if v["scheme"] == "B"]
    earlier = load(src, "extension")
    growth = load(src, "phase")
    fig = plt.figure(figsize=(11.5, 9.2))
    fig.text(0.065, 0.938, "Does the conservative margin buy physical time?", weight="bold", size=19)
    fig.text(
        0.065,
        0.899,
        "Four-moment fluid · no imposed seed in cold runs · actual Gkeyll perturbations on a modified background",
        size=11,
    )
    ax = fig.add_axes((0.227, 0.577, 0.688, 0.246))
    y = []
    labels = []
    cases = [
        ("00194", "cold", "NT cold"),
        ("00222", "cold", "PT cold"),
        ("00194", "radial", "NT perturbed"),
        ("00222", "radial", "PT perturbed"),
    ]
    for i, (sid, arm, label) in enumerate(cases):
        for sub, color, offset in [("1000", GREEN, 0.0), ("2000", BLUE, 0.88)]:
            yy = 8.7 - i * 2.35 - offset

            def pick(rows, s=sid, a=arm, n=sub):
                (r,) = [v for v in rows if (v["run"], v["arm"], v["sub"]) == (s, a, n)]
                return r

            row = pick(runs)
            old = pick(earlier)
            y.append(yy)
            labels.append(f"{label}   /   {int(sub):,}")
            end = float(row["last_us"])
            start = float(row["start_us"])
            flag = float(row["first_trace_us"] or end)
            ax.plot([start, flag], [yy, yy], color=color, lw=2.7)
            if flag < end:
                ax.plot([flag, end], [yy, yy], color=color, lw=2.7, ls="--")
                ax.plot(flag, yy, marker="|", mew=1.5, ms=10, color=MUTED)
            ax.plot(float(old["old_us"]), yy, "o", mfc="white", mec=INK, ms=6, mew=1.35)
            ax.plot(end, yy, "x" if row["status"] == "stopped" else "s", color=ORANGE, ms=7, mew=1.7)
            ax.text(end + 0.5, yy, f"{end:.2f}", va="center", color=color, size=9.5)
    ax.set_yticks(y, labels)
    ax.set_xticks(np.arange(0, 34, 4))
    ax.set_xlim(-0.15, 33)
    ax.set_ylim(-0.19, 9.46)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=PALE)
    ax.axvline(32, color=MUTED, ls=":", lw=1.7)
    ax.tick_params(length=0, pad=8)
    ax.set_xlabel("Last accepted clock (µs)   /   target ≈32 µs")
    h = [
        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="Old V stop"),
        Line2D([], [], marker="x", ms=7, ls="", color=ORANGE, label="B refusal"),
        Line2D([], [], color=MUTED, ls="--", label="After first full-screen failure"),
    ]
    ax.legend(handles=h, frameon=False, bbox_to_anchor=(0, 1.15), loc="upper left", ncol=3, fontsize=10)
    fig.text(
        0.065,
        0.465,
        "Perturbed starts   /   signed mode similarity to Gkeyll",
        size=14,
        weight="bold",
    )
    for j, (sid, k, shape) in enumerate([("00194", 11, "NT"), ("00222", 7, "PT")]):
        bx = fig.add_axes((0.099 + 0.477 * j, 0.191, 0.37, 0.196))
        bx.set_title(f"{shape}   /   k{k}", loc="left", pad=10)
        for sub, color in [("1000", GREEN), ("2000", BLUE)]:
            rows = [
                r
                for r in growth
                if r["run"] == sid and r["sub"] == sub and int(r["frame"]) > (4 if not j else 6)
            ]
            times = [float(v["time_us"]) for v in rows]
            for i, (key, col, marker, text) in enumerate(
                [
                    ("cosine", color, "o" if sub == "1000" else "s", f"B {int(sub):,}"),
                    ("seed_vs_ref", MUTED, "^", "Unchanged input"),
                ]
            ):
                if i and sub == "2000":
                    continue
                bx.plot(
                    times,
                    [float(v[key]) for v in rows],
                    marker=marker,
                    lw=1.6,
                    color=col,
                    label=text,
                    ms=7,
                    mfc="white" if sub == "2000" or j else col,
                    ls=":" if i else "--" if j else "-",
                )
        bx.axhline(0, color=MUTED, lw=0.9)
        bx.set_ylim(-1.06, 1.06)
        bx.set_yticks([-1, -0.5, 0, 0.5, 1], ["−1", "−0.5", "0", "0.5", "1"])
        bx.set_xticks(np.arange(10 + 4 * j, 16 + 4 * j, 2))
        bx.set_xlim(9.7 + 4 * j, 14.3 + 4 * j)
        bx.set_axisbelow(True)
        bx.grid(color=PALE)
        bx.tick_params(length=0, pad=6)
        bx.set_xlabel("Time (µs)")
        if j == 0:
            bx.set_ylabel("Unshifted cosine")
        else:
            bx.text(0.99, 1.105, "Flagged PT samples", ha="right", transform=bx.transAxes, color=ORANGE)
    bx.legend(ncol=3, bbox_to_anchor=(0.03, -0.33), loc="upper right", frameon=False)
    fig.text(
        0.062,
        0.04,
        "A negative cosine means anticorrelation. Dashes mark a failed full screen, not missing points.",
        color=MUTED,
    )
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    draw(*map(Path, sys.argv[1:]))
