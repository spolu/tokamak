"""All perturbed inputs: distinguish completed intervals, invalid traces and stopped prefixes."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(folder, name):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def draw(folder):
    runs = read(folder, "runs")
    gains = read(folder, "pairs")
    prefix = read(folder, "prefix")
    fig, ax = plt.subplots(2, 3, figsize=(11.2, 6.6))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.2, top=0.75, wspace=0.22, hspace=0.55)
    fig.text(
        0.055,
        0.923,
        "Growth tests stopped before the kinetic endpoint",
        fontsize=17,
        fontweight="bold",
        color="#132b42",
    )
    fig.text(
        0.055,
        0.858,
        "Modified background only. Lines end at the last saved state, not the failed stage.",
        fontsize=11,
        color="#3e5466",
    )
    fig.text(
        0.055,
        0.055,
        "×  Saved prefix end      ○  First saved invalid trace or corner      ◇  First failed Gram stage (six only)      ···  Half timestep",
        fontsize=9.4,
        color="#3e5466",
    )
    for a, (sid, ny, tag, k) in zip(
        ax.ravel(),
        [
            ("00194", 24, 4, 11),
            ("00194", 48, 4, 11),
            ("00194", 48, 4, 22),
            ("00222", 24, 6, 7),
            ("00222", 48, 6, 7),
            ("00222", 48, 5, 22),
        ],
        strict=True,
    ):
        shape = "NT" if sid == "00194" else "PT"
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=9, colors="#425367")
        a.set_axisbelow(True)
        a.grid(axis="y", color="#e2e8ec")
        a.axhline(1.0, color="#7890a5", lw=0.8)
        a.set_yscale("log")
        a.set_ylim(0.28, 600.0)
        a.set_yticks([0.5, 1, 3, 10, 30, 100, 300], ["0.5", "1", "3", "10", "30", "100", "300"])
        a.set_xlim(-0.025, 2.1)
        a.set_xticks(np.arange(5) / 2)
        a.set_title(
            f"{shape} · {ny} cells · k{k} · {2 * tag}–{2 * tag + 2} µs",
            loc="left",
            fontsize=10,
            color="#132b42",
            fontweight="bold",
        )

        def select(r, order, steps, sid=sid, ny=ny, tag=tag, k=k):
            return (
                r["run"],
                int(r["ny"]),
                int(r["frame"]),
                r["arm"],
                int(r["moments"]),
                int(r.get("steps", steps)),
                int(r.get("k", k)),
            ) == (sid, ny, tag, "contrast", order, steps, k)

        for width, color in ((4, "#be6027"), (6, "#007c76")):
            for n in (1000, 2000):
                (r,) = [r for r in runs if select(r, width, n)]
                series = [p for p in prefix if select(p, width, n)]
                t = np.array([float(x["elapsed_us"]) for x in series])
                y = np.array([float(x["gain"]) for x in series])
                fine = n == 2000
                a.plot(
                    t,
                    y,
                    color=color,
                    lw=1.6 if fine else 2.8,
                    ls=":" if fine else "-",
                    alpha=1 if fine else 0.47,
                )
                if r["status"] == "stop":
                    a.scatter(t[-1], y[-1], s=35, color=color, marker="x", zorder=4)
                if not fine:
                    continue
                for name, marker in (("first_trace", "o"), ("gram_step", "D")):
                    if not r[name]:
                        continue
                    p = float(r[name]) / n * float(r["duration_us"])
                    a.scatter(
                        p,
                        np.interp(p, t, y),
                        edgecolors=color,
                        facecolors="none",
                        s=34,
                        lw=1.2,
                        marker=marker,
                        zorder=5,
                    )
        (entry,) = [r for r in gains if select(r, 6, 2000)]
        truth = float(entry["ref_gain"])
        a.scatter(2.0, truth, color="#173552", marker="o", s=29, zorder=5)
        a.text(
            1.91,
            truth,
            f"{truth:.1f}×",
            color="#173552",
            ha="right",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
        if a in ax[:, 0]:
            a.set_ylabel("Amplitude / initial", fontsize=9)
        if a in ax[-1]:
            a.set_xlabel("Elapsed µs", fontsize=9)
    for x, label, col in (
        (0.055, "━  Four moments", "#be6027"),
        (0.244, "━  Six moments", "#007c76"),
        (0.42, "●  Gkeyll reference at 2 µs", "#173552"),
    ):
        fig.text(x, 0.802, label, fontsize=10, color=col, fontweight="bold")
    fig.savefig(folder / "prefix.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).parent)
