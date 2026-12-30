"""One-sided density spectra at initial seed and archived onset. No trajectories."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def draw(path, dest):
    with path.open() as f:
        rows = list(csv.DictReader(f))

    def shares(sid, source, field, key="share"):
        data = [r for r in rows if (r["run"], r["source"], r["field"]) == (sid, source, field)]
        if [int(r["k"]) for r in data] != list(range(1, 13)):
            raise ValueError("Missing or repeated modes")
        return 100 * np.array([float(r[key]) for r in data])

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.45))
    fig.subplots_adjust(left=0.069, right=0.985, top=0.75, bottom=0.245, wspace=0.27)
    fig.text(
        0.028,
        0.926,
        "The first disturbance favors mode 11 in both shapes. The archived peaks differ.",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.029,
        0.856,
        "Share of nonuniform density power (%)    /    κ = 1.7    /    1 MW label    /    24 cells over the same periodic sector",
        color="#475965",
        fontsize=10,
    )
    k = np.arange(1, 13)
    pred = shares("00194", "cpu", "ne", "dipole")
    axes[0].plot(k, pred, color="#162d47", lw=1.5, label="Ideal dipole", zorder=1)
    for sid, sign, color in (("00194", "NT", "#c8521d"), ("00222", "PT", "#007874")):
        v = shares(sid, "cpu", "ne")
        axes[0].scatter(
            k,
            v,
            s=61 if sign == "NT" else 14,
            label=sign + " electrons",
            facecolors="none" if sign == "NT" else color,
            edgecolors=color,
            lw=1.3,
            zorder=3,
        )
    axes[0].set(ylim=(0, 20), yticks=[0, 5, 10, 15, 20])
    axes[0].set_title("CPU first step  ·  ~5 ns", fontsize=11, weight="bold", loc="left")
    axes[0].legend(loc="upper left", borderaxespad=0.15, fontsize=8, frameon=False)
    for ax, sid, title, color in zip(
        axes[1:],
        ("00194", "00222"),
        ("Negative δ  ·  ~10 µs", "Positive δ  ·  ~14 µs"),
        ("#c8521d", "#007874"),
        strict=True,
    ):
        ax.set_title(title, fontsize=11, weight="bold", loc="left")
        e = shares(sid, "archive", "ne")
        i = shares(sid, "archive", "ni")
        ax.bar(k - 0.18, e, width=0.36, color=color, label="Electrons")
        ax.bar(k + 0.18, i, width=0.36, color=color, alpha=0.43, label="Ions")
        ax.plot(k, pred, color="#162d47", lw=1.25, ls="--", label="Ideal dipole")
        ax.set(ylim=(0, 100), yticks=range(0, 101, 25))
        ax.legend(loc="upper left", borderaxespad=0.15, fontsize=8, frameon=False)
        peak = e.argmax()
        ax.text(
            k[peak] - 0.3,
            e[peak] + 2.5,
            f"{e[peak]:.1f}%",
            color=color,
            ha="right",
            weight="bold",
            fontsize=9,
        )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set(xlim=(0.5, 12.5), xticks=k, xlabel="Binormal mode k")
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.6, alpha=0.28)
    fig.text(
        0.029,
        0.068,
        "Left: independent CPU cold starts. Right: first archived frame above 0.01% electron RMS. Different vertical scales; no time series joins these samples.",
        color="#475965",
        fontsize=9,
    )
    fig.savefig(dest, dpi=160)


if __name__ == "__main__":
    root = Path(__file__).parent
    draw(root / "bias.csv", root / "bias.png")
