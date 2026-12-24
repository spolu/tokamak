"""Plot the three candidate losses and electron diagnostics from public tables."""

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
INK = "#14324b"
ORANGE = "#c74324"
TEAL = "#00796e"
BLUE = "#3264ab"
GREY = "#6b7787"


def read(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def column(rows, key, group=None):
    return np.array([float(v[key]) for v in rows if group is None or v["group"] == group])


def page(title, subtitle):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.7))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.115, top=0.816, hspace=0.53, wspace=0.24)
    fig.text(0.055, 0.939, title, fontsize=19, weight="bold", color=INK)
    fig.text(0.055, 0.894, subtitle, fontsize=11, color="#3b556a")
    for ax in axes.flat:
        ax.grid(axis="y", color="#dce4e9", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#c2cfd6")
        ax.tick_params(labelsize=9, colors=INK)
    return fig, axes.flatten()


def save(fig, path):
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=155, facecolor="white", metadata={"Software": "Tokamak · E5"})
    plt.close(fig)


def history(dest):
    rows = read(dest / "checkpoints.csv")
    windows = read(dest / "prefixes.csv")
    base = {row["group"]: row for row in windows if row["frames"] == "100"}
    x = column(rows, "step") / 1000
    fig, axes = page(
        "XXL 1.6M   /   Three candidate losses during training",
        "40 checkpoints  ·  16 warm continuations each  ·  200 µs per case  ·  log scales  ·  no auxiliary training",
    )
    for ax, title, key, color, control in zip(
        axes,
        (
            "Whole-state correction MSE",
            "Electron temperature violations (%)",
            "Log-variance MSE",
            "Signed turbulent flux MSE",
        ),
        ("correction", "Tpar_e", "power", "flux"),
        (INK, ORANGE, BLUE, TEAL),
        ("Gkeyll B", None, "Gkeyll A vs B", "Gkeyll A vs B"),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color=INK, pad=10)
        ax.set_yscale("log")
        factor = 100 if key == "Tpar_e" else 1
        ax.set_xticks(np.arange(0, 401, 50))
        ax.set_xlim(0, 406)
        ax.set_xlabel("Optimizer updates (thousands)", fontsize=9)
        y = column(rows, key) * factor
        label = {"correction": "All", "Tpar_e": "Parallel"}.get(key, "XXL")
        ax.plot(x, y, color=color, lw=1.75, marker="o", ms=3, label=label)
        if key in ("correction", "Tpar_e"):
            k, name, c = (
                ("electron", "Electron share", ORANGE)
                if key == "correction"
                else ("Tperp_e", "Perpendicular", BLUE)
            )
            ax.plot(x, column(rows, k) * factor, color=c, lw=1.45, label=name)
        if control is not None:
            value = float(base["Gkeyll_B" if key == "correction" else "Gkeyll_A"][key])
            ax.axhline(value, color=GREY, ls="--", lw=1.35, label=control)
        else:
            ax.axhline(0.11306356005538248, color=GREY, ls="--", lw=1.35, label="Parallel limit")
        for idx in (25, 39):
            ax.scatter(x[idx], y[idx], s=48, ec=color, fc="white", lw=1.8, zorder=5, clip_on=False)
        ax.legend(
            loc="upper right",
            ncol=1 if key == "Tpar_e" else 2,
            fontsize=8.2,
            framealpha=0.9,
            edgecolor="none",
        )
    fig.text(
        0.055,
        0.028,
        "Open circles: 1.04M and 1.6M targets. A and B are adjacent Gkeyll windows, not a forecast floor.",
        color=GREY,
        fontsize=10,
    )
    save(fig, dest / "losses.png")


def origin(dest):
    fig, (a, b, c, d) = page(
        "XXL 1.6M   /   Electron violations begin on the first step",
        "Nonpositive parallel electron temperature at positive density  ·  percent of all samples on the stated support",
    )
    lead = read(dest / "time.csv")
    rad = read(dest / "radius.csv")
    amp = read(dest / "amplitude.csv")
    outer = read(dest / "boundary.csv")
    series = [
        ("XXL_1600k", "XXL 1.6M", ORANGE),
        ("XXL_1040k", "XXL 1.04M", BLUE),
        ("Gkeyll_B", "Gkeyll", TEAL),
    ]
    for ax, title in zip(
        (a, b, c, d),
        (
            "Warm forecasts  /  16 cases",
            "Outermost six cells  /  16 cases",
            "Same 400 targets  /  four 1 MW runs",
            "Scale electron fluctuations  /  16 cases",
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color=INK, pad=10)
        ax.set_ylabel("Violation rate (%)", fontsize=9)
    for i, (name, label, color) in enumerate(series):
        a.plot(
            column(lead, "us", name),
            column(lead, "Tpar_e", name) * 100,
            lw=1.55,
            color=color,
            label=label,
        )
        b.bar(
            np.arange(30, 36) + (i - 1) * 0.27,
            column(rad, "Tpar_e", name)[30:] * 100,
            width=0.26,
            color=color,
        )
        d.plot(
            column(amp, "factor", name),
            column(amp, "Tpar_e", name) * 100,
            lw=1.8,
            color=color,
            marker="o",
            ms=4,
        )
    a.set(xlim=(0, 202), ylim=(-0.05, 1.8), xlabel="Lead (µs)")
    a.legend(loc="upper left", frameon=False, ncol=3, fontsize=8.6)
    b.set(xlabel="Radial cell (zero-based)", xticks=np.arange(30, 36), ylim=(0, 42))
    b.text(34.56, 37.5, "36.0%", color=ORANGE, ha="center", fontsize=10, weight="bold")
    for i, (key, label, color) in enumerate(
        [
            ("truth_1MW", "Gkeyll", TEAL),
            ("reset_1MW", "Reset every step", INK),
            ("free_1MW", "Free run", ORANGE),
        ]
    ):
        value = 100 * column(lead, "Tpar_e", key).mean()
        c.bar(i, value, color=color, width=0.64)
        c.text(
            i,
            value + 0.045,
            f"{value:.4f}%" if not i else f"{value:.3f}%",
            ha="center",
            color=color,
            fontsize=10,
            weight="bold",
        )
        c.set_xticks([0, 1, 2], ["Gkeyll", "Reset every step", "Free run"])
    c.set_ylim(0, 1.62)
    d.set(
        xlabel="Amplitude multiplier (1 = unmodified)",
        xticks=[0, 0.5, 0.75, 1, 1.25],
        ylim=(-0.05, 1.62),
    )
    d.axvline(1, ls=":", color=GREY, lw=1)
    d.text(0.02, 0.85, "Mean only: 1.07%", fontsize=10, color=ORANGE)
    r = next(v for v in outer if v["group"] == "XXL_1600k" and v["field"] == "M2par_e")
    ratio = 1 + float(r["bias"]) / float(r["mean"])
    fig.text(
        0.055,
        0.023,
        f"Cell 35: mean electron parallel second moment is {ratio:.0%} of Gkeyll. Bottom right: rescale about each binormal mean; no feedback.",
        color=GREY,
        fontsize=10,
    )
    save(fig, dest / "onset.png")


def plot(dest):
    history(dest)
    origin(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT)
    plot(parser.parse_args().dest)
