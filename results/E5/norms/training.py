"""Plot the common MSE monitors separately from the four distinct optimizer objectives."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .curves import CONTROL, HERE, STYLES, grid


def train_mse(record, ids):
    panel = record["train"]
    rows = panel["by_run"]
    x = np.asarray([r["errors"] for r in rows])
    if (
        len(set(ids)) != 220
        or [r["sid"] for r in rows] != ids
        or panel["origins"] != 3520
        or any(r["origins"] != 16 for r in rows)
        or x.shape != (220, 1, 9)
        or not np.isfinite(x).all()
        or (x < 0).any()
    ):
        raise ValueError("Invalid training monitor")
    mse = float(x.mean())
    np.testing.assert_allclose([panel["mse"], record["curve"]["train_loss"]], mse, rtol=1e-12)
    return mse


def block_mean(path, end):
    """The training log records one global batch mean per update, not a held-out score."""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    steps = np.arange(end - 499, end + 1)
    loss = np.array([float(r["loss"]) for r in rows])
    if (
        end <= 0
        or end % 500
        or int(path.stem) != end
        or not np.array_equal([int(r["step"]) for r in rows], steps)
        or not np.array_equal([int(r["examples"]) for r in rows], steps * 4)
        or not np.isfinite(loss).all()
        or (loss < 0).any()
    ):
        raise ValueError("Invalid 500-update objective block")
    return float(loss.mean())


def export(folders, dest):
    from forecast.e5_panel import training

    roster = [c.sid for c in training()]
    forecasts = grid.read(dest / "forecasts.csv")
    monitors, objectives = [], []
    for name, folder in zip(STYLES, folders, strict=True):
        identity = grid.load(folder / "identity.json")
        cfg = identity["settings"]
        if (
            cfg["run"] != (CONTROL if name == "mse" else name)
            or cfg["train_ids"] != roster
            or cfg["updates"] != 400000
            or cfg["batch"] != 4
            or cfg["seed"] != 17
            or cfg["horizon"] != 1
            or identity["panel"] != "train220"
        ):
            raise ValueError("Wrong fit or roster")
        rows = [r for r in forecasts if r["model"] == name and r["scope"] == "monitor"]
        if not rows or [int(r["step"]) for r in rows] != list(range(0, 10000 * len(rows), 10000)):
            raise ValueError("Nonconsecutive monitors")
        for r in rows:
            step = int(r["step"])
            record = grid.load(folder / f"monitor/{step:06}.json")
            c = record["curve"]
            if (c["scope"], c["step"], c["examples"]) != ("monitor", step, 4 * step):
                raise ValueError("Mismatched monitor checkpoint")
            np.testing.assert_allclose(c["valid_loss"], float(r["reset"]), rtol=1e-12)
            monitors.append(
                {
                    "model": name,
                    "step": step,
                    "targets": 4 * step,
                    "train_reset": train_mse(record, roster),
                }
            )
        for end in range(500, int(rows[-1]["step"]) + 1, 500):
            loss = block_mean(folder / f"updates/{end:06}.csv", end)
            objectives.append({"model": name, "step": end, "targets": 4 * end, "mean_loss": loss})
    grid.write(dest / "training.csv", monitors)
    grid.write(dest / "objectives.csv", objectives)


def trailing(values, window=10):
    """Trailing mean of complete blocks. Never center a window using future updates."""
    x = np.asarray(values, dtype=float)
    if len(x) < window:
        return np.full_like(x, np.nan)
    return np.r_[np.full(window - 1, np.nan), np.convolve(x, np.ones(window) / window, mode="valid")]


def plot(dest, raw=False):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    forecasts = grid.read(dest / "forecasts.csv")
    train = grid.read(dest / "training.csv")
    logs = grid.read(dest / "objectives.csv")
    end = max(int(r["targets"]) for r in train if r["model"] != "mse") // 1000
    tick = next(x for x in (40, 80, 100, 200, 400) if end / x <= 8)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.973, top=0.815, bottom=0.135, hspace=0.35, wspace=0.19)
    ink, soft = "#172f47", "#52677a"
    title = "Optimizer loss during training" if raw else "Training and validation MSE"
    fig.text(0.035, 0.937, "XXL 1.6M  ·  " + title, fontsize=19, weight="bold", color=ink)
    if raw:
        fig.text(
            0.036,
            0.885,
            "Different objectives and scales. Compare trends within each panel, not heights across panels.",
            color=soft,
            fontsize=11,
        )
    else:
        fig.legend(
            handles=[
                Line2D([], [], lw=2.3, color=color, label=label) for label, color in STYLES.values()
            ],
            loc="center left",
            bbox_to_anchor=(0.026, 0.887),
            ncol=4,
            frameon=False,
        )
    panels = [
        ("train_reset", "Training  ·  +2 µs"),
        ("reset", "Validation  ·  +2 µs"),
        ("four", "Validation  ·  four-step mean"),
        ("lead4", "Validation  ·  +8 µs"),
    ]
    for i, ax in enumerate(axes.flat):
        field, label = panels[i]
        if raw:
            key = list(STYLES)[i]
            label = STYLES[key][0]
        ax.set_title(label, loc="left", fontsize=12, weight="bold", color=ink, pad=9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9, colors=soft)
        ax.set_axisbelow(True)
        ax.set_yscale("log")
        ax.grid(axis="y", color="#dfe7ed", lw=0.8)
        for name, (_, color) in STYLES.items():
            if raw and name != key:
                continue
            source = logs if raw else train if i == 0 else forecasts
            rows = [r for r in source if r["model"] == name and 0 < int(r["targets"]) <= end * 1000]
            fixed = [r for r in rows if r.get("scope", "monitor") == "monitor"]
            x = np.array([int(r["targets"]) / 1000 for r in fixed])
            y = np.array([float(r["mean_loss" if raw else field]) for r in fixed])
            if raw:
                ax.plot(x, y, color=color, lw=1, alpha=0.36)
                ax.plot(x, trailing(y), color=color, lw=2.1)
            else:
                ax.plot(x, y, "o-", color=color, lw=1.8, ms=3.5)
                full = [r for r in rows if r.get("scope") == "full"]
                ax.scatter(
                    [int(r["targets"]) / 1000 for r in full],
                    [float(r[field]) for r in full],
                    marker="D",
                    facecolor="none",
                    edgecolor=color,
                    s=60,
                    lw=1.4,
                    zorder=4,
                )
        ax.set_xticks(range(0, end + 1, tick))
        ax.set_xlim(-0.01 * end, end * 1.025)
    if not raw:
        margins = [ax.get_ylim() for ax in axes[0]]
        for ax in axes[0]:
            ax.set_ylim(min(v[0] for v in margins), max(v[1] for v in margins))
    for ax in axes.flat:
        lo, hi = ax.get_ylim()
        ticks = [v * 10.0**power for power in range(-6, 3) for v in (1, 1.5, 2, 3, 4, 5, 7)]
        ticks = [v for v in ticks if lo <= v <= hi]
        ax.yaxis.set_major_locator(FixedLocator(ticks[:: max(1, (len(ticks) + 7) // 8)]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    fig.text(0.52, 0.066, "Sampled training targets (thousands)", ha="center", fontsize=11, color=ink)
    note = (
        "Light: 500-update means. Dark: trailing 5,000 updates. Each update uses four targets. Log scales."
        if raw
        else "Lines: fixed monitors every 40k targets. Diamonds: full validation every 200k. Same standardized MSE throughout. Log scales."
    )
    fig.text(0.036, 0.017, note, color=soft, fontsize=10)
    fig.savefig(
        dest / ("objectives.png" if raw else "training.png"),
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.18,
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs=4, type=Path, metavar=("MSE", "RMSE", "MAE", "RELATIVE"))
    parser.add_argument("--dest", type=Path, default=HERE)
    args = parser.parse_args()
    if args.source:
        export(args.source, args.dest)
    plot(args.dest)
    plot(args.dest, raw=True)
