"""E4b retrospective: compare startup dynamics across matched triangularity signs."""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SIGN = (("Negative δ", "#007f83"), ("Positive δ", "#bd4b13"))
PANELS = (
    ("edge", "ne_rms", "Edge · density fluctuation RMS"),
    ("edge", "ne", "Edge · mean density"),
    ("separatrix", "exb_turb", "Separatrix · turbulent flux"),
)


def ratios():
    """Return [diagnostic, pair, sign, time block]. Average before dividing."""
    with (HERE / "profiles.csv").open() as f:
        shapes = {
            r["run"]: (float(r["kappa"]), float(r["delta"]), float(r["power_MW"]))
            for r in csv.DictReader(f)
            if r["window"] == "age" and r["site"] == "edge" and r["metric"] == "ne"
        }
    pairs = sorted({(k, abs(d), p) for k, d, p in shapes.values()})
    if len(pairs) != 8 or len(set(shapes.values())) != len(shapes) or len(shapes) != 16:
        raise ValueError("Expected eight matched shape pairs")
    # No interpolation or partial bins. Every mean uses ten complete 20 µs blocks.
    values = np.full((2, len(PANELS), len(pairs), 2, 50), np.nan)
    with (HERE / "traces.csv").open() as f:
        for row in csv.DictReader(f):
            if row["model"] not in ("truth", "trained"):
                continue
            k, d, p = shapes[row["run"]]
            pair = pairs.index((k, abs(d), p))
            time = int(row["end_us"])
            if time not in range(20, 1001, 20):
                raise ValueError("Unexpected time bin")
            for j, (site, field, _) in enumerate(PANELS):
                if row["site"] == site:
                    idx = int(row["model"] == "trained"), j, pair, int(d > 0), time // 20 - 1
                    if not np.isnan(values[idx]):
                        raise ValueError("Duplicate trace bin")
                    values[idx] = float(row[field])
    truth, forecast = values.reshape(*values.shape[:-1], 5, 10).mean(axis=-1)
    if not np.isfinite(values).all() or np.any(truth <= 0):
        raise ValueError("Missing trace or nonpositive reference")
    return forecast / truth


def plot(data):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, soft = "#172f47", "#52677a"
    fig, grid = plt.subplots(1, 3, figsize=(14.5, 5.9), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.983, bottom=0.215, top=0.72, wspace=0.1)
    fig.text(
        0.026,
        0.923,
        "Positive triangularity: weaker edge fluctuations precede the loss of transport",
        size=19,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.026,
        0.858,
        "Startup-trained XL from frame zero   /   forecast as a percentage of the same Gkeyll run   /   100% = agreement",
        size=11,
        color=soft,
    )
    handles = [Line2D([], [], color=color, marker="o", lw=2.3, label=label) for label, color in SIGN]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.019, 0.796), ncol=2, frameon=False)
    fig.text(
        0.27,
        0.786,
        "Lines: medians   ·   Each thin segment pairs runs at fixed κ, |δ| and heating power",
        color=soft,
        size=10,
    )
    for ax, block, (_, _, title) in zip(grid, 100 * data, PANELS, strict=True):
        ax.set_title(title, fontsize=11, weight="bold", color=ink, pad=11)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4eaef")
        ax.axhline(100, ls="--", color="#657e90", lw=1.1)
        ax.axhline(0, color="#9eb4c2", lw=0.8)
        ax.tick_params(length=0, pad=7, colors=soft)
        ax.set_yticks(range(0, 201, 50), [f"{v}%" for v in range(0, 201, 50)])
        ax.set_xticks(range(5), ["200", "400", "600", "800", "1000"])
        ax.set_xlim(-0.4, 4.4)
        ax.set_ylim(min(-10, data.min() * 100 - 5), max(210, data.max() * 100 + 5))
        for t in range(5):
            ax.plot([t - 0.12, t + 0.12], block[:, :, t].T, color="#afbdc7", lw=0.95, alpha=0.7)
        for i, (_, color) in enumerate(SIGN):
            x = np.arange(5) + (0.12 if i else -0.12)
            ax.plot(x, block[:, i].T, ".", ms=5, alpha=0.65, color=color)
            ax.plot(x, np.median(block[:, i], axis=0), "o-", ms=6, lw=2.5, color=color)
    fig.text(0.52, 0.092, "Simulation age at end of block (µs)", ha="center", color=ink, size=11)
    fig.text(
        0.026,
        0.028,
        "RMS and flux use snapshot-centered fluctuations. Ratios compare 200 µs block means. Both signs share the same times; points are offset for clarity.",
        color=soft,
        size=10,
    )
    fig.savefig(HERE / "triangularity.png", dpi=160, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


if __name__ == "__main__":
    data = ratios()
    for (_, _, name), x in zip(PANELS, data, strict=True):
        print(name, "median % (negative, positive)", np.round(100 * np.median(x, axis=0), 1))
        print("Pairs with lower positive ratio:", (x[:, 1] < x[:, 0]).sum(axis=0))
    plot(data)
