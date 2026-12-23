"""E9 outward timing and information tests, aggregate tables only."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).parent
INK, SLATE, TEAL, RUST, BLUE = "#142e43", "#536b7d", "#00786d", "#b9491d", "#39669c"


def data(name, **kw):
    with (HERE / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in kw.items())]


def panel(fig, x, y, title, sub):
    ax = fig.add_axes([x, y, 0.39, 0.245])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6ec", lw=0.8)
    ax.tick_params(length=0, pad=6, colors=SLATE, labelsize=10)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.axhline(0, color=SLATE, lw=0.9)
    fig.text(x, y + 0.31, title, size=13, color=INK, weight="bold")
    fig.text(x, y + 0.27, sub, size=10, color=SLATE)
    return ax


def plot():
    fig = plt.figure(figsize=(13, 8.35))
    fig.text(
        0.035,
        0.945,
        "Outer turbulence: separatrix amplitudes help more than flux",
        size=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.9,
        "E9   /   16 Gkeyll validation runs   /   reduction in forecast MSE   /   positive is better",
        size=11,
        color=SLATE,
    )
    for i, (name, model) in enumerate([("ridge", "Ridge"), ("transformer", "Transformer")]):
        ax = panel(
            fig,
            0.082 + i * 0.48,
            0.535,
            ("A" if not i else "B") + "    " + model + "  ·  six fixed leads",
            "Forecast outer ion density (n) or radial velocity (v) RMS",
        )
        for a, b, color, shift, label in [
            ("A", "B", TEAL, -0.17, "Add amplitudes"),
            ("B", "C", RUST, 0.17, "Then add flux"),
        ]:
            lines = data("validation-contrasts", model=name, base=a, added=b)
            vals = [float(r["gain"]) for r in lines]
            ax.bar(np.arange(6) + shift, vals, color=color, width=0.315, label=label)
        ax.set(
            ylim=(-0.039, 0.213),
            yticks=[0, 0.05, 0.1, 0.15, 0.2],
            xticks=np.arange(6),
            xticklabels=[
                f"{'n' if r['field'] == 'ni_rms' else 'v'}{r['cell']}\n+{r['lead_us']} µs"
                for r in lines
            ],
        )
        ax.legend(ncol=2, loc="upper center", frameon=False, fontsize=9.7, labelcolor=INK)
    for i, (key, title) in enumerate(
        [("ni_rms", "C    Ion density RMS"), ("v_rms", "D    Radial velocity RMS")]
    ):
        ax = panel(
            fig,
            0.082 + i * 0.48,
            0.122,
            title,
            "Exploratory ridge scan  ·  add separatrix amplitudes to local history",
        )
        for cell, color in [(16, TEAL), (19, BLUE), (26, RUST)]:
            r = data("sweep", field=key, panel="validation", cell=cell)
            x, y = np.array([(int(q["lead_us"]), float(q["B_vs_A"])) for q in r]).T
            ax.plot(x, y, color=color, label=f"Cell {cell}", lw=2)
            fixed = [q["fixed"] == "True" for q in r]
            ax.scatter(x[fixed], y[fixed], s=55, edgecolor="white", color=color, zorder=3)
        ax.set(
            xticks=[2, 10, 20, 30, 40, 50],
            xlim=(2, 50),
            ylim=(-0.044, 0.22) if not i else (-0.04, 0.095),
        )
        ax.set_xlabel("Forecast lead (µs)", color=SLATE)
        ax.legend(ncol=3, loc="upper right", frameon=False, fontsize=9.5, labelcolor=INK)
    fig.text(
        0.035,
        0.022,
        "Numbers after n and v are radial cell indices. Dots mark the frozen delays. The later peaks at larger radii do not measure a propagation speed.",
        size=10,
        color=SLATE,
    )
    fig.savefig(HERE / "outward.png", dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


if __name__ == "__main__":
    plot()
