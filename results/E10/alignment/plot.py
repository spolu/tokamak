"""Draw from published run aggregates and sensitivity summaries only."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).parent
TEAL, BLUE, RUST, INK, GRAY = "#007b73", "#2e6396", "#ba4d21", "#162f46", "#50687a"


def rows(name, **kw):
    with (HERE / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in kw.items())]


def values(table, key):
    return np.array([float(r[key]) for r in table])


def frame(title, note):
    fig = plt.figure(figsize=(13.5, 8.35))
    fig.text(0.035, 0.945, title, fontsize=19, weight="bold", color=INK)
    fig.text(0.035, 0.9, note, fontsize=11, color=GRAY)
    return fig


def panel(fig, index, title, sub, grid="y"):
    x, y = [0.085, 0.572][index % 2], [0.54, 0.133][index // 2]
    fig.text(x, y + 0.31, title, size=13, weight="bold", color=INK)
    fig.text(x, y + 0.27, sub, fontsize=10, color=GRAY)
    ax = fig.add_axes([x, y, 0.388, 0.246])
    ax.spines[:].set_visible(False)
    ax.tick_params(pad=6, colors=GRAY, labelsize=10, length=0)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color="#dfe6ec", lw=0.8)
    ax.axhline(0, color="#879baa", lw=0.9)
    return ax


def legend(ax, **kw):
    ax.legend(
        frameon=False, fontsize=9.7, handlelength=1.5, columnspacing=1.5, labelcolor=INK, **kw
    )


def save(fig, name, note):
    fig.text(0.035, 0.022, note, color=GRAY, fontsize=10)
    fig.savefig(HERE / (name + ".png"), dpi=156, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def shape():
    fig = frame(
        "Two low modes account for most of the mean triangularity difference",
        "Gkeyll   /   separatrix turbulent ion flux G   /   24 matched pairs, six geometry groups, four powers per group",
    )
    full = rows("bands", period="full")
    groups = sorted({(r["kappa"], r["abs_delta"]) for r in full})
    x = np.arange(len(groups))
    labels = [k + " / " + d for k, d in groups]
    a = panel(
        fig,
        0,
        "A    Positive minus negative triangularity",
        "All modes   ·   ΔG (10²⁰ m⁻² s⁻¹)   ·   final 400 µs",
    )
    for i, (mw, col, marker) in enumerate(
        [(0.1, TEAL, "o"), (0.5, BLUE, "s"), (1, RUST, "D"), (5, INK, "^")]
    ):
        data = [
            next(
                float(r["G"])
                for r in full
                if (r["kappa"], r["abs_delta"]) == group and float(r["MW"]) == mw
            )
            for group in groups
        ]
        a.scatter(x + (i - 1.5) * 0.167, data, c=col, s=41, marker=marker, label=f"{mw:g} MW")
    a.set(xticks=x, xticklabels=labels, ylim=(-5.9, 1.25))
    a.set_xlabel("Group: elongation κ / |δ|", color=GRAY)
    legend(a, ncol=4, loc="upper center")
    a = panel(
        fig,
        1,
        "B    Where the difference comes from",
        "Group mean ΔG (10²⁰ m⁻² s⁻¹)   ·   same pairs as A",
    )
    for off, name, key, color in [
        (-0.175, "Modes 1–2", "low_G", TEAL),
        (0.175, "Remaining modes", "rest_G", RUST),
    ]:
        v = [
            np.mean([float(r[key]) for r in full if (r["kappa"], r["abs_delta"]) == g])
            for g in groups
        ]
        a.bar(x + off, v, width=0.32, label=name, color=color)
    a.set(xticks=x, xticklabels=labels, ylim=(-2.3, 1.16))
    a.set_xlabel("Group: elongation κ / |δ|", color=GRAY)
    legend(a, ncol=2, loc="upper center")
    a = panel(
        fig,
        2,
        "C    Does timing change the comparison?",
        "Mean ΔG   ·   number of pairs with lower G at positive δ",
    )
    for i, (title, group) in enumerate(
        [
            ("Final 400 µs", full),
            ("First half", rows("bands", period="first")),
            ("Last half", rows("bands", period="last")),
            ("Matched age", rows("matched-age", period="overlap")),
        ]
    ):
        g = values(group, "G")
        a.bar(i, g.mean(), color=BLUE, width=0.55)
        a.text(
            i, g.mean() - 0.08, f"{sum(g < 0)}/24", ha="center", va="top", color=INK, fontsize=10
        )
    a.set(
        xticks=range(4),
        xticklabels=["Final 400 µs", "First half", "Last half", "Matched age"],
        ylim=(-2.02, 0.08),
    )
    a.set_ylabel("10²⁰ m⁻² s⁻¹", color=GRAY)
    a = panel(
        fig,
        3,
        "D    Fast changes favor different modes",
        "Share of within-run variation in alignment ρ   ·   48 runs",
    )
    for i, (name, col) in enumerate(
        [("low", TEAL), ("mid", BLUE), ("high", RUST), ("ends", "#8da4b6")]
    ):
        v = values(rows("accounting"), name + "_share")
        a.scatter(i + np.linspace(-0.19, 0.19, len(v)), np.sort(v), s=13, color=col, alpha=0.55)
        a.hlines(v.mean(), i - 0.28, i + 0.28, color=INK, lw=2.2)
        a.text(i, 0.86, f"{v.mean():z.1%}", ha="center", color=INK, weight="bold")
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set(
        xticks=range(4),
        xticklabels=["1–2", "3–5", "6–11", "0 and 12"],
        ylim=(-0.06, 1.0),
        yticks=[0, 0.2, 0.4, 0.6, 0.8],
    )
    a.set_xlabel("Weighted binormal modes   ·   lines show means", color=GRAY)
    save(
        fig,
        "shaping",
        "Modes 1–2: ΔG = −1.371 vs −1.413 total. The 97% ratio is between signed means, not explained variance. D measures a separate within-run quantity.",
    )


def response():
    fig = frame(
        "Relative phase helps one step ahead, not over the next 20 µs",
        "Ion density–velocity correlation ρ   /   16 validation simulations   /   separate Gkeyll forecasts and frozen FAFT probes",
    )
    a = panel(
        fig,
        0,
        "A    Add density–potential cross-spectra",
        "MSE reduction for future ρ vs amplitudes, history and band powers",
    )
    for i, (method, label, color) in enumerate(
        [("ridge", "Ridge", TEAL), ("transformer", "Transformer", RUST)]
    ):
        q = rows(
            "validation-contrasts", target="rho", method=method, base="Spectra", added="Voltage"
        )
        v = values(q, "gain")
        b = a.bar(np.arange(4) + (i - 0.5) * 0.37, v, width=0.34, color=color, label=label)
        a.bar_label(
            b,
            labels=[f"{z:+.1%}" if abs(z) >= 0.0005 else "≈0%" for z in v],
            padding=3,
            fontsize=9,
            color=INK,
        )
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set(xticks=range(4), xticklabels=["2 µs", "10 µs", "20 µs", "50 µs"], ylim=(-0.045, 0.056))
    legend(a, ncol=2, loc="upper right")
    a = panel(
        fig,
        1,
        "B    Only past information is available",
        "Within-run skill of the alignment forecast   ·   Voltage view",
    )
    for method, label, color in [("ridge", "Ridge", TEAL), ("transformer", "Transformer", RUST)]:
        table = rows(
            "validation-scores", target="rho", path="direct", method=method, view="Voltage"
        )
        a.plot(
            values(table, "lead_us"),
            values(table, "within"),
            lw=2,
            marker="o",
            ms=6,
            color=color,
            label=label,
        )
    a.set(
        xticks=[2, 10, 20, 30, 40, 50], xlabel="Future averaging interval (µs)", ylim=(-0.11, 0.22)
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    legend(a, ncol=2, loc="upper right")
    atlas = json.loads((HERE / "atlas.json").read_bytes())["validation"]
    a = panel(
        fig,
        2,
        "C    Disabling one temporal head at a time",
        "Change in FAFT alignment RMSE at +2 µs   ·   64 histories",
    )
    v = np.array(atlas["edits"]["rmse"])[:17, 0] / atlas["rmse"][0] - 1
    heads = np.arange(1, 18)
    a.bar(heads, v, color=np.where(heads == 9, RUST, BLUE), width=0.72)
    a.text(9, v[8] + 0.005, f"{v[8]:+.1%}", ha="center", color=RUST, weight="bold")
    a.set(xticks=[1, 3, 5, 7, 9, 11, 13, 15, 17], xlabel="Head in block 2", ylim=(-0.018, 0.105))
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a = panel(
        fig,
        3,
        "D    Rotate one input mode at a time",
        "RMS response of predicted ρ per radian   ·   newest frame, cell 12",
    )
    for name, color, label in [
        ("potential", TEAL, "Potential"),
        ("moments", BLUE, "Moments"),
        ("common", RUST, "Both"),
    ]:
        a.plot(
            range(1, 12),
            atlas[name]["phase_rms_by_k"],
            lw=2,
            marker="o",
            ms=4,
            color=color,
            label=label,
        )
    a.set(xticks=range(1, 12), xlabel="Physical binormal Fourier index", ylim=(-0.004, 0.116))
    legend(a, ncol=3, loc="upper right")
    save(
        fig,
        "prediction",
        "A–B: small readouts trained on eight pilots, 126 origins per validation run. C–D: original XL 400k, four origins per run. Model edits are not plasma interventions.",
    )


if __name__ == "__main__":
    shape()
    response()
