"""Render aggregate k11 diagnostics. No private inputs or numerical evolution."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK = "#173246"
MUTED = "#48606c"
GRID = "#d9e3e7"
BLUE = "#2c64a5"
TEAL = "#006f62"
GOLD = "#ac6504"
RED = "#b54037"


def data(folder, name, **filters):
    with (folder / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items())]


def page(title, subtitle):
    fig = plt.figure(figsize=(12, 6.1))
    fig.text(0.05, 0.905, title, size=18, weight="bold")
    fig.text(0.05, 0.842, subtitle, size=11, color=MUTED)
    return fig


def axis(fig, box, title, direction="x"):
    ax = fig.add_axes(box)
    ax.set_title(title, loc="left", pad=29 if direction == "y" or box[2] > 0.3 else 16, size=12)
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color=GRID, linewidth=0.9)
    ax.tick_params(length=0, pad=6)
    return ax


def finish(fig, out, key, note):
    fig.text(0.05, 0.04, note, size=9.6, color=MUTED)
    fig.savefig(out / (key + ".png"), dpi=165, facecolor="white")
    plt.close(fig)


def radial(folder, out):
    fig = page(
        "The fluid loses the k11 peak at the first radial interface",
        "Electron density at 10 µs. The shaded region contains the two values at the same face, one from each cell.",
    )
    for i, parity in enumerate(("even", "odd")):
        ax = axis(
            fig,
            [0.085 + i * 0.475, 0.235, 0.385, 0.43],
            ["Binormal mean within each cell", "Binormal slope within each cell"][i],
            "y",
        )
        ax.axvspan(0.5, 2.5, color="#edf4f7")
        x = range(4)
        for scheme, off, c, label in [
            ("kinetic", -0.18, TEAL, "Gkeyll"),
            ("N", 0.18, BLUE, "Fluid N"),
        ]:
            which = {
                "frame": "5",
                "scheme": scheme,
                "sub": "0" if scheme == "kinetic" else "2000",
                "parity": parity,
            }
            rows = data(folder, "faces", **which)
            lookup = {r["trace"]: float(r["rms"]) * 1000 for r in rows}
            y = [lookup[k] for k in ("x0_left", "x0_right", "x1_left", "x1_right")]
            bars = ax.bar([j + off for j in x], y, 0.32, color=c)
            ax.bar_label(bars, fmt="%.2f", padding=3, size=9, color=c)
            (r,) = data(folder, "radial", **which)
            ax.text(
                0.02 if off < 0 else 0.54,
                1.035,
                label + f"   {float(r['facing_fraction']):.1%}",
                color=c,
                weight="bold",
                transform=ax.transAxes,
            )
        ax.set_ylim(0, 5.75)
        ax.set_yticks(range(6))
        ax.set_xticks(x, ["x0\nleft", "x0\nright", "x1\nleft", "x1\nright"])
        if not i:
            ax.set_ylabel("RMS amplitude  ·  10⁻³ n₀")
    finish(
        fig,
        out,
        "radial",
        "Percentages: share of the four squared trace norms at x0 right and x1 left. These are polynomial evaluations, not face fluxes.",
    )


def panel(folder, out):
    fig = page(
        "Weakening mean drift moves the slopes most, but away from Gkeyll",
        "Each change reduces one term in the slope equation by 10%. One NT case, 8 → 10 µs, 2,000 steps. Gkeyll gain: 147.9×.",
    )
    labels = [
        "N   Original",
        "A   Mean y drift",
        "V   Streaming",
        "I    First face",
        "O   Second face",
        "D   Fluctuating y drift",
        "X   Radial penalty",
        "Y   Binormal penalty",
        "Z   Parallel penalty",
    ]
    rows = {r["scheme"]: r for r in data(folder, "scores", sub="2000")}
    order = [s[0] for s in labels]
    for i, (name, key, lo, hi) in enumerate(
        [
            ("Slope movement", "slope_move_vs_N", 0, 0.256),
            ("Slope error", "slope_rel", 0.645, 0.85),
            ("Whole k11 gain", "mean_gain", 50, 164),
        ]
    ):
        ax = axis(fig, [0.195 + 0.27 * i, 0.17, 0.225, 0.535], name)
        ax.set_yticks(range(9), labels if i == 0 else [""] * 9)
        ax.set_ylim(8.55, -0.55)
        ax.set_xlim(lo, hi)
        vals = [float(rows[k][key]) for k in order]
        if i == 0:
            ax.axvline(0.1, ls="--", color=MUTED, lw=1.2)
            ax.set_xticks([0, 0.1, 0.2])
            ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        if i == 1:
            ax.axvspan(lo, vals[0] * 0.9, color="#daf0e9")
            ax.axvline(vals[0], color=MUTED, lw=1)
            ax.set_xticks([0.65, 0.70, 0.75, 0.80])
            ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        if i == 2:
            native = float(rows["N"]["mean_kinetic_gain"])
            ax.axvspan(lo, native / 2, color="#fbe5e1")
            ax.axvline(native, ls="--", color=TEAL)
            ax.set_xticks([50, 75, 100, 125, 150])
        for j, (k, val) in enumerate(zip(order, vals, strict=True)):
            c = {"A": RED, "V": TEAL, "N": INK}.get(k, BLUE)
            ax.plot([vals[0], val], [j, j], lw=2, color=c)
            ax.scatter(val, j, s=42, color=c, zorder=3, clip_on=False)
            label = (f"{val:.1%}" if i == 0 else f"{val:.2%}") if i != 2 else f"{val:.1f}×"
            if k == "D" and i == 0:
                label = "<0.001%"
            ax.annotate(
                label,
                (max(val, vals[0]), j),
                xytext=(7, -3.3),
                textcoords="offset points",
                color=c,
                size=9,
            )
    finish(
        fig,
        out,
        "panel",
        "Left: distance from N / kinetic slope norm; dashed line = material response. Center: green meets the error target. Right: red misses growth.",
    )


def rates(folder, out):
    fig = page(
        "The two slope errors respond to different density coefficients",
        "Static diagnostic at 10 µs. Replace selected k11 coefficients in the fluid mean-drift operator. No time evolution.",
    )
    labels = ["None", "Cell mean only", "Radial (x) only", "All y-even", "All y-odd", "All density"]
    order = ["none", "constant", "x", "even", "odd", "all"]
    for i, (part, title) in enumerate(
        [("common_y", "Common y rate error"), ("opposite_xy", "Opposite xy rate error")]
    ):
        ax = axis(fig, [0.17 + 0.433 * i, 0.175, 0.332, 0.505], title)
        ax.set_yticks(range(6), labels if not i else [""] * 6)
        ax.set_ylim(5.5, -0.5)
        ax.set_xlim(0, 1.24)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        for key, off, c, label in [
            ("model", -0.16, BLUE, "Fluid velocity"),
            ("native", 0.16, TEAL, "Gkeyll velocity"),
        ]:
            values = {
                r["replace"]: float(r["rel"])
                for r in data(folder, "replacements", sub="2000", velocity=key, part=part)
            }
            bars = ax.barh(
                [j + off for j in range(6)], [values[k] for k in order], height=0.25, color=c
            )
            ax.bar_label(
                bars, labels=[f"{values[k]:.1%}" for k in order], padding=4, size=9, color=c
            )
            ax.text(
                0.01 if off < 0 else 0.48,
                1.036,
                label,
                color=c,
                weight="bold",
                transform=ax.transAxes,
            )
    finish(
        fig,
        out,
        "rates",
        "Relative complex error vs the same stencil on Gkeyll fields. Common = sum across x0 and x1; opposite = difference. Both use 1/√2 scaling.",
    )


def mapping(folder, out):
    fig = page(
        "The field-line connection: projection and interpolation differ",
        "Reconstruct the lower potential trace at 10 µs. Same upper Gkeyll trace (left) or fluid solve of Gkeyll charge (right).",
    )
    for i, (base, title) in enumerate(
        [("packet", "Measured upper trace"), ("charge", "Reconstructed upper trace")]
    ):
        ax = axis(fig, [0.21 + i * 0.396, 0.225, 0.337, 0.445], title)
        rows = {r["mapping"]: r for r in data(folder, "mapping", source=base, frame="5")}
        ax.set_yticks(
            [0, 1, 2],
            ["C    Cell shifts", "N    Shared nodes", "P    DG projection"] if not i else [""] * 3,
        )
        ax.set_ylim(2.5, -0.5)
        ax.set_xlim(0, 1.4)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0, 1.25])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        for key, off, c, label in [
            ("lower_k11_rel", -0.16, BLUE, "Potential error"),
            ("drive_rel", 0.16, GOLD, "D rate error"),
        ]:
            ys = [float(rows[k][key]) for k in "CNP"]
            bars = ax.barh([j + off for j in range(3)], ys, height=0.26, color=c)
            ax.bar_label(
                bars,
                labels=[f"{v:.1%}" if v > 0.001 else "<0.00001%" for v in ys],
                padding=4,
                color=c,
                size=9.3,
            )
            ax.text(
                0.01 if off < 0 else 0.52,
                1.04,
                label,
                color=c,
                weight="bold",
                transform=ax.transAxes,
            )
        ax.set_xlabel("Relative k11 error", labelpad=10)
    finish(
        fig,
        out,
        "connection",
        "D = fluctuating binormal drift on mean density, measured with the fluid stencil. Static comparison only. No run used the projected map.",
    )


def render(folder, out):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            **{"axes.spines." + side: False for side in ["top", "right", "bottom", "left"]},
        }
    )
    out.mkdir(exist_ok=True, parents=True)
    for f in (radial, panel, rates, mapping):
        f(folder, out)


if __name__ == "__main__":
    import sys

    render(*map(Path, sys.argv[1:]))
