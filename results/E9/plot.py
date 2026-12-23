"""Build E9 figures from aggregate scorecards only."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).parent
INK, SOFT, TEAL, ORANGE, GRAY = "#162f46", "#50687a", "#007b76", "#c05422", "#9cb0c1"
PAPER = "#e9eff3"


def rows(name, **filters):
    with (HERE / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in filters.items())]


def frame(title, note):
    fig = plt.figure(figsize=(13.5, 8.35))
    fig.text(0.035, 0.945, title, fontsize=20, color=INK, weight="bold")
    fig.text(0.035, 0.90, note, fontsize=11, color=SOFT)
    return fig


def panel(fig, rect, title, note, grid="y"):
    x, y, _, h = rect
    fig.text(x, y + h + 0.056, title, size=13, color=INK, weight="bold")
    fig.text(x, y + h + 0.019, note, size=10, color=SOFT)
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, labelsize=10, colors=SOFT)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color="#dfe6ec", lw=0.8)
    return ax


def save(fig, name, note):
    fig.text(0.035, 0.021, note, fontsize=10, color=SOFT)
    fig.savefig(HERE / (name + ".png"), dpi=156, bbox_inches="tight", pad_inches=0.19)
    plt.close(fig)


def legend(ax, **kwargs):
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK, handlelength=1.6, **kwargs)


def forecast():
    fig = frame(
        "Local fluctuations help predict the next 20 µs of ion transport",
        "Gkeyll   /   turbulent ion particle flux at the separatrix   /   16 validation simulations, 126 overlapping origins each",
    )
    a = panel(
        fig,
        [0.193, 0.51, 0.306, 0.28],
        "A    Added information",
        "MSE reduction at 20 µs   ·   right is better",
        "x",
    )
    pairs = [
        ("A", "D", "Local amplitudes"),
        ("F0", "F", "Four-frame history"),
        ("R0", "R", "Flux history"),
        ("F", "Fall", "All mean profiles"),
        ("R", "Near", "Nearby rings"),
        ("Near", "Both", "Distant rings"),
        ("Stale", "Both", "Current vs stale rings"),
    ]
    y = np.arange(len(pairs))[::-1]
    a.axvline(0, color=GRAY, lw=1)
    for key, label, color, shift, shape in [
        ("ridge", "Ridge", TEAL, 0.13, "o"),
        ("transformer", "Transformer", ORANGE, -0.13, "s"),
    ]:
        table = {
            (q["base"], q["added"]): q
            for q in rows("contrasts", horizon_us=20, target="turbulent", method=key)
        }
        picked = [table[left, right] for left, right, _ in pairs]
        if shift < 0:
            a.hlines(
                y + shift,
                *[np.array([float(r[k]) for r in picked]) for k in ("seed_min", "seed_max")],
                color=color,
                lw=1.8,
                zorder=2,
            )
        a.scatter(
            [float(r["all"]) for r in picked],
            y + shift,
            c=color,
            s=38,
            marker=shape,
            label=label,
            zorder=3,
        )
    a.set(
        yticks=y, yticklabels=[label for _, _, label in pairs], xlim=(-0.14, 0.14), ylim=(-0.5, 6.6)
    )
    a.set_xticks(np.arange(-0.1, 0.11, 0.05))
    a.xaxis.set_major_formatter(PercentFormatter(1, 0))
    legend(a, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.089))
    a = panel(
        fig,
        [0.625, 0.51, 0.33, 0.28],
        "B    Which readings need to be current?",
        "Ridge D   ·   current vs 80 µs old, no refit   ·   wins / 16",
        "x",
    )
    tab = {r["delayed"]: r for r in rows("stale", horizon_us=20)}
    names = ["all_amplitudes", "electric", "profiles_and_gradients", "densities", "temperatures"]
    y = np.arange(5)[::-1]
    v = [float(tab[k]["all"]) for k in names]
    a.barh(y, v, height=0.54, color=[TEAL, TEAL, GRAY, GRAY, GRAY])
    for p, u, name in zip(y, v, names, strict=True):
        a.text(
            u + 0.004,
            p,
            f"{u:.1%}   ·   {tab[name]['wins']}/16",
            va="center",
            color=INK,
            fontsize=10,
        )
    a.set_yticks(y, ["All six RMS", "φ and radial v", "Means + slopes", "Density RMS", "Temp. RMS"])
    a.set(xlim=(0, 0.212), xticks=[0, 0.05, 0.1, 0.15])
    a.xaxis.set_major_formatter(PercentFormatter(1, 0))
    a = panel(
        fig,
        [0.083, 0.137, 0.405, 0.223],
        "C    Local gains fade by 50 µs",
        "MSE reduction vs means + gradients alone   ·   D vs A",
    )
    a.axhline(0, color=GRAY, lw=1)
    for method, label, color, off in [
        ("ridge", "Ridge", TEAL, -0.17),
        ("transformer", "Transformer", ORANGE, 0.17),
    ]:
        d = rows("contrasts", target="turbulent", base="A", added="D", method=method)
        vals = [float(r["all"]) for r in d]
        bars = a.bar(np.arange(3) + off, vals, width=0.315, label=label, color=color)
        a.bar_label(bars, labels=[f"{v:.1%}" for v in vals], padding=3, fontsize=10, color=INK)
    a.set(
        ylim=(-0.029, 0.146),
        yticks=[0, 0.04, 0.08, 0.12],
        xticks=range(3),
        xticklabels=["10 µs", "20 µs", "50 µs"],
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    legend(a, loc="upper right")
    a = panel(
        fig,
        [0.57, 0.137, 0.39, 0.223],
        "D    The strongest velocity signal is just inside",
        "Current radial velocity RMS vs next 20 µs of flux   ·   mean r",
    )
    a.axvline(12, c=SOFT, ls=":", lw=1.2)
    a.axhline(0, color=GRAY, lw=1)
    for group, color, label in [
        ("pilot", GRAY, "Pilot (8)"),
        ("validation", TEAL, "Validation (16)"),
    ]:
        data = rows("lags", field="v_rms", panel=group, horizon_us=20, lag_us=0)
        x, y = np.array([(int(r["cell"]), float(r["r_mean"])) for r in data]).T
        a.plot(x, y, color=color, lw=2, label=label)
        a.scatter(10, y[9], c=color, s=35, zorder=4)
    a.set(
        xticks=[1, 5, 10, 12, 16, 20, 26, 30, 34],
        xlim=(1, 34),
        yticks=[-0.1, 0, 0.1, 0.2, 0.3, 0.4],
    )
    a.set_xlabel("Radial cell   ·   separatrix at 12", color=SOFT)
    legend(a, loc="upper right")
    save(
        fig,
        "prediction",
        "A: each comparison uses its own baseline. Lines span three transformer seeds. B: grouped delays break input correlations; effects do not add.",
    )


def direction():
    fig = frame(
        "Outer fluctuations tend to follow separatrix transport",
        "Gkeyll   /   mean within-run correlation with instantaneous turbulent ion flux at cell 12   /   16 validation simulations",
    )
    norm = Normalize(vmin=-0.2, vmax=0.65)
    # Place the neutral swatch at zero; reserve more colors for the central peak.
    cmap = LinearSegmentedColormap.from_list(
        "timing",
        [
            (0, "#c45829"),
            (norm(0.0), "#fbf9f4"),
            (0.48, "#5abab2"),
            (0.7, "#006662"),
            (1, "#10304c"),
        ],
    )
    selected = rows("direction", panel="validation")
    for x, k, title in [
        (0.075, "v_rms", "A    Radial E×B velocity RMS"),
        (0.536, "ni_rms", "B    Ion density RMS"),
    ]:
        a = panel(
            fig,
            [x, 0.525, 0.38, 0.27],
            title,
            "Left: ring leads flux     /     Right: ring follows flux",
            None,
        )
        d = rows("delays", panel="validation", field=k)
        grid = np.array([float(r["mean_r"]) for r in d]).reshape(34, 49)
        im = a.imshow(
            grid,
            origin="lower",
            extent=(-49, 49, 0.5, 34.5),
            aspect="auto",
            norm=norm,
            cmap=cmap,
            interpolation="nearest",
        )
        a.axvline(0, ls=":", color=INK, lw=1)
        a.axhline(12, ls="--", color=INK, lw=0.9)
        picks = [r for r in selected if r["field"] == k]
        a.scatter(
            [int(r["delay_us"]) for r in picks],
            [int(r["cell"]) for r in picks],
            s=56,
            edgecolors=INK,
            lw=1.5,
            facecolors="none",
        )
        a.set(xticks=[-48, -32, -16, 0, 16, 32, 48], yticks=[1, 6, 12, 16, 19, 26, 34])
        a.set_ylabel("Radial cell", color=SOFT)
        a.set_xlabel("Ring time minus flux time (µs)", color=SOFT)
    c = fig.colorbar(
        im, cax=fig.add_axes([0.929, 0.525, 0.012, 0.27]), ticks=[-0.2, 0, 0.2, 0.4, 0.6]
    )
    c.outline.set_visible(False)
    c.ax.tick_params(colors=SOFT, length=0, labelsize=9)
    a = panel(
        fig,
        [0.14, 0.12, 0.324, 0.225],
        "C    Test the delays chosen on the pilots",
        "Mean r at each circled delay vs its time reversal",
        "x",
    )
    y = np.arange(len(selected))[::-1]
    x, z = ([float(r[key]) for r in selected] for key in ("forward", "reverse"))
    a.hlines(y, x, z, lw=1.6, color=GRAY)
    a.scatter(z, y, color=ORANGE, marker="s", label="Reversed", s=32, zorder=3)
    a.scatter(x, y, color=TEAL, label="Pilot delay", s=40, zorder=3)
    for i, r in zip(y, selected, strict=True):
        a.text(0.21, i, r["wins"] + "/16", color=INK, fontsize=9, va="center")
    a.set_yticks(
        y,
        [
            f"{'v' if r['field'] == 'v_rms' else 'nᵢ'}  {r['cell']}   /   {int(r['delay_us']):+} µs"
            for r in selected
        ],
    )
    a.set(xlim=(-0.005, 0.255), xticks=[0, 0.05, 0.1, 0.15, 0.2], ylim=(-0.55, 6.55))
    legend(a, ncol=2, loc="upper center", bbox_to_anchor=(0.48, -0.10))
    a = panel(
        fig,
        [0.565, 0.12, 0.39, 0.225],
        "D    Does FAFT reproduce the order?",
        "Mean r across the six outer checks   ·   final 200 µs only",
    )
    a.axhline(0, color=GRAY, lw=1)
    tab = rows("warm-direction", field="six_outer")
    for i, (tag, label) in enumerate([("Gkeyll", "Gkeyll"), ("faft-zero-xl-400k", "FAFT")]):
        for j, t in enumerate(["False", "True"]):
            q = next(r for r in tab if r["series"] == tag and r["detrend"] == t)
            pos = i + 2.35 * j
            vals = np.array([float(q[k]) for k in ("forward", "reverse")])
            a.bar(pos + np.array([-0.165, 0.165]), vals, width=0.3, color=[TEAL, ORANGE])
            a.text(
                pos - 0.165, vals[0] + 0.007, q["wins"] + "/16", fontsize=9, ha="center", color=INK
            )
    a.set(
        xticks=[0, 1, 2.35, 3.35],
        xticklabels=["Gkeyll", "FAFT", "Gkeyll\ndetrended", "FAFT\ndetrended"],
        ylim=(-0.055, 0.15),
        yticks=[-0.05, 0, 0.05, 0.1, 0.15],
    )
    save(
        fig,
        "timing",
        "Counts: runs with stronger correlation at the pilot delay. D compares each trajectory with itself, not individual events across trajectories. No causal inference.",
    )


def network():
    d = json.loads((HERE / "faft.json").read_bytes())
    fig = frame(
        "FAFT draws on a wider region over ten steps",
        "Original FAFT XL 400k   /   turbulent ion flux at cell 12   /   one observed warm start in each of 16 validation runs",
    )
    a = panel(
        fig,
        [0.079, 0.535, 0.404, 0.255],
        "A    Sensitivity to the observed state",
        "Share of squared gradient in standardized inputs by radius",
    )
    a.axvspan(9.5, 14.5, color=PAPER)
    for key, c, lab in [("2", TEAL, "Next 2 µs"), ("20", ORANGE, "Next 20 µs")]:
        a.plot(d[key]["all_energy"]["cell"], lw=2.3, color=c, label=lab)
    a.set(xticks=[0, 6, 10, 12, 14, 18, 24, 30, 35], xlim=(0, 35), yticks=[0, 0.1, 0.2, 0.3])
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set_xlabel("Radial cell   ·   shaded: cells 10–14", color=SOFT)
    legend(a, loc="upper right")
    a = panel(
        fig,
        [0.565, 0.535, 0.398, 0.255],
        "B    Is cell 10 special in the network?",
        "20 µs response to potential scaling   ·   RMS derivative",
    )
    x = np.arange(36)
    lo, hi = d["20"]["phase_control_rms_range"]
    a.fill_between(x, lo, hi, color="#cddbe3", label="16 phase controls (range)")
    y = d["20"]["phi_newest_rms"]
    a.plot(x, y, lw=2.2, color=TEAL, label="Observed pattern")
    a.scatter(10, y[10], s=55, facecolor=ORANGE, edgecolor="white", zorder=4)
    a.set(xticks=[0, 6, 10, 12, 14, 18, 24, 30, 35], xlim=(0, 35), ylim=(0, 3.8))
    a.set_xlabel("Radial cell   ·   orange: cell 10", color=SOFT)
    legend(a, loc="upper right")
    a = panel(
        fig,
        [0.079, 0.132, 0.404, 0.237],
        "C    The same two E10 gates rank first",
        "Gate at first step only   ·   fraction of squared sensitivity",
    )
    for shift, key, c in [(-0.165, "2", TEAL), (0.165, "20", ORANGE)]:
        values = [d[key][v]["fraction"] for v in ("first_DC", "head_2_9")]
        group = a.bar(
            np.arange(2) + shift, values, width=0.31, color=c, label="Next " + key + " µs"
        )
        a.bar_label(group, labels=[f"{v:.1%}" for v in values], color=INK, fontsize=10, padding=3)
    a.set(
        xticks=[0, 1],
        xticklabels=["Block 1, DC\n42 Fourier gates", "Block 2, head 9\n102 temporal gates"],
        ylim=(0, 1),
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    legend(a, loc="upper right")
    a = panel(
        fig,
        [0.565, 0.132, 0.398, 0.237],
        "D    XL leads at 10 µs but falls behind by 50 µs",
        "RMSE at the E3 warm origin   ·   10²⁰ m⁻² s⁻¹",
    )
    for offset, method, view, label, c in [
        (-0.27, "baseline", "mean", "Pilot mean", GRAY),
        (0, "ridge", "D", "Local ridge", ORANGE),
        (0.27, "E3", "faft-zero-xl-400k", "FAFT", TEAL),
    ]:
        values = [float(q["rmse"]) for q in rows("warm", method=method, view=view)]
        a.bar(np.arange(3) + offset, values, width=0.248, color=c, label=label)
    a.set(
        xticks=range(3),
        xticklabels=["10 µs", "20 µs", "50 µs"],
        ylim=(0, 5.75),
        yticks=[0, 1, 2, 3, 4, 5],
    )
    legend(a, ncol=3, loc="upper center", columnspacing=1.3)
    save(
        fig,
        "faft",
        "Sensitivity is not forecast skill. B scales only the newest input. D compares unequal training budgets at one origin per run, not the full rolling panel.",
    )


if __name__ == "__main__":
    forecast()
    direction()
    network()
