"""One observation per simulation, not per origin or cell."""

import numpy as np

from results.E4.kinetic.compare import LABELS, PAIRS


def heat(ax, cases, values, names, title, *, flux=False, labels=True):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    colors = ("#6951a2", "#faf9f2", "#d26b25") if flux else ("#127f78", "#faf9f2", "#d26b25")
    cmap = LinearSegmentedColormap.from_list("paired", colors)
    cmap.set_bad("#d9dce2")
    norm = TwoSlopeNorm(1, 0, 3) if flux else TwoSlopeNorm(0, -5, 5)
    ax.imshow(values, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    for (i, j), v in np.ndenumerate(values):
        text = f"{v:.2f}" if flux else f"{v:+.2f}"
        if flux and text == "-0.00":
            text = "≈0"
        if not np.isfinite(v):
            text = "—"
        shade = "white" if np.isfinite(v) and norm(v) < 0.18 else "#192634"
        ax.text(j, i, text, fontsize=9, color=shade, va="center", ha="center")
    ax.set_xticks(range(len(names)), names)
    ax.xaxis.tick_top()
    ax.set_yticks(
        range(len(cases)),
        [f"{c.kappa}    {c.delta:+.2f}    {c.power:3g}" for c in cases] if labels else [],
        fontfamily="monospace",
    )
    ax.tick_params(length=0, labelsize=9, pad=6)
    ax.spines[:].set_visible(False)
    for y in (3.5, 7.5, 11.5):
        ax.axhline(y, color="#364450", lw=1.6 if y == 7.5 else 0.6)
    if labels:
        ax.text(
            -0.02,
            1.018,
            " κ       δ      MW",
            transform=ax.transAxes,
            ha="right",
            fontsize=9,
            family="monospace",
        )
    ax.set_title(title, fontsize=11, loc="left", weight="bold", pad=12)


def plot(dest, rows, flux, cases):
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 6.5))
    fig.subplots_adjust(left=0.16, right=0.975, top=0.785, bottom=0.15, wspace=0.30)
    fig.text(
        0.025,
        0.92,
        "The kinetic advantage fades after the first prediction",
        fontsize=17,
        weight="bold",
    )
    index = {(r["run"], r["panel"]): r for r in rows}
    reset = np.array(
        [[100 * (r[a] / r[b] - 1) for a, b in PAIRS] for r in (index[c.sid, "reset"] for c in cases)]
    )
    heat(left, cases, reset, [f"{a} vs {b}" for a, b in PAIRS], "Reset MSE change by simulation (%)")
    right.axhline(0, color="#44505c", lw=1)
    right.axvspan(2, 3, color="#f2f2ef")

    def means(name):
        return np.array([np.mean([index[c.sid, f"lead{j}"][name] for c in cases]) for j in range(1, 5)])

    for (a, b), color, marker in zip(
        PAIRS, ("#7051b8", "#c74c0d", "#324a60", "#138266"), "o^sD", strict=True
    ):
        right.plot(
            [2, 4, 6, 8],
            100 * (means(a) / means(b) - 1),
            color=color,
            marker=marker,
            lw=2,
            label=f"{a} vs {b}",
        )
    right.set_title(
        "MSE change by lead (%) · all 16 simulations", fontsize=11, weight="bold", loc="left", pad=16
    )
    right.set_xticks([2, 4, 6, 8], ["+2 µs", "+4 µs", "+6 µs", "+8 µs"])
    right.set_yticks(np.arange(-3, 2.1, 1))
    right.set_xlim(1.8, 8.25)
    right.set_ylim(-3, 2)
    right.tick_params(length=0, pad=6)
    right.grid(axis="y", alpha=0.22)
    right.spines[:].set_visible(False)
    right.legend(loc="lower right", fontsize=9, ncol=2, frameon=False)
    fig.text(
        0.025,
        0.065,
        "Negative favors the first arm. Left: 2,424 reset origins. Right: ratio of run means on 2,411 four-step origins.",
        fontsize=10,
    )
    fig.text(
        0.025,
        0.026,
        "N: history only   ·   M: third moments   ·   K: kinetic snapshot   ·   MK: both   ·   Same frozen XL from +4 µs onward.",
        fontsize=10,
    )
    fig.savefig(dest / "effect.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 6.5))
    fig.subplots_adjust(left=0.16, right=0.98, top=0.785, bottom=0.15, wspace=0.14)
    fig.text(
        0.025, 0.92, "Cold forecasts lose or overshoot the separatrix flux", fontsize=17, weight="bold"
    )
    ratios = {(r["window"], r["run"], r["model"]): float(r["ratio"] or "nan") for r in flux}
    for ax, w, title in zip(
        axes,
        ("age", "tail", "warm"),
        ("Cold · 800–998 µs", "Cold · final 200 µs", "Warm · 200 µs, aligned"),
        strict=True,
    ):
        x = np.array([[ratios[w, c.sid, run] for run in LABELS] for c in cases])
        heat(ax, cases, x, list(LABELS.values()), title, flux=True, labels=w == "age")
    fig.text(
        0.025,
        0.065,
        "Signed turbulent particle flux / Gkeyll   ·   Purple: too low   ·   White: 1×   ·   Orange: too high   ·   Gray: undefined",
        fontsize=10,
    )
    fig.text(
        0.025,
        0.026,
        "Warm windows end 0–4 frames before the native tail. Colors saturate at 0 and 3×. Values near zero need not indicate inward flow.",
        fontsize=10,
    )
    fig.savefig(dest / "flux.png", dpi=150)
    plt.close(fig)
