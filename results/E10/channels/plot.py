"""Rebuild the NT vs PT figures from public aggregate measurements."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).parent
TEAL, BLUE, RUST, INK, GRAY = "#007b73", "#34669b", "#ba4d21", "#162f46", "#50687a"
POWERS = (0.1, 0.5, 1.0, 5.0)


def select(name, **kw):
    with (HERE / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in kw.items())]


def panel(fig, i, title, note):
    x, y = [0.092, 0.587][i % 2], [0.54, 0.122][i // 2]
    fig.text(x, y + 0.315, title, size=13, color=INK, weight="bold")
    fig.text(x, y + 0.273, note, size=10, color=GRAY)
    ax = fig.add_axes([x, y, 0.38, 0.25])
    ax.spines[:].set_visible(False)
    ax.tick_params(pad=5, colors=GRAY, labelsize=10, length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6ec", lw=0.8)
    return ax


def legend(ax, **kw):
    ax.legend(
        frameon=False,
        fontsize=9.6,
        handlelength=1.5,
        columnspacing=1.2,
        handletextpad=0.45,
        labelcolor=INK,
        **kw,
    )


def flux_axes(ax):
    ax.axhline(0, color="#899ba7", lw=0.9)
    ax.axvline(0, color="#899ba7", lw=0.9)
    ax.set_ylabel("Δ ion thermal flux (kW/m²)", color=GRAY)
    ax.set_xlabel("Δ ion particle flux (10²⁰ m⁻² s⁻¹)", color=GRAY)


def main():
    fig = plt.figure(figsize=(13.6, 8.75))
    fig.text(
        0.035,
        0.946,
        "Ion particle and thermal flux rise together at the sampled ring",
        weight="bold",
        size=19,
        color=INK,
    )
    fig.text(
        0.035,
        0.902,
        "Gkeyll   /   separatrix   /   Δ = negative minus positive triangularity at fixed elongation, |δ| and heating power",
        color=GRAY,
        fontsize=11,
    )
    ax = panel(
        fig,
        0,
        "A    Both signed differences are positive",
        "92 new pairs   ·   same-age 400 µs   ·   standard sample (z index 8)",
    )
    flux_axes(ax)
    runs = select("runs", site="sep", window="common", panel="new")
    lookup = {(r["kappa"], float(r["delta"]), float(r["MW"])): r for r in runs}
    for power, color, sym in zip(
        POWERS, (TEAL, BLUE, RUST, INK), ("o", "s", "D", "^"), strict=True
    ):
        pts = []
        for (k, d, p), r in lookup.items():
            if p == power and d < 0:
                pts.append(
                    [float(r[key]) - float(lookup[k, -d, p][key]) for key in ("Gammai", "Fi")]
                )
        ax.scatter(
            *np.array(pts).T,
            color=color,
            label=f"{power:g} MW",
            marker=sym,
            s=33,
            edgecolor="white",
            linewidth=0.45,
            zorder=4,
        )
    ax.set(xlim=(-1, 17), ylim=(-18, 101), xticks=[0, 4, 8, 12, 16])
    ax.fill_between([0, 17], -18, 0, color="#fbede4", zorder=-1)
    ax.text(
        8.5,
        -11,
        "More particles, less thermal energy: 0 pairs",
        fontsize=9.4,
        color=RUST,
        ha="center",
    )
    legend(ax, ncol=2, loc="upper left")
    ax = panel(
        fig,
        1,
        "B    Magnetic drift dominates this difference",
        "Fraction of the two mean signed contrasts   ·   same 92 pairs",
    )
    table = {
        r["comparison"]: r
        for r in select("joint", site="sep", window="common", panel="new", MW="all")
    }
    for j, (k, label, color) in enumerate(
        [("mean_dN", "Ion particles", BLUE), ("mean_dF", "Ion thermal energy", TEAL)]
    ):
        terms = np.array([float(table[term + "_i"][k]) for term in ("turbulent", "flow", "gradB")])
        v = terms / float(table["ion"][k])
        np.testing.assert_allclose(v.sum(), 1, atol=1e-7)
        b = ax.bar(np.arange(3) + (j - 0.5) * 0.345, v, width=0.32, label=label, color=color)
        ax.bar_label(b, labels=[f"{z:.1%}" for z in v], padding=4, color=INK, fontsize=10)
    ax.set(
        ylim=(0, 0.90),
        xticks=np.arange(3),
        xticklabels=["Turbulent E×B", "Mean E×B", "Grad-B drift"],
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    legend(ax, loc="upper left")
    ax = panel(
        fig,
        2,
        "C    Both contrasts flip across the midplane",
        "12 pairs with both rings   ·   final 400 µs of each simulation",
    )
    flux_axes(ax)
    obs = select("mirror", window="terminal", site="sep")
    ids = {r["run"]: (r["kappa"], float(r["delta"]), r["MW"]) for r in select("coverage")}
    by = {(*ids[r["run"]], r["z"]): r for r in obs}
    both = []
    for k, d, p, z in by:
        if d < 0 and z == "8":
            both.append(
                [
                    [
                        float(by[k, d, p, j][key]) - float(by[k, -d, p, j][key])
                        for key in ("N_fulli", "F_fulli")
                    ]
                    for j in ("7", "8")
                ]
            )
    pts = np.array(both)
    if pts.shape != (12, 2, 2):
        raise ValueError("Missing ring pair")
    for pair in pts:
        ax.plot(*pair.T, color="#c4d2dd", lw=0.95, zorder=1)
    for x, label, col, sym in [
        (pts[:, 0], "Index 7", RUST, "s"),
        (pts[:, 1], "Index 8", TEAL, "o"),
        (pts.mean(1), "Two-ring mean", INK, "D"),
    ]:
        ax.scatter(
            *x.T, s=34, edgecolor="white", lw=0.5, color=col, label=label, marker=sym, zorder=3
        )
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + (high - low) * 0.16)
    legend(ax, loc="upper left", ncol=3)
    ax = panel(
        fig,
        3,
        "D    Larger normalized ion temperature drop",
        "Mean edge / separatrix temperature ratio   ·   92 new pairs",
    )
    d = select("summary", site="sep", window="common", panel="new", metric="Tedge_sepi")
    by_power = {float(r["MW"]): r for r in d if r["MW"] != "all"}
    for label, key, col, sym in [
        ("Negative δ", "NT_mean", TEAL, "o"),
        ("Positive δ", "PT_mean", RUST, "s"),
    ]:
        ax.plot(
            range(4),
            [float(by_power[p][key]) for p in POWERS],
            marker=sym,
            lw=2.1,
            ms=6,
            color=col,
            label=label,
        )
    ax.set(xticks=range(4), xticklabels=["0.1", "0.5", "1", "5"], ylim=(1.13, 1.30))
    ax.set_xlabel("Heating power (MW)", color=GRAY)
    ax.set_ylabel("Ion temperature ratio", color=GRAY)
    legend(ax, ncol=2, loc="upper left")
    fig.text(
        0.035,
        0.025,
        "A–C measure local flux densities, not net losses. The two z cells straddle the outboard midplane. D compares normalized profiles, not energy confinement times.",
        color=GRAY,
        fontsize=9.9,
    )
    fig.savefig(HERE / "channels.png", dpi=155, bbox_inches="tight", pad_inches=0.19)
    plt.close(fig)


def scan():
    data = {(float(r["kappa"]), float(r["MW"]), float(r["delta"])): r for r in select("scan")}
    controls = sorted({(k, p) for k, p, d in data})
    steps = np.array([0.15, 0.30, 0.45, 0.60])
    complete = [(k, p) for k, p in controls if all((k, p, d) in data for d in steps)]
    ends = [(k, p) for k, p in controls if (k, p, 0.15) in data]
    if (len(data), len(controls), len(complete), len(ends)) != (232, 32, 20, 29):
        raise ValueError("Unexpected triangularity coverage")

    def band(rows, signed):
        return np.array([[float(data[k, p, d]["low_rho"]) for d in signed] for k, p in rows])

    fig = plt.figure(figsize=(13.6, 8.35))
    fig.text(
        0.04,
        0.945,
        "Modes 1–2 contribute less as positive triangularity increases",
        weight="bold",
        size=19,
        color=INK,
    )
    fig.text(
        0.04,
        0.9,
        "Separatrix   /   ion density and radial E×B velocity   /   one shared time window per elongation, across all shapes and powers",
        fontsize=11,
        color=GRAY,
    )

    def axis(frame):
        ax = fig.add_axes(frame)
        ax.spines[:].set_visible(False)
        ax.tick_params(pad=5, colors=GRAY, labelsize=10, length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe6ec", lw=0.8)
        return ax

    for x, title, sub in [
        (
            0.09,
            "A    Contribution of modes 1–2 to correlation",
            "20 complete scans   ·   mean and middle 50%",
        ),
        (
            0.585,
            "B    Change from |δ| = 0.15 to 0.60",
            "29 scans with both magnitudes   ·   one line per scan",
        ),
    ]:
        fig.text(x, 0.837, title, fontsize=13, weight="bold", color=INK)
        fig.text(x, 0.802, sub, color=GRAY, fontsize=10)
    ax = axis([0.09, 0.525, 0.38, 0.246])
    other = axis([0.585, 0.525, 0.38, 0.246])
    deltas = []
    for sign, label, col, sym in [(-1, "Negative δ", TEAL, "o"), (1, "Positive δ", RUST, "s")]:
        y = band(complete, sign * steps)
        ax.plot(steps, y.mean(0), color=col, marker=sym, ms=6, lw=2.2, label=label)
        ax.fill_between(steps, *np.percentile(y, [25, 75], axis=0), color=col, alpha=0.12, lw=0)
        deltas.append(np.diff(band(ends, sign * steps[[0, -1]]), axis=1)[:, 0])
    ax.set(xticks=steps, ylim=(0.04, 0.216), yticks=[0.04, 0.08, 0.12, 0.16, 0.20])
    ax.set_ylabel("Low-mode contribution to ρ", color=GRAY)
    ax.set_xlabel("Magnitude of triangularity |δ|", color=GRAY)
    legend(ax, ncol=2, loc="upper left")
    other.axhline(0, color=GRAY, lw=1)
    other.plot([0, 1], np.array(deltas), color="#b7c8d6", lw=1, alpha=0.85)
    cols = [TEAL, RUST]
    for i, vals in enumerate(deltas):
        other.scatter(
            np.full_like(vals, i),
            vals,
            s=23,
            alpha=0.78,
            color=cols[i],
            edgecolor="white",
            lw=0.45,
            zorder=3,
        )
        other.text(
            i,
            0.094,
            f"{(vals < 0).sum()}/{len(vals)} decrease",
            ha="center",
            color=cols[i],
            fontsize=10.4,
            weight="bold",
        )
    other.set(
        xticks=[0, 1],
        xticklabels=["Negative δ", "Positive δ"],
        xlim=(-0.28, 1.28),
        ylim=(-0.134, 0.11),
        yticks=[-0.1, -0.05, 0, 0.05],
    )
    other.set_ylabel("Change in low-mode contribution", color=GRAY)
    fig.text(
        0.09,
        0.398,
        "C    Total correlation differs at the extremes, but does not fall at every step",
        fontsize=13,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.09,
        0.36,
        "Each line holds heating power and elongation κ fixed. Points mark available shapes only.",
        fontsize=10,
        color=GRAY,
    )
    colors = plt.colormaps["viridis"](np.linspace(0.08, 0.84, 8))
    ks = sorted({k for k, p in controls})
    for i, power in enumerate(POWERS):
        ax = axis([0.09 + i * 0.225, 0.125, 0.20, 0.177])
        for k, col in zip(ks, colors, strict=True):
            signed = sorted(d for a, p, d in data if (a, p) == (k, power))
            y = [float(data[k, power, d]["rho"]) for d in signed]
            ax.plot(signed, y, marker="o", ms=3.6, color=col, label=f"{k:.1f}", lw=1.35)
        ax.set(xticks=[-0.6, -0.3, 0, 0.3, 0.6], ylim=(0.12, 0.51), yticks=[0.2, 0.3, 0.4, 0.5])
        ax.set_title(f"{power:g} MW", loc="left", fontsize=11, pad=7, weight="bold", color=INK)
        if not i:
            ax.set_ylabel("Correlation ρ", color=GRAY)
            handles, labels = ax.get_legend_handles_labels()
        else:
            ax.tick_params(labelleft=False)
    fig.text(0.09, 0.046, "Signed triangularity δ", color=GRAY, fontsize=10.5)
    fig.text(0.53, 0.046, "Elongation κ", color=GRAY, fontsize=10.5)
    fig.legend(
        handles,
        labels,
        ncol=8,
        frameon=False,
        bbox_to_anchor=(0.975, 0.033),
        loc="lower right",
        labelcolor=INK,
        fontsize=9.7,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.1,
    )
    fig.savefig(HERE / "scan.png", dpi=155, bbox_inches="tight", pad_inches=0.19)
    plt.close(fig)


if __name__ == "__main__":
    main()
    scan()
