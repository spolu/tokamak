"""Render the shared-node comparison from aggregate tables, without private evidence."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter

INK = "#172d3a"
GREY = "#445967"
GRID = "#dce4e8"
RED = "#aa3a3f"
BLUE = "#3566ab"
TEAL = "#006e61"
GOLD = "#c88320"
SHAPES = [("00194", "Negative triangularity"), ("00222", "Positive triangularity")]
SERIES = [
    ("C", "1000", RED, "--", "o"),
    ("C", "2000", RED, "-", "o"),
    ("N", "1000", BLUE, "--", "^"),
    ("N", "2000", TEAL, "-", "s"),
]


def data(folder, name):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def select(rows, **filters):
    return sorted(
        [r for r in rows if all(r[k] == v for k, v in filters.items())],
        key=lambda r: int(r["frame"]),
    )


def column(rows, k):
    return np.array([float(r[k]) if r[k] else np.nan for r in rows])


def base(height, title, description):
    fig = plt.figure(figsize=(11.6, height))
    fig.text(0.055, 1 - 0.48 / height, title, weight="bold", size=18)
    fig.text(0.055, 1 - 0.82 / height, description, color=GREY, size=11)
    return fig


def axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.tick_params(length=0, pad=6)


def save(fig, folder, name, note):
    fig.text(0.055, 0.20 / fig.get_figheight(), note, color=GREY, size=9.6)
    fig.savefig(folder / (name + ".png"), dpi=165, facecolor="white")
    plt.close(fig)


def cold(folder, out):
    rows = select(data(folder, "waves"), arm="cold")
    fig = base(
        7.7,
        "Cold starts: k4 loses its majority, but onset comes late",
        "Electron density fluctuations at each saved clock. The original runs stop after their last plotted point.",
    )
    axes = fig.subplots(2, 2, gridspec_kw={"height_ratios": [1.48, 1]})
    fig.subplots_adjust(left=0.095, right=0.968, top=0.74, bottom=0.142, hspace=0.29, wspace=0.20)
    for i, (sid, title) in enumerate(SHAPES):
        top, low = axes[:, i]
        top.set_title(title, loc="left", pad=11)
        top.set_yscale("log")
        top.set_ylim(1e-16, 0.14)
        top.yaxis.set_major_locator(FixedLocator([1e-16, 1e-13, 1e-10, 1e-7, 1e-4, 1e-2]))
        top.yaxis.set_minor_locator(NullLocator())
        top.axhspan(1.0e-16, 1.0e-13, color="#edf1f3")
        top.axhline(0.01, color=GOLD, lw=1.5, ls=":")
        low.axhline(0.5, color=GOLD, lw=1.5, ls=":")
        low.set_ylim(-0.05, 1.05)
        low.set_yticks([0, 0.25, 0.5, 0.75, 1])
        low.yaxis.set_major_formatter(PercentFormatter(1))
        for ax in (top, low):
            axis(ax)
            ax.set_xlim(-0.35, 32.55)
            ax.set_xticks(np.arange(0, 33, 4))
        if not i:
            top.set_ylabel("Nonzonal RMS / n₀")
            low.set_ylabel("k4 share of power")
        low.set_xlabel("Time from cold start (µs)")
        native = select(rows, run=sid, scheme="N", sub="2000")
        assert len(native) == 17
        for ax, metric in [(top, "ref_rms"), (low, "ref_share4")]:
            y = column(native, metric)
            if ax == low:
                y[column(native, "ref_rms") <= 1.0e-13] = np.nan
            ax.plot(column(native, "time_us"), y, "-D", color=INK, ms=4, lw=2.2, label="Gkeyll")
        for scheme, sub, color, ls, marker in SERIES:
            a = select(rows, run=sid, scheme=scheme, sub=sub)
            assert all(x["full"] == "1" for x in a)
            for ax, metric in [(top, "rms"), (low, "share4")]:
                y = column(a, metric)
                if ax == low:
                    y[column(a, "rms") <= 1.0e-13] = np.nan
                ax.plot(
                    column(a, "time_us"),
                    y,
                    ls=ls,
                    marker=marker,
                    color=color,
                    ms=5,
                    lw=1.9,
                    markerfacecolor="white" if sub == "1000" else color,
                    label=f"{scheme} · {int(sub):,}",
                )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.045, 0.866),
        frameon=False,
        ncol=5,
        handlelength=2.6,
    )
    save(
        fig,
        out,
        "cold",
        "C: original field. N: shared nodes. Steps per interval. Dotted: 1% RMS and 50% power. Grey: unresolved RMS; shares omitted.",
    )


def spectra(folder, out):
    rows = select(data(folder, "spectrum"), arm="cold", scheme="N", frame="16")
    fig = base(
        5.35,
        "At 32 µs, neither shape reproduces the kinetic spectrum",
        "Cold starts with shared nodes. Each bar is a fraction of that run’s nonzero electron density power.",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.091, right=0.976, top=0.64, bottom=0.209, wspace=0.20)
    for i, (ax, (sid, title)) in enumerate(zip(axes, SHAPES, strict=True)):
        axis(ax)
        ax.set_title(title, loc="left", pad=12)
        ax.set_ylim(0, 1.04)
        ax.set_yticks(np.arange(0, 1.1, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        for j, (sub, key, color, label) in enumerate(
            [
                ("2000", "ref_share", INK, "Gkeyll"),
                ("1000", "share", BLUE, "N · 1,000"),
                ("2000", "share", TEAL, "N · 2,000"),
            ]
        ):
            a = select(rows, run=sid, sub=sub)
            x = column(a, "k")
            y = column(a, key)
            np.testing.assert_array_equal(x, np.arange(1, 13))
            np.testing.assert_allclose(y.sum(), 1.0)
            ax.bar(x + (j - 1) * 0.26, y, width=0.248, color=color, label=label)
        ax.set_xticks(x)
        ax.set_xlim(0.38, 12.62)
        ax.set_xlabel("Binormal mode k")
        if not i:
            ax.set_ylabel("Power share")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.045, 0.81),
        ncol=3,
        frameon=False,
    )
    save(
        fig,
        out,
        "spectrum",
        "Both fluid timesteps passed the full screen. All 24 binormal cells enter the transform. Mode 12 is the Nyquist mode.",
    )


def radial(folder, out):
    rows = select(data(folder, "bands"), run="00194", scheme="N", sub="2000")
    fig = base(
        6.0,
        "NT k11: the wave moves to the wrong radial cell",
        "Measured-slope start at 8 µs. Shared nodes, 2,000 steps per interval. No phase or position adjustment.",
    )
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.14, 1]})
    fig.subplots_adjust(left=0.088, right=0.968, bottom=0.214, top=0.73, wspace=0.235)
    for ax in (left, right):
        axis(ax)
    left.set_title("Where is the k11 power?", loc="left", pad=14)
    right.set_title("Signed cosine with Gkeyll", loc="left", pad=14)
    times = np.array([8, 10, 12, 14])
    x = np.arange(4)
    zero = np.zeros(8)
    for band, label, color in [
        ("x0", "Innermost cell", TEAL),
        ("x1", "Second cell", BLUE),
        ("x2-35", "Rest", GRID),
    ]:
        a = select(rows, band=band)[:4]
        assert [int(r["frame"]) for r in a] == [4, 5, 6, 7]
        y = np.column_stack([column(a, "ref_power"), column(a, "power")]).ravel()
        left.bar(
            np.repeat(x, 2) + np.tile([-0.18, 0.18], 4),
            y,
            bottom=zero,
            color=color,
            width=0.325,
            label=label,
        )
        zero += y
    left.set_ylim(-0.12, 1.02)
    left.set_yticks(np.arange(0, 1.01, 0.25))
    left.yaxis.set_major_formatter(PercentFormatter(1))
    for pos in x:
        for dx, lab in [(-0.18, "G"), (0.18, "N")]:
            left.text(pos + dx, -0.079, lab, ha="center", color=GREY, fontsize=9)
    left.set_xticks(x, times)
    left.set_xlabel("Time (µs)")
    left.legend(
        loc="upper left",
        bbox_to_anchor=(-0.05, -0.164),
        frameon=False,
        ncol=3,
        fontsize=9,
        columnspacing=1.2,
        handlelength=1.45,
    )
    power = select(rows, band="all")[:4]
    w = select(data(folder, "waves"), run="00194", arm="radial", scheme="N", sub="2000")[:4]
    right.set_xticks(times)
    right.set_xlabel("Time (µs)")
    right.set_ylim(-0.58, 1.06)
    right.set_yticks([-0.5, 0, 0.5, 1.0])
    right.set_xlim(7.77, 14.24)
    right.axhline(0, color=GREY, lw=0.9)
    for r, key, label, color, style in [
        (w, "persistence", "Initial wave", GREY, "--o"),
        (power, "coherence", "Phase-only bound", GOLD, ":^"),
        (power, "cos", "Model", RED, "-s"),
    ]:
        right.plot(
            column(r, "time_us"), column(r, key), style, lw=2.4, color=color, label=label, ms=6
        )
    right.legend(
        loc="upper left",
        bbox_to_anchor=(-0.09, -0.164),
        frameon=False,
        ncol=3,
        fontsize=9,
        columnspacing=1.15,
        handlelength=1.75,
    )
    save(
        fig,
        out,
        "phase",
        "G: Gkeyll. N: shared nodes. The phase-only bound is the best possible cosine after one global phase change, not a scored forecast.",
    )


def render(folder, out):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "text.color": INK,
            "axes.labelcolor": GREY,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            **{"axes.spines." + side: False for side in ["top", "right", "bottom", "left"]},
        }
    )
    out.mkdir(exist_ok=True, parents=True)
    for f in (cold, spectra, radial):
        f(folder, out)


if __name__ == "__main__":
    import sys

    render(*map(Path, sys.argv[1:]))
