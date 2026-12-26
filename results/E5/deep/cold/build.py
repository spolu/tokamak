# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2", "numpy==2.5.5"]
# ///
"""Render the Deep XXL cold-start atlas from public aggregate measurements."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

if __package__:
    from . import tables as t
else:
    import tables as t

INK, SUB, RULE = "#142e4a", "#455f74", "#cfdee6"
COLD, WARM, BAD = "#c04d0b", "#008171", "#9e2245"
FAINT, SHADE = "#f2f6f8", "#fcebdc"
NAMES = (
    "Electron density",
    "Electron temperature",
    "Ion temperature",
    "Relative density RMS",
    "Relative potential RMS",
    "Density skewness",
    "Turbulent particle flux",
    "Electron heat flux",
    "Ion heat flux",
)
HEADS = ("Density", "Electron T", "Ion T", "Particles", "e⁻ heat", "Ion heat")
TIME = (
    ("ne", "Density\n10¹⁸ m⁻³", 1e-18),
    ("Ti", "Ion temperature\neV", 1),
    ("ne_rms", "Density RMS\n10¹⁸ m⁻³", 1e-18),
    ("exb_turb", "Particle flux\n10²⁰ m⁻² s⁻¹", 1e-20),
)
RADIAL = (
    TIME[0],
    TIME[1],
    TIME[3],
    ("Qe", "Electron heat\nkW m⁻²", 1e-3),
    ("Qi", "Ion heat\nkW m⁻²", 1e-3),
)


def label(fig, x, y, text, size=11, color=SUB, weight="normal", align="left"):
    fig.text(x, y, text, va="center", ha=align, color=color, size=size, weight=weight)


def page(section, title, sub):
    fig = plt.figure(figsize=(14.5, 9.5))
    label(fig, 0.041, 0.96, "DEEP XXL    /    COLD START     •     " + section, 10.2, COLD, "bold")
    label(
        fig, 0.96, 0.96, "GKEYLL   /   TCV MILLER SCAN     •     VALIDATION", 9.4, SUB, "bold", "right"
    )
    label(fig, 0.04, 0.907, title, 23, INK, "bold")
    label(fig, 0.041, 0.859, sub, 12.2, SUB)
    return fig


def foot(fig, a, b):
    fig.add_artist(Line2D([0.04, 0.96], [0.09, 0.09], color=RULE, lw=1, transform=fig.transFigure))
    label(fig, 0.041, 0.062, a, 10.6, INK)
    label(fig, 0.041, 0.031, b, 10.3, SUB)


def examples(ids, curves, traces, flux):
    fig = page(
        "THREE EXAMPLES",
        "Similar particle flux can conceal very different temperatures",
        "Deep XXL starts from frame zero with no further observations. The plots zoom in from 0.4 ms at the separatrix. Shading marks the final 200 µs.",
    )
    axes = fig.subplots(2, 3, sharex=True, sharey="row")
    fig.subplots_adjust(left=0.147, right=0.96, bottom=0.268, top=0.7, wspace=0.105, hspace=0.16)
    handles = [
        Line2D([], [], lw=2.3, color=INK, label="Gkeyll"),
        Line2D([], [], lw=2, marker="o", color=COLD, label="Deep XXL · cold"),
        Line2D([], [], lw=1.3, ls=":", color=SUB, label="Gkeyll revision change"),
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.54, 0.81),
        ncols=3,
        frameon=False,
        fontsize=11.4,
    )
    selected = (
        ("00050", "Close on both measures"),
        ("00046", "Ion temperature drifts"),
        ("00047", "Particle flux reverses"),
    )
    for j, (sid, headline) in enumerate(selected):
        idx = ids.index(sid)
        z = traces[idx]
        k, d = t.SHAPES[idx // 4]
        center = axes[0, j].get_position().x0 + axes[0, j].get_position().width / 2
        label(fig, center, 0.758, headline, 13.2, INK, "bold", "center")
        desc = f"{sid}     /     {t.POWERS[idx % 4]:g} MW     /     κ {k:.1f}    δ {d:+.2f}".replace(
            "-", "−"
        )
        label(fig, center, 0.727, desc, 10.8, SUB, "normal", "center")
        x = (z["first"] - 1 + z["last"]) / 1000
        keep = x > 0.4
        end = z["last"][-1] * 0.002
        for i, (key, name, scale) in enumerate((TIME[3], TIME[1])):
            ax = axes[i, j]
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=0.75, color="#dce6eb")
            ax.spines[["right", "top"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(RULE)
            ax.tick_params(length=0, pad=5, labelsize=10.4, colors=SUB)
            ax.axvspan(end - 0.2, end, fc=SHADE, zorder=-1)
            ax.axvline(z["switch_frame"][0] * 0.002, ls=":", color=SUB, lw=1.15)
            if not j:
                ax.set_ylabel(
                    name, rotation=0, ha="right", va="center", labelpad=11, fontsize=11.3, color=INK
                )
            if not i:
                ax.axhline(0, color=SUB, lw=1)
            ax.plot(x[keep], z[f"gkeyll_{key}"][keep] * scale, color=INK, lw=2.3)
            ax.plot(
                x[keep],
                z[f"cold_{key}"][keep] * scale,
                color=COLD,
                marker="o",
                ms=4,
                markevery=3,
                lw=1.95,
            )
            ax.set(
                xlim=(0.4, 2.035), xticks=[0.4, 0.8, 1.2, 1.6, 2], ylim=(50, 211) if i else (-2.5, 21.5)
            )
        temp = curves["Ti"]
        label(
            fig,
            center,
            0.162,
            f"Particle flux: {flux['tail'][idx]:.1%} of Gkeyll".replace("-", "−"),
            12,
            COLD if j < 2 else BAD,
            "bold",
            "center",
        )
        label(
            fig,
            center,
            0.129,
            f"Ion T: {temp['cold_deep'][idx, 11]:.0f} vs {temp['gkeyll'][idx, 11]:.0f} eV in Gkeyll",
            11.5,
            INK,
            "normal",
            "center",
        )
    label(fig, 0.55, 0.211, "Time since initialization (ms)", 11, INK, "bold", "center")
    foot(
        fig,
        "Lines show 40 µs averages, with shorter last bins. Flux uses snapshot means in the traces and full-window means in the final 200 µs comparison below each plot.",
        "These examples illustrate different outcomes, not success rates. All three fail the whole-grid physical checks. The next figures cover all 16 runs.",
    )
    return fig


def summary(errors):
    fig = page(
        "RADIAL STATISTICS",
        "Cold starts recover particle flux better than ion heat",
        "Median error across 16 runs, relative to Gkeyll’s final 200 µs. Each profile requires all 34 interior radial cells at the outboard midplane.",
    )
    ax = fig.add_axes([0.04, 0.172, 0.92, 0.591])
    ax.set(xlim=(-39, 144), ylim=(8.55, -0.55), yticks=[], xticks=range(0, 91, 10))
    ax.tick_params(length=0, pad=6, colors=SUB)
    ax.set_xlabel("Median relative profile error (%)   ·   lower is better", color=SUB, labelpad=5)
    ax.xaxis.set_label_coords(84 / 183, -0.079)
    ax.spines[:].set_visible(False)
    for i in [0, 2, 4, 6, 8]:
        ax.axhspan(i - 0.5, i + 0.5, color=FAINT, zorder=-2)
    for x in range(0, 91, 10):
        ax.axvline(x, color=RULE, lw=0.9 if x == 0 else 0.6, zorder=0)
    for x, name, color in [(99, "Earlier¹", INK), (115, "Warm", WARM), (133, "Cold bounds", COLD)]:
        ax.text(x, -0.95, name, ha="center", weight="bold", color=color, fontsize=11)
    for i, (metric, name) in enumerate(zip(t.METRICS, NAMES, strict=True)):
        a, b = [100 * np.median(errors[metric, k]) for k in ("earlier", "deep")]
        lo, hi = 100 * t.median_range(errors[metric, "cold_deep"])
        ax.text(
            -38, i, name, va="center", color=INK, fontsize=11.6, weight="bold" if i > 5 else "normal"
        )
        ax.plot([b, lo], [i, i], color="#b4c6cf", lw=1.6)
        ax.plot(a, i - 0.19, marker="D", ms=6, mfc="white", mec=INK, mew=1.35)
        ax.plot(b, i, "o", ms=8, mec="white", mew=0.7, color=WARM)
        ax.plot([lo, hi], [i, i], lw=4, marker="|", ms=12, mew=2.2, color=COLD, solid_capstyle="butt")
        for x, s, col in [
            (99, f"{a:.1f}", INK),
            (115, f"{b:.1f}", WARM),
            (133, f"{lo:.1f}–{hi:.1f}", COLD),
        ]:
            ax.text(
                x,
                i,
                s,
                ha="center",
                va="center",
                fontsize=11.6,
                color=col,
                weight="bold" if x == 133 else "normal",
            )
    for i in (2.5, 5.5):
        ax.axhline(i, color=RULE, lw=0.9)
    handles = [
        Line2D(
            [], [], marker="D", ls="none", mfc="white", mec=INK, mew=1.35, ms=6, label="Earlier Gkeyll¹"
        ),
        Line2D([], [], marker="o", ls="none", color=WARM, ms=8, label="Warm · four observed frames"),
        Line2D([], [], marker="|", mew=2, ms=11, lw=3, color=COLD, label="Cold · initial frame only"),
    ]
    fig.legend(
        handles=handles,
        ncols=3,
        loc="center left",
        bbox_to_anchor=(0.034, 0.805),
        frameon=False,
        fontsize=11.1,
        columnspacing=1.65,
    )
    foot(
        fig,
        "¹ Earlier compares the previous 200 µs of Gkeyll with the final window. It measures variability, not an irreducible error floor.",
        "Nonpositive density blocks seven radii in run 00047. Orange ranges bound the 16-run median without filling that gap; they are not confidence intervals.",
    )
    return fig


def run_rows(ax, ids):
    for i, sid in enumerate(ids):
        k, d = t.SHAPES[i // 4]
        if i % 2 == 0:
            ax.axhspan(i - 0.49, i + 0.49, color=FAINT, zorder=-2)
        if i % 4 == 0:
            ax.axhline(i - 0.51, color=RULE, lw=1)
        for x, txt in (
            (3, sid),
            (10.7, f"{k:.1f}   {d:+.2f}".replace("-", "−")),
            (18, f"{t.POWERS[i % 4]:g}"),
        ):
            ax.text(
                x,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=10.4,
                color=BAD if sid == "00047" else INK,
                weight="bold" if x == 3 else "normal",
            )
    for x, txt in ((3, "Run"), (10.7, "κ        δ"), (18, "MW")):
        ax.text(x, -0.99, txt, ha="center", va="center", color=SUB, fontsize=10.3, weight="bold")


def sheet(fig, ids):
    ax = fig.add_axes([0.04, 0.118, 0.92, 0.7])
    ax.set(xlim=(0, 100), ylim=(15.55, -2.62))
    ax.axis("off")
    run_rows(ax, ids)
    return ax


def tile(ax, x, i, w, bg, s, fg=INK):
    ax.add_patch(Rectangle((x - w / 2 + 0.065, i - 0.47), w - 0.13, 0.94, fc=bg, lw=0))
    ax.text(x, i, s, ha="center", va="center", fontsize=10.4, color=fg)


def cases(ids, errors, flux, rates):
    fig = page(
        "ALL 16 RUNS",
        "Outward flux alone can hide a poor forecast",
        "Cold starts retain outward separatrix flux in 15 runs. In run 00046, flux is 11% high at the separatrix but the radial ion heat error reaches 99%.",
    )
    ax = sheet(fig, ids)
    ax.text(
        35, -2, "Separatrix particle flux / Gkeyll", color=INK, ha="center", weight="bold", fontsize=11
    )
    ax.text(
        70.9,
        -2,
        "Cold radial error (%)   ·   darker means larger",
        color=INK,
        ha="center",
        weight="bold",
        fontsize=11,
    )
    ax.text(96, -2, "Grid", color=INK, ha="center", weight="bold", fontsize=11)
    ax.text(96, -0.99, "Final", ha="center", va="center", color=SUB, weight="bold", fontsize=10.2)
    for j, title in enumerate(HEADS):
        ax.text(
            53.3 + 7.05 * j,
            -0.99,
            title,
            ha="center",
            va="center",
            fontsize=10,
            color=SUB,
            weight="bold",
        )
    for ratio in (0, 0.5, 1, 1.5):
        x = 24 + 10 * ratio
        ax.vlines(x, -0.46, 15.46, color=SUB if ratio == 1 else RULE, lw=1.25 if ratio == 1 else 0.85)
        ax.text(x, -0.99, f"{ratio:.0%}", ha="center", va="center", fontsize=9.6, color=SUB)
    ax.text(45.8, -0.99, "Cold", ha="center", va="center", fontsize=10.2, color=COLD, weight="bold")
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "errors", ["#f0f6f7", "#ffe6c1", "#f99e61", "#c74824", "#8c2043"]
    )
    for i, (a, b) in enumerate(zip(flux["tail"], flux["warm"], strict=True)):
        color = COLD if a > 0 else BAD
        ax.plot([34, 24 + 10 * a], [i, i], lw=2, color=color, alpha=0.64)
        ax.plot(24 + 10 * b, i - 0.17, marker="D", ms=5.8, color=WARM, mec="white", mew=0.7)
        ax.plot(24 + 10 * a, i, "o", ms=7.6, color=color, mec="white", mew=0.8)
        ax.text(
            45.8,
            i,
            f"{a:.1%}".replace("-", "−"),
            ha="center",
            va="center",
            fontsize=10.2,
            color=color,
            weight="bold",
        )
        for j, k in enumerate(("ne", "Te", "Ti", "exb_turb", "Qe", "Qi")):
            err = errors[k, "cold_deep"][i]
            if np.isfinite(err):
                tile(
                    ax,
                    53.3 + j * 7.05,
                    i,
                    7.05,
                    cmap(min(err, 1.0)),
                    f"{err * 100:.1f}",
                    "white" if err > 0.67 else INK,
                )
            else:
                tile(ax, 53.3 + j * 7.05, i, 7.05, "#dce4ea", "—", SUB)
        passed = np.max(rates[2, i]) <= 1
        ax.text(
            96,
            i,
            "Pass" if passed else "Fail",
            color=WARM if passed else BAD,
            ha="center",
            va="center",
            fontsize=10.3,
            weight="bold",
        )
    foot(
        fig,
        "Circles: cold. Diamonds: warm. 100% marks Gkeyll; a negative ratio means inward flow. Dashes mark incomplete profiles. Darkest cells have ≥100% error.",
        "Each row compares the same final 200 µs across trajectories. Four final windows pass the whole-grid checks, but no complete cold run passes.",
    )
    return fig


def validity(ids, rates):
    fig = page(
        "PHYSICAL VALIDITY",
        "All 16 cold runs fail the electron temperature checks",
        "Too many cells have nonpositive parallel or perpendicular electron temperature over the full run. Four final windows pass all six checks.",
    )
    ax = sheet(fig, ids)
    for j, name in enumerate(("First 200 µs", "Entire trajectory", "Final 200 µs")):
        left = 21.5 + 26.45 * j
        ax.text(left + 12, -2, name, ha="center", fontsize=11.4, color=INK, weight="bold")
        for h, title in enumerate(("nₑ", "nᵢ", "T∥e", "T⊥e", "T∥i", "T⊥i")):
            x = left + 2 + 4 * h
            ax.text(x, -0.98, title, ha="center", va="center", fontsize=10.2, weight="bold", color=SUB)
            for i, v in enumerate(rates[j, :, h]):
                bg = (
                    "#e1f3ef"
                    if v <= 1
                    else "#ffedcd"
                    if v <= 2
                    else "#feb579"
                    if v <= 5
                    else "#ce5428"
                    if v <= 10
                    else "#922442"
                )
                tile(ax, x, i, 4, bg, f"{v:.2f}" if v < 1.1 else f"{v:.1f}", "white" if v > 5 else INK)
    foot(
        fig,
        "Each number is the invalid cell fraction divided by that field’s calibrated limit. Teal ≤ 1 passes; amber to red > 1 fails. These are multiples, not percentages.",
        "n = density; T∥ and T⊥ = parallel and perpendicular temperature; e = electrons, i = ions. The first window is diagnostic only. Nothing was clipped or repaired.",
    )
    return fig


def matrix(ids, curves, traces, group, time):
    k, d = t.SHAPES[group]
    geometry = f"κ = {k:.1f}    δ = {d:+.2f}".replace("-", "−")
    if time:
        title = "How turbulence develops from frame zero"
        sub = "At the outboard separatrix, Deep XXL starts from Gkeyll’s initial frame and then feeds back its own predictions. Shading marks each final 200 µs."
    else:
        title = "What the final radial profiles get right and wrong"
        sub = "Outboard midplane, final 200 µs. Warm starts use the four Gkeyll frames before that window. Cold starts use only frame zero."
    fig = page(("TIME HISTORY" if time else "RADIAL PROFILES") + "     /     " + geometry, title, sub)
    panels = TIME if time else RADIAL
    axes = fig.subplots(len(panels), 4, sharex=True, sharey="row", squeeze=False)
    fig.subplots_adjust(left=0.151, right=0.96, bottom=0.164, top=0.728, wspace=0.115, hspace=0.215)
    colors = {"gkeyll": INK, "deep": WARM, "cold_deep": COLD}
    labels = {"gkeyll": "Gkeyll", "deep": "Deep XXL · warm", "cold_deep": "Deep XXL · cold"}
    style = {
        "gkeyll": {"lw": 2.1},
        "deep": {"ls": (0, (4, 2)), "lw": 1.65},
        "cold_deep": {"lw": 1.7, "marker": "o", "ms": 3.6, "markevery": 3},
    }
    sources = ("gkeyll", "cold_deep") if time else tuple(colors)
    handles = [Line2D([], [], color=colors[m], label=labels[m], **style[m]) for m in sources]
    handles.append(
        Line2D(
            [], [], lw=1.25, ls=":", color=SUB, label="Gkeyll revision change" if time else "Separatrix"
        )
    )
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.545, 0.805),
        ncols=len(handles),
        frameon=False,
        fontsize=11,
        handlelength=3,
    )
    for j, power in enumerate(t.POWERS):
        idx = 4 * group + j
        series = traces[idx]
        axes[0, j].set_title(
            f"{power:g} MW    /    {ids[idx]}", fontsize=11.4, pad=8, weight="bold", color=INK
        )
        for i, (key, name, scale) in enumerate(panels):
            ax = axes[i, j]
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=0.6, color="#dce6eb")
            ax.spines[["right", "top"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(RULE)
            ax.tick_params(length=0, pad=4, labelsize=9.5, colors=SUB)
            ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
            if j == 0:
                ax.set_ylabel(
                    name, rotation=0, ha="right", va="center", labelpad=10, fontsize=10.5, color=INK
                )
            if time:
                x = (series["first"] - 1 + series["last"]) / 1000
                end = series["last"][-1] * 0.002
                ax.axvspan(end - 0.2, end, fc=SHADE, zorder=-1)
                ax.axvline(0.002 * series["switch_frame"][0], ls=":", color=SUB, lw=1.05)
                ax.set(
                    xticks=np.arange(0, 2.1, 0.5) if group < 2 else np.arange(0, 1.3, 0.3),
                    xlim=(0, 2.14 if group < 2 else 1.25),
                )
            else:
                x = t.X
                ax.axvline(0, ls=":", color=SUB, lw=1.1)
                missing = ~np.isfinite(curves[key]["cold_deep"][idx])
                for pos in x[missing]:
                    ax.axvspan(pos - 1 / 6, pos + 1 / 6, fc="#f3dfe5", zorder=-1)
                ax.set(xticks=[-3, 0, 3, 6], xlim=(-3.65, 7.65))
            if key in ("exb_turb", "Qe", "Qi"):
                ax.axhline(0, lw=0.8, color="#8399a9")
            for m in sources:
                if time:
                    prefix = "cold" if m == "cold_deep" else "gkeyll"
                    y = series[f"{prefix}_{key}"]
                else:
                    y = curves[key][m][idx]
                ax.plot(x, y * scale, color=colors[m], **style[m])
            ax.margins(y=0.095)
    if time:
        label(fig, 0.55, 0.114, "Time since initialization (ms)", 11.3, INK, "bold", "center")
        foot(
            fig,
            "Each point averages up to 20 consecutive predictions (40 µs). Temperature gaps mark nonpositive density. The dotted line marks a solver change, not a model reset.",
            "RMS and turbulent particle flux use fluctuations about each snapshot’s binormal mean. The final radial scores instead center over the full 200 µs window.",
        )
    else:
        label(
            fig,
            0.55,
            0.114,
            "Distance from the separatrix (cm)    /    scrape-off layer to the right",
            11.3,
            INK,
            "bold",
            "center",
        )
        foot(
            fig,
            "Particle flux is the covariance of electron density and radial E×B velocity. Electron and ion heat are conductive fluxes. Positive is outward.",
            "Pink strips mark missing cold values due to nonpositive density. No interpolation. Each column uses that run’s own final window; final simulation ages differ.",
        )
    return fig


def build(dest):
    ids, curves, errors, flux = t.panel()
    traces, rates = t.histories(ids)
    mpl.rcParams.update(
        {"font.size": 11, "text.color": INK, "pdf.fonttype": 42, "figure.facecolor": "white"}
    )
    dest.mkdir(exist_ok=True, parents=True)
    with PdfPages(
        dest / "cold-start.pdf",
        metadata={"CreationDate": None, "Title": "Deep XXL · Cold starts against Gkeyll"},
    ) as pdf:

        def save(fig, name):
            pdf.savefig(fig)
            fig.savefig(dest / f"{name}.png", dpi=154)
            plt.close(fig)

        save(examples(ids, curves, traces, flux), "examples")
        save(summary(errors), "statistics")
        save(cases(ids, errors, flux, rates), "runs")
        save(validity(ids, rates), "validity")
        for group, tag in enumerate(("k12-neg", "k12-pos", "k18-neg", "k18-pos")):
            save(matrix(ids, curves, traces, group, True), "time-" + tag)
            save(matrix(ids, curves, traces, group, False), "profiles-" + tag)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", type=Path, default=t.HERE)
    build(cli.parse_args().dest)
