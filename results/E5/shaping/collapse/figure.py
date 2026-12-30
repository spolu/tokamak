"""Diagnostic plots from the saved rollouts and the two frozen probes."""

import numpy as np

from .diagnose import POWERS, relative


def draw(traces, shot, gains, checks, dest):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    blue, red, green, gold = "#185572", "#bc471d", "#168274", "#926017"
    density = "$n_e$  [$10^{18}$ m$^{-3}$]"
    with mpl.rc_context(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8696a0",
            "axes.titlepad": 10,
            "axes.titlesize": 12,
            "legend.frameon": False,
            "font.family": "DejaVu Serif",
        }
    ):
        fig, axes = plt.subplots(3, 2, figsize=(11.7, 10.1), layout="constrained")
        a, b, c, d, e, f = axes.flat
        for ax in (a, b, e, f):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d9e3e7", lw=0.6)
        a.set_title("(a)  Same initial state · four heating powers", loc="left")
        for (profiles, _), power, col in zip(traces, POWERS, [gold, green, blue, red], strict=True):
            ne = profiles[:, 0, :12].mean(axis=1)
            a.plot(np.arange(1, 1001) * 0.002, ne, label=f"{power} MW", color=col, lw=1.5)
        a.set(xlim=(0.8, 2), ylim=(0, 37), xlabel="Time [ms]", ylabel="Closed region · " + density)
        a.legend(loc="center right", ncol=2)
        b.set_title("(b)  5 MW · G938 at the midplane", loc="left")
        b.axvspan(-0.5, 11.5, color="#eaf1f4")
        b.axvline(11.5, color="#586574", ls="--", lw=1)
        b.axhline(0, color="#586574", lw=0.8)
        for values, label, col in zip(shot, ("Electrons", "Ions"), (red, blue), strict=True):
            b.plot(np.arange(36), values, ".-", lw=1.6, ms=6, color=col, label=label)
        b.set(
            xlim=(-0.5, 35.5),
            ylim=(-0.9, 9.0),
            xlabel="Radial cell · dashed separatrix",
            ylabel="Mean density [$10^{18}$ m$^{-3}$]",
        )
        b.legend(loc="upper right", ncol=2)
        for ax, title, j, start in (
            (c, "(c)  5 MW · cells 6–7 fall first", 3, 500),
            (d, "(d)  1 MW · cells 8–9 fall first", 2, 626),
        ):
            h = relative(traces[j][0][:, 0])
            ax.set_title(title, loc="left")
            im = ax.imshow(
                h[start - 1 : start + 50, :12],
                extent=(-0.5, 11.5, start + 50.5, start - 0.5),
                vmin=0,
                vmax=1.2,
                cmap="viridis",
                aspect="auto",
                interpolation="nearest",
            )
            for x in range(2, 12, 2):
                ax.axvline(x - 0.5, color="white", ls=":", lw=1.0, alpha=0.8)
            for x in range(12):
                below = np.flatnonzero(h[start - 1 : start + 50, x] < 0.5)
                if len(below):
                    ax.plot(x, start + below[0], "o", ms=5, color="white", mec="#153852", mew=0.6)
            ax.set(
                xticks=range(12),
                yticks=range(start, start + 51, 10),
                xlabel="Closed radial cell · dotted patch boundaries",
                ylabel="Frame · 2 µs per step",
            )
        bar = fig.colorbar(im, ax=[c, d], shrink=0.89, aspect=16, pad=0.015, extend="both")
        bar.set_label("$n_e$ / G400–499 mean")
        e.set_title("(e)  Same 1 V amplitude · two radial phases", loc="left")
        for phase, label, col in (
            (0, "++−−   same sign within pair", blue),
            (1, "−++−   opposite signs", red),
        ):
            vals = [
                row["ne_rms_per_V"] for row in gains if row["phase"] == phase and row["lead_us"] == 2
            ]
            e.bar(np.arange(4) + (phase - 0.5) * 0.36, vals, width=0.35, label=label, color=col)
        e.set(
            xticks=range(4),
            xticklabels=POWERS,
            ylim=(0, 0.195),
            xlabel="Heating power [MW]",
            ylabel="RMS Δ$n_e$ [$10^{18}$ m$^{-3}$/V] · +2 µs",
        )
        e.legend(loc="upper right", fontsize=9)
        f.set_title("(f)  5 MW · change only the potential history", loc="left")
        for method, label, col in (
            ("original", "Original", blue),
            ("centers", "Pair means", green),
            ("contrasts", "Within-pair differences", red),
        ):
            subset = [q for q in checks if q["MW"] == 5 and q["method"] == method]
            f.plot(
                [q["lead_us"] for q in subset],
                [(q["mean_ne_6_7"] + q["mean_ne_8_9"]) / 2 for q in subset],
                color=col,
                label=label,
                ls={"centers": "--", "contrasts": ":", "original": "-"}[method],
                lw=2,
            )
        f.set(
            ylim=(0, 33), xlim=(0, 36), ylabel="Cells 6–9 · " + density, xlabel="Time after G510 [µs]"
        )
        f.legend(loc="upper right", fontsize=9)
        fig.savefig(dest, dpi=165)
        plt.close(fig)
