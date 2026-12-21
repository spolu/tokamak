"""Matched validation scatter and turbulent-flux decomposition, from the public CSV only."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .fig11_plots import BLUE, F4, INK, ORANGE, SOFT, TRANSPORT, draw

HERE = Path(__file__).parent
SITES = {
    "edge": "Edge   ·   r/a ≈ 0.9",
    "separatrix": "Separatrix   ·   r/a ≈ 1.0",
    "SOL": "SOL   ·   r/a ≈ 1.2",
}
PROFILES = [
    ("ne", "Electron density\n10¹⁹ m⁻³", 1e-19),
    ("Te", "Electron temp.\neV", 1),
    ("Ti", "Ion temp.\neV", 1),
    ("exb_mean", "Mean nₑ vᵣ\n10²¹ m⁻² s⁻¹", 1e-21),
]
METRICS = [
    ("ne_skew", "Density\nskewness", 1),
    ("exb_skew", "Flux skewness\nδnₑ · δvᵣ", 1),
    ("exb_turb", "Turbulent E×B flux\n10²⁰ m⁻² s⁻¹", 1e-20),
    ("Qe", "Electron heat flux\nkW m⁻²", 1e-3),
]


def matched(rows):
    ids = sorted({r["run"] for r in rows})
    if len(ids) != 16:
        raise ValueError("Require the validation panel")
    out = {}
    for site in SITES:
        selected = [r for r in rows if r["site"] == site]
        lookup = {(r["metric"], r["run"], r["window"]): float(r["value"]) for r in selected}
        if len(lookup) != len(selected) or len(lookup) != 16 * 3 * 15:
            raise ValueError("Missing or duplicate run")
        data = {
            key: np.array([[lookup[key, sid, side] for sid in ids] for side in "ABC"])
            for key in sorted({r["metric"] for r in selected})
        }
        data["ne_rms"] = data["ne"] * data["ne_rel"]
        # The CSV rounds the factors to ten significant digits. Test every window.
        expected = data["ne_rms"] * data["vr_rms"] * data["exb_corr"]
        np.testing.assert_allclose(data["exb_turb"], expected, rtol=3e-9, atol=0)
        out[site] = data
    return out


def ratios(panel):
    for site, data in panel.items():
        for k, (a, b, c) in data.items():
            # Never divide by sign-changing or zero observables such as ion heat flux.
            positive = np.all((b > 0) & (c > 0))
            yield {
                "site": site,
                "metric": k,
                "count_C_below_B": int((c < b).sum()),
                "count_C_below_both": int((c < np.minimum(a, b)).sum()),
                "median_paired_C_over_B": f"{np.median(c / b):.7g}" if positive else "",
                "geomean_paired_C_over_B": f"{np.exp(np.mean(np.log(c / b))):.7g}" if positive else "",
            }


def paired(panel):
    fig, grid = plt.subplots(4, 3, figsize=(12.8, 12))
    fig.subplots_adjust(left=0.155, right=0.975, top=0.83, bottom=0.103, wspace=0.26, hspace=0.38)
    fig.text(
        0.035,
        0.954,
        "Does FAFT reproduce Gkeyll across all 16 runs?",
        fontsize=22,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.036,
        0.921,
        "Each dot is one run.  Horizontal: Gkeyll target B.  Vertical: FAFT C or the preceding Gkeyll window A.",
        fontsize=12,
        color=SOFT,
    )
    gray = "#8393a8"
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            markersize=7,
            markerfacecolor=fill,
            markeredgecolor=outline,
            label=label,
        )
        for fill, outline, label in [
            (ORANGE, ORANGE, "FAFT zero-shift XL 1M"),
            ("white", gray, "Earlier Gkeyll"),
        ]
    ]
    handles.append(Line2D([], [], lw=1.2, color=BLUE, label="Exact agreement with Gkeyll B"))
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.028, 0.911),
        ncol=3,
        frameon=False,
        fontsize=11,
        labelcolor=INK,
    )
    for i, (metric, label, factor) in enumerate(METRICS):
        for j, (site, heading) in enumerate(SITES.items()):
            ax = grid[i, j]
            ax.spines[["right", "top"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#a6b6c4")
            ax.tick_params(length=0, pad=5, labelsize=10, colors=SOFT)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce4ec", lw=0.7)
            if i == 0:
                ax.set_title(heading, pad=13, fontsize=13, color=INK, fontweight="bold")
            if j == 0:
                ax.set_ylabel(label, color=INK, fontsize=11, rotation=0, ha="right", va="center")
                ax.yaxis.set_label_coords(-0.17, 0.5)
            table = panel[site][metric] * factor
            a, b, c = table
            margin = np.ptp(table) * 0.07
            lim = (table.min() - margin, table.max() + margin)
            ax.plot(lim, lim, color=BLUE, lw=1.2, zorder=1)
            ax.scatter(b, a, s=31, facecolor="none", edgecolor=gray, lw=1.1, zorder=2)
            ax.scatter(b, c, s=38, facecolor=ORANGE, edgecolor="white", lw=0.5, zorder=3)
            ax.set(xlim=lim, ylim=lim)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MaxNLocator(4))
            ax.set_xlabel(f"FAFT lower in {sum(c < b)}/16 runs", color=SOFT, fontsize=10, labelpad=4)
    fig.text(
        0.035,
        0.022,
        "Below the diagonal: lower than Gkeyll B.  Counts are directional, not a significance test.  Axes vary by panel.",
        color=SOFT,
        fontsize=10,
    )
    fig.savefig(HERE / "fig11-validation.png", dpi=165)
    plt.close(fig)


def extra_profiles():
    for power in (0.1, 0.5, 5.0):
        dest = HERE / "profiles" / f"{power:g}MW"
        for name in ("fig11.csv", "fig11-validity.csv"):
            with (HERE / name).open() as source, (dest / name).open() as expanded:
                expected = [r for r in csv.DictReader(source) if float(r["power_MW"]) == power]
                observed = [r for r in csv.DictReader(expanded) if r["site"]]
            if not expected or observed != expected:
                raise ValueError(f"{power:g} MW: full-grid statistics disagree with reference cutouts")
        draw("fig11.png", "Turbulence across four unseen plasma shapes", F4, power=power)
        draw("fig11-transport.png", "Transport bursts and conductive heat flux", TRANSPORT, power=power)
        draw("fig11-profiles.png", "Mean profiles and radial particle flux", PROFILES, power=power)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="store_true", help="Also draw additional power panels")
    if parser.parse_args().extra:
        extra_profiles()
    with (HERE / "fig11.csv").open() as stream:
        values = matched(list(csv.DictReader(stream)))
    records = list(ratios(values))
    with (HERE / "fig11-ratios.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    draw("fig11-profiles.png", "Mean profiles and radial particle flux", PROFILES)
    paired(values)
