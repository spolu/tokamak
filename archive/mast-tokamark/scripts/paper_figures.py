"""Make paper figures from verified aggregate forecasts, not from cherry-picked shots."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from radial_response import CFG, SEEDS, cases

from tokop.data.source import digest
from tokop.metrics.pulses import band

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

FULL = Path("artifacts/runs/full/campaign")
FOLLOW = Path("artifacts/runs/followup")
OUT = Path("report")
INK = "#172e3b"
BLUE = "#006c7b"
RED = "#b34b28"
GRAY = "#516371"


def read(path):
    return json.loads(path.read_text())


def style():
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "axes.edgecolor": GRAY,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.labelpad": 3,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
            "axes.axisbelow": True,
        }
    )


def title(ax, letter, label):
    ax.set_title(f"({letter})  {label}", loc="left", fontsize=8.6, fontweight="bold", pad=6)


def save(fig, name):
    fig.savefig(OUT / name, metadata={"CreationDate": None, "ModDate": None}, dpi=300)
    plt.close(fig)


def leads():
    info = read(FULL / "summary.json")
    assert info["seeds"] == list(range(17, 27))
    errors = {}
    for name in ["local", "fno12", "xl48"]:
        rows = [read(FULL / f"{name}-{s}/scores.json") for s in info["seeds"]]
        np.testing.assert_allclose(
            [r["report"]["nrmse"] for r in rows],
            info["report"]["nrmse_by_seed"][name],
            rtol=0,
            atol=1e-10,
        )
        values = np.array([r["slices"]["by_lead"]["rmse"] for r in rows])
        assert values.shape == (10, 10, 2) and np.isfinite(values).all()
        errors[name] = values.mean(0)
    fig, axes = plt.subplots(1, 2, figsize=(6.93, 2.1))
    fig.subplots_adjust(left=0.085, right=0.983, bottom=0.22, top=0.835, wspace=0.22)
    x = np.arange(5, 51, 5)
    for i, ax in enumerate(axes):
        title(ax, "ab"[i], ["Electron temperature", "Electron density"][i])
        ax.grid(axis="y", color="#dce1e4", lw=0.48)
        ax.axhline(0, color=GRAY, lw=0.65)
        for k, c, marker, ls, label in [
            ("xl48", BLUE, "o", "-", "XL48"),
            ("fno12", RED, "s", "--", "FNO12"),
        ]:
            delta = 100 * (1 - errors[k][:, i] / errors["local"][:, i])
            ax.plot(
                x,
                delta,
                color=c,
                marker=marker,
                ms=3.1,
                markeredgewidth=0.8,
                markerfacecolor=c if ls == "-" else "white",
                lw=1.35,
                linestyle=ls,
                label=label,
            )
        ax.set(
            xlim=(3.8, 51.2),
            xticks=[5, 10, 20, 30, 40, 50],
            xlabel="Forecast lead (ms)",
            ylim=(-2.7, 10.6),
            yticks=[-2, 0, 2, 4, 6, 8, 10],
        )
    axes[0].set_ylabel("RMSE reduction (%)")
    axes[0].legend(loc="upper left", handlelength=2, labelspacing=0.3, fontsize=7.6, borderpad=0.22)
    save(fig, "lead-errors.pdf")


def temperature_scale():
    return LinearSegmentedColormap.from_list(
        "rise",
        [
            (0.0, "#b9dbe9"),
            (25 / 450, "#f7f8f3"),
            (0.32, "#f1cb79"),
            (0.56, "#d8783d"),
            (0.80, "#9b3321"),
            (1.0, "#512036"),
        ],
    )


def reach():
    """Connect the receptive field of one update to the matched-capacity result."""
    scores = read(Path("artifacts/followup/01-scores.json"))
    assert scores["seeds"] == list(range(17, 27))
    fig, ax = plt.subplots(figsize=(6.93, 1.24))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 1), ylim=(-0.5, 3.52))
    ax.axis("off")
    for x, label, align in [
        (0.002, "Spatial operator", "left"),
        (0.5, "Input positions in reach (one step)", "center"),
        (0.997, "NRMSE ± seed SD", "right"),
    ]:
        ax.text(x, 3.05, label, ha=align, va="center", weight="bold", fontsize=9)
    ax.axhline(2.57, color="#a8b5bd", lw=0.6)
    cells = np.arange(120)
    x = np.linspace(0.247, 0.753, len(cells))
    center = 59
    for y, model, name, radius in [
        (2, "stencil91", "Local stencil", 4),
        (1, "dilated91", "Dilated stencil", 15),
        (0, "wide24", "Fourier (Wide24)", 119),
    ]:
        row = scores["models"][model]["report"]
        assert row["shots"] == 1257 and len(row["by_seed"]) == 10
        np.testing.assert_allclose(
            [row["mean"], row["sd"]], [np.mean(row["by_seed"]), np.std(row["by_seed"], ddof=1)]
        )
        ax.text(0.002, y, name, va="center", fontsize=9)
        colors = np.where(np.abs(cells - center) <= radius, BLUE, "#dce4e8")
        ax.vlines(x, y - 0.215, y + 0.215, color=colors, lw=1.6)
        ax.scatter(x[center], y, color="#ef900e", edgecolor="white", s=32, lw=0.6, zorder=3)
        ax.text(0.997, y, f"{row['mean']:.5f} ± {row['sd']:.5f}", ha="right", va="center", fontsize=9)
    save(fig, "spatial-reach.pdf")


def beam_traces():
    """Average over the same 72 measured bands, then over five matched Wide24 seeds."""
    scores = read(Path("artifacts/next/06-scores.json"))
    seeds = scores["seeds"]
    assert seeds == SEEDS[:5] == list(range(17, 22))
    w, history = cases("sustained")
    assert len(w.shot_id) == len(np.unique(w.shot_id)) == 72

    def rise(temp):
        measured = np.where(w.target_mask[..., 0], temp, np.nan)
        return band(measured, w.channel_coords[0], CFG) - history.mean(1)[:, None]

    observed = rise(w.target_y[..., 0])
    with np.load(FOLLOW / "response-sustained-wide24.npz") as archive:
        np.testing.assert_array_equal(w.shot_id, archive["ids"])
        replay = rise(archive["pred"][: len(seeds)])

    restricted = []
    row = scores["models"]["nobeamwide24"]
    for seed, sha in zip(seeds, row["prediction_sha256"], strict=True):
        folder = FOLLOW.parent / "next/actuator/campaign" / f"nobeamwide24-{seed}"
        layout = read(folder / "scores.json")["layout"]
        assert layout == [["report", 12570], ["isolated", 2], ["sustained", 72]]
        assert digest(folder / "pred.npy") == sha
        pred = np.load(folder / "pred.npy", mmap_mode="r")
        assert pred.shape == (sum(n for _, n in layout), 10, 120, 2)
        restricted.append(rise(pred[-len(w.shot_id) :, ..., 0]))
    restricted = np.stack(restricted)
    for name, curves in [("nobeamwide24", restricted), ("replaywide24", replay)]:
        assert curves.shape == (5, 72, 10) and np.isfinite(curves).all()
        # The replay archive is a CPU reconstruction of the saved GPU fits.
        peak_error = np.abs(curves.max(-1) - observed.max(-1)).mean(-1)
        np.testing.assert_allclose(
            peak_error, scores["models"][name]["peak_eV"]["by_seed"], atol=0.001, rtol=0
        )
    return observed.mean(0), replay.mean((0, 1)), restricted.mean((0, 1))


def beam_onset():
    observed, replay, restricted = beam_traces()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.93, 2.45))
    fig.subplots_adjust(left=0.072, right=0.982, bottom=0.2, top=0.855, wspace=0.36)
    title(left, "a", "Measured temperature rise (eV)")
    with np.load(FOLLOW / "native-maps.npz") as grid:
        values = grid["truth"]
        np.testing.assert_array_equal(np.isfinite(values), grid["support"] >= CFG["min_shots"])
        assert values.shape == (10, 120) and np.isfinite(values).sum() == 1156
    heat = temperature_scale()
    heat.set_bad("#cfd4d9")
    image = left.imshow(
        values,
        cmap=heat,
        norm=Normalize(-25, 425),
        origin="lower",
        extent=(0.295, 1.495, 0.5, 10.5),
        aspect="auto",
        interpolation="nearest",
    )
    left.axvline(CFG["test_R_m"], color=INK, ls="--", lw=1)
    left.set(
        xlabel="Major radius (m)",
        xticks=[0.4, 0.6, 0.8, 1, 1.2, 1.4],
        ylabel="Frame after onset",
        yticks=[1, 4, 7, 10],
    )
    cb = fig.colorbar(image, ax=left, fraction=0.05, pad=0.035, ticks=range(0, 401, 100))
    cb.ax.tick_params(labelsize=7.5, pad=2)
    cb.outline.set_linewidth(0.45)

    title(right, "b", "Mean rise at 1.15 m")
    right.grid(axis="y", color="#dce1e4", lw=0.5)
    frames = np.arange(1, 11)
    right.plot(frames, observed, "o-", color=INK, ms=3.5, lw=1.5, label="Measured")
    right.plot(frames, replay, "--", color=BLUE, lw=1.65, label="With beam record")
    right.plot(frames, restricted, "s-", color=RED, ms=3, mfc="white", lw=1.4, label="Without it")
    right.set(
        xlim=(0.8, 10.2),
        xticks=[1, 4, 7, 10],
        xlabel="Frame after onset",
        ylim=(0, 380),
        yticks=range(0, 351, 100),
        ylabel="Temperature rise (eV)",
    )
    right.legend(loc="upper left", fontsize=7.5, borderpad=0, labelspacing=0.32, handlelength=2)
    save(fig, "beam-onset.pdf")


def response():
    stats = read(Path("artifacts/followup/02-bands.json"))
    assert len(stats["models"]) == 6
    assert stats["seeds"] == list(range(17, 27))
    table = stats["bands"]
    assert table["115"]["eligible"] == 72
    fig, axs = plt.subplots(2, 2, figsize=(6.93, 3.98))
    fig.subplots_adjust(left=0.088, right=0.948, top=0.92, bottom=0.114, hspace=0.64, wspace=0.256)
    heat = temperature_scale()
    diff = LinearSegmentedColormap.from_list(
        "error", ["#114470", "#248aa1", "#a5d6d5", "#fbfaf7", "#f2bb86", "#c55833", "#762620"]
    )
    with np.load(FOLLOW / "native-maps.npz") as grid:
        for i, (k, cmap, norm, label, ticks) in enumerate(
            [
                (
                    "truth",
                    heat,
                    Normalize(-25, 425),
                    "Observed temperature rise (eV)",
                    [0, 100, 200, 300, 400],
                ),
                (
                    "xl48_diff",
                    diff,
                    Normalize(-55, 55),
                    "XL48 − Local: MAE (eV)",
                    [-50, -25, 0, 25, 50],
                ),
            ]
        ):
            ax = axs[0, i]
            v = grid[k]
            np.testing.assert_array_equal(np.isfinite(v), grid["support"] >= 10)
            assert v.shape == (10, 120) and np.nanmin(v) >= norm.vmin and np.nanmax(v) <= norm.vmax
            cmap.set_bad("#cfd4d9")
            a = ax.imshow(
                v,
                cmap=cmap,
                norm=norm,
                origin="lower",
                extent=(0.295, 1.495, 0.5, 10.5),
                aspect="auto",
                interpolation="nearest",
            )
            ax.set(yticks=[1, 4, 7, 10], ylabel="Frame")
            title(ax, "ab"[i], label)
            cb = fig.colorbar(a, ax=ax, fraction=0.04, pad=0.035, ticks=ticks, aspect=20)
            cb.ax.tick_params(labelsize=7, pad=2)
            cb.outline.set_linewidth(0.45)
    for j, (key, label) in enumerate(
        [("peak", "Peak MAE difference (eV)"), ("arrival", "Arrival MAE difference (ms)")]
    ):
        ax = axs[1, j]
        rows = [
            (int(cm) / 100, r["3"]["contrasts"]["xl48-local"][key])
            for cm, r in table.items()
            if "3" in r
        ]
        rows = sorted((x, t) for x, t in rows if "delta" in t)
        assert len(rows) == (22 if j == 0 else 16)
        x = np.array([x for x, _ in rows])
        y = np.array([t["delta"] for _, t in rows])
        bounds = np.array([t["ci95"] for _, t in rows])
        ax.axhline(0, lw=0.7, color=GRAY)
        ax.grid(axis="y", color="#e2e7e9", lw=0.45)
        ax.errorbar(
            x,
            y,
            yerr=[y - bounds[:, 0], bounds[:, 1] - y],
            fmt="o",
            ms=2.7,
            elinewidth=0.83,
            capsize=1.3,
            capthick=0.7,
            color=BLUE,
            ecolor=BLUE,
        )
        ax.scatter(
            x[x == 1.15],
            y[x == 1.15],
            color=RED,
            marker="D",
            s=18,
            linewidths=0.5,
            edgecolors="white",
            zorder=6,
        )
        ax.set_ylim(min(bounds[:, 0]) - 0.05 * np.ptp(bounds), max(bounds[:, 1]) + 0.05 * np.ptp(bounds))
        title(ax, "cd"[j], label)
    for ax in axs.flat:
        ax.set(xticks=[0.4, 0.6, 0.8, 1, 1.2, 1.4], xlim=(0.295, 1.495), xlabel="Major radius (m)")
        ax.axvline(1.15, ls=(0, (3, 2)), lw=0.78, color="#323a40", zorder=1)
    save(fig, "heating-response.pdf")


def spatial_comparison():
    """Keep variability between trained seeds separate from shot bootstrap intervals."""
    results = read(Path("artifacts/m/M-1-scores.json"))
    contrasts = results["paired"]
    seeds = results["seeds"]
    assert seeds == list(range(17, 22))
    values = np.array(contrasts["report"]["D-C"]["delta_by_seed"])
    np.testing.assert_allclose(
        values,
        np.subtract(*(results["models"][k]["report"]["by_seed"] for k in ("D", "C"))),
        rtol=0,
        atol=1e-12,
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.93, 2.1))
    fig.subplots_adjust(left=0.068, right=0.976, bottom=0.228, top=0.847, wspace=0.61)
    title(left, "a", "Matched training seeds")
    title(right, "b", "Paired shot intervals")
    for ax in (left, right):
        ax.axvline(0, color=GRAY, lw=0.8, ls=(0, (3, 2)))
        ax.grid(axis="x", lw=0.4, color="#d8e0e6")
        ax.tick_params(axis="y", length=0, pad=4)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("D − C, thousandths of NRMSE")
    for y, v in enumerate(1000 * values):
        color = BLUE if v < 0 else RED
        left.plot([0, v], [y, y], color=color, lw=1.6)
        left.scatter(v, y, s=23, facecolor=color, edgecolor="white", linewidth=0.5, zorder=3)
    left.set(
        yticks=range(5),
        yticklabels=seeds,
        xlim=(-8.75, 8.75),
        xticks=[-8, -4, 0, 4, 8],
        ylim=(4.6, -0.6),
    )
    labels = {
        "report": "All windows",
        "observed": "Observed origin",
        "complete": "Full history",
        "before_cut": "First before cut",
        "at_or_after_cut": "First at/after cut",
    }
    for i, metric in enumerate(labels):
        pair = contrasts[metric]["D-C"]
        x = 1000 * pair["delta"]
        lo, hi = np.array(pair["ci95"]) * 1000
        right.errorbar(
            x,
            i,
            xerr=[[x - lo], [hi - x]],
            color=INK if i == 0 else BLUE,
            capsize=2.3,
            fmt="D" if i == 0 else "o",
            markersize=4,
            lw=1.1,
        )
    right.set(
        yticks=range(5),
        yticklabels=list(labels.values()),
        xlim=(-1.1, 2.45),
        xticks=[-1, 0, 1, 2],
        ylim=(4.6, -0.6),
    )
    save(fig, "spatial-comparison.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--supplement", action="store_true", help="Regenerate earlier detailed plots")
    args = parser.parse_args()
    style()
    if args.supplement:
        leads()
        response()
        spatial_comparison()
    else:
        reach()
        beam_onset()
