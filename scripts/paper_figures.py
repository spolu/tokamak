"""Make paper figures from verified aggregate forecasts, not from cherry-picked shots."""

import json
from pathlib import Path

import matplotlib
import numpy as np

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


def response():
    stats = read(Path("artifacts/followup/02-bands.json"))
    assert len(stats["models"]) == 6
    assert stats["seeds"] == list(range(17, 27))
    table = stats["bands"]
    assert table["115"]["eligible"] == 72
    fig, axs = plt.subplots(2, 2, figsize=(6.93, 3.98))
    fig.subplots_adjust(left=0.088, right=0.948, top=0.92, bottom=0.114, hspace=0.64, wspace=0.256)
    heat = LinearSegmentedColormap.from_list(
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


if __name__ == "__main__":
    style()
    leads()
    response()
