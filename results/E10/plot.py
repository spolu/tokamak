"""Rebuild both figures from public aggregate diagnostics only."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
INK = "#162e44"
MUTED = "#506575"
GRAY = "#92a9ba"
TEAL = "#007d75"
RUST = "#c84e21"
BLUE = "#2563a6"


def frame(ax, title, caption, axis="x"):
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=28)
    ax.text(0, 1.035, caption, transform=ax.transAxes, fontsize=10, color=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    if axis:
        ax.grid(axis=axis, color="#e0e8ed", lw=0.85)
    ax.tick_params(length=0, pad=5)


def save(fig, name, footer):
    fig.text(0.06, 0.025, footer, color=MUTED, fontsize=9.6)
    fig.savefig(HERE / (name + ".png"), dpi=165, facecolor="white")
    plt.close(fig)


def mechanism(data):
    fig, ((ax, bx), (cx, dx)) = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.subplots_adjust(left=0.105, right=0.97, bottom=0.132, top=0.888, wspace=0.31, hspace=0.57)
    frame(
        ax,
        "A   Which inputs changed most?",
        "Encoder change for a unit patch contrast (L2 norm)",
        None,
    )
    order = [0, 4, 2, 1, 6, 5, 3, 7]
    s = np.array(data["weights"]["h1"]["update"]["gain"])[:, order]
    ax.imshow(s, aspect="auto", cmap="Blues", vmin=0, vmax=0.83)
    for (j, i), v in np.ndenumerate(s):
        ax.text(
            i,
            j,
            f"{v:.2f}",
            fontsize=9.1,
            color="white" if v > 0.47 else INK,
            va="center",
            ha="center",
        )
    ax.set_xticks(range(8), [data["contrasts"][k] for k in order])
    ax.set_yticks(
        range(9), ["e M0", "i M0", "e M1", "i M1", "e M2∥", "i M2∥", "e M2⊥", "i M2⊥", "φ"]
    )
    ax.add_patch(mpl.patches.Rectangle((0.5, 7.5), 2, 1, ec=RUST, fc="none", lw=2.2, clip_on=False))
    frame(
        bx,
        "B   Does density follow E×B drift?",
        "Cosine with signed E×B template · interior electron density",
    )
    models = data["discovery"]["models"]
    names = ["h1", "warm", "scratch", "initial"]
    y = np.arange(4)
    for axis, off, color, label in [
        ("x", -0.16, TEAL, "Radial φ drive"),
        ("y", 0.16, BLUE, "Binormal φ drive"),
    ]:
        values = [models[k]["measurements"][axis]["mean"][0][0][1] for k in names]
        bx.barh(y + off, values, height=0.27, color=color, label=label)
        for j, v in enumerate(values):
            bx.text(
                max(v, 0) + 0.017,
                j + off,
                f"{v:.2f}" if abs(v) > 0.005 else "0.00",
                va="center",
                fontsize=9,
            )
    bx.set_yticks(y, ["H=1", "H=1 → 4", "Direct H=4", "Initial"])
    bx.axvline(0, color=MUTED, lw=0.8)
    bx.set_xlim(-0.09, 0.86)
    bx.set_ylim(4.05, -0.55)
    bx.legend(ncol=2, loc="lower center", fontsize=9.1, frameon=False, borderpad=0)
    frame(
        cx,
        "C   The previous frame opposes the latest",
        "Response to a radial φ drive at one lag · ticks span eight runs",
        "y",
    )
    z = np.array(data["trace"]["per_run_lags"])
    v = z.mean(0)
    x = 2 * np.arange(8)
    cx.bar(x, v, width=1.32, color=[TEAL] + [RUST] * 7)
    cx.vlines(x, z.min(0), z.max(0), color=INK, lw=1.25)
    cx.axhline(0, color=MUTED, lw=0.8)
    cx.set(
        xticks=x,
        xlabel="Age of input (µs)",
        ylabel="Gain relative to E×B shift",
        ylim=(-0.72, 1.68),
    )
    cx.text(1.0, 1.18, f"{v[0]:+.3f}", color=TEAL, fontweight="bold")
    cx.text(3.0, -0.52, f"{v[1]:+.3f}", color=RUST, fontweight="bold")
    cx.text(6, 1.18, f"All lags: {v.sum():+.3f}", color=INK)
    frame(
        dx,
        "D   Three heads carry that correction",
        "Block history in 90 matched head groups · one new start per run",
        "both",
    )
    h = data["check"]["head_cuts"]
    gain = np.array(h["gain"])
    mse = np.array(h["mse"])
    x = 100 * (1 - gain / gain[0])
    y = mse / mse[0]
    i = h["index"]
    dx.scatter(x[1:], y[1:], s=28, c=GRAY, alpha=0.86, edgecolor="white", lw=0.4)
    dx.scatter(x[i], y[i], s=90, c=RUST, ec="white", zorder=4)
    dx.annotate(
        "Heads 1.3, 2.5, 2.6",
        xy=(x[i], y[i]),
        xytext=(62, 2.77),
        ha="right",
        color=RUST,
        fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": RUST},
    )
    dx.axhline(1, lw=0.8, color=MUTED)
    dx.set(
        xlim=(-2, 80),
        ylim=(0.88, 2.97),
        xlabel="Reduction in prior-frame response (%)",
        ylabel="All-field MSE / intact MSE",
    )
    save(
        fig,
        "mechanism",
        "E10  /  Axial-T  ·  +2 µs  ·  eight training runs, one geometry group. B–C: 32 discovery windows. D: eight different windows, same runs.",
    )


def skills(data):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.7), width_ratios=(1.03, 1))
    fig.subplots_adjust(left=0.164, right=0.973, bottom=0.22, top=0.785, wspace=0.33)
    frame(
        ax,
        "A   The lag weights fail as a drift law",
        "Interior electron-density fluctuation MSE · 3,582 origins",
    )
    d = data["followup"]["by_run"]
    keys = ["reversed", "copy", "kernel", "zero", "unit_kernel", "instant"]
    v = [np.mean(d[k], axis=0)[0] for k in keys]
    y = np.arange(len(keys))
    ax.barh(y, v, height=0.64, color=[RUST, GRAY, BLUE, GRAY, BLUE, TEAL])
    for j, value in enumerate(v):
        ax.text(value + 0.001, j, f"{value:.4f}", va="center", fontsize=9.5)
    ax.set_yticks(
        y,
        [
            "Reverse drift",
            "Persistence",
            "Network lag weights",
            "Zero fluctuation",
            "Weights, unit sum",
            "Instant E×B",
        ],
    )
    ax.invert_yaxis()
    ax.set(xlim=(0, 0.085), xlabel="MSE in standardized units  ·  lower is better")
    frame(
        bx,
        "B   Patch alignment matters",
        "All-field MSE reduction · two forecasts · 256 origins",
        "y",
    )
    p = data["parity"]
    x = np.arange(len(p["runs"]))
    for label, key, color, off in [
        ("Shift 1 cell", "average1", TEAL, -0.17),
        ("Shift 2 cells", "average2", BLUE, 0.17),
    ]:
        rel = 100 * (1 - np.array(p[key]["mse"]) / p["intact"]["mse"])
        bx.bar(x + off, rel, width=0.33, color=color, label=label)
        bx.scatter(x + off, rel, color=color, s=15)
    bx.set_xticks(x, [k[-3:] for k in p["runs"]])
    bx.set(ylim=(-0.55, 9.3), ylabel="Reduction (%)", xlabel="Pilot run ID (last three digits)")
    bx.axhline(0, color=GRAY, lw=0.7)
    bx.legend(loc="upper center", ncol=2, frameon=False, fontsize=9.5)
    save(
        fig,
        "checks",
        "E10  /  Training pilots only. A: periodic translation using the binormal-mean potential. B: undo the shift before averaging; two model calls per forecast.",
    )


if __name__ == "__main__":
    mpl.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.labelpad": 7,
            "font.size": 10,
        }
    )
    data = json.loads((HERE / "pilot.json").read_bytes())
    mechanism(data)
    skills(data)
