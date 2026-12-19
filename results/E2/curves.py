"""Render the H=1 comparisons and Axial-T scaling by estimated FLOPs and measured time.

uv run --no-project --with matplotlib==3.11.2 results/E2/curves.py
"""

import csv
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
INK, MUTED = "#14283d", "#52667b"
MODELS = {
    "reference": ("Axial-T · 3.62M", INK),
    "small": ("Axial-T · 0.92M", "#ba5320"),
    "large": ("Axial-T · 9.96M", "#0a7698"),
    "xl": ("Axial-T · 28.64M", "#9c3d82"),
    "local": ("Local-T", "#b54722"),
    "fno": ("FNO-T", "#6946a8"),
    "afno": ("AFNO-T", "#a37b0c"),
    "faft-zero": ("FAFT zero-shift", "#2985c3"),
    "faft": ("FAFT", "#007b5d"),
}
AXIAL = {
    "small": ("S", 96, 924_648),
    "reference": ("M", 192, 3_618_696),
    "large": ("L", 320, 9_963_272),
    "xl": ("XL", 544, 28_635_688),
}
AXES = {
    "examples": ("Sampled next-frame targets", [4, 8, 16, 32, 60, 100, 200]),
    "minutes": ("Training GPU-minutes", [0.5, 1, 2, 4, 8, 15, 30, 60, 120]),
    "pflop": (
        "Cumulative training compute (PFLOP)",
        [0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 400],
    ),
}
PANELS = (
    ("Axial-T width", list(AXIAL)),
    ("Spatial mixer", ["reference", "local", "fno", "afno", "faft-zero", "faft"]),
)
METRICS = [
    ("loss", "Reset · +2 µs"),
    ("h4_loss", "Mean of four free steps"),
    ("lead_4", "Fourth prediction · +8 µs"),
]


def training_flops(width):
    """Useful matmul FLOPs per target, as in E1/scans_partial.py, at C=4 and H=1."""
    patches, frames, depth = 18 * 12 * 8, 4, 6
    # Two FLOPs per MAC. Raw encoders need forward and weight gradients only.
    inputs = 4 * width * (frames * 72 + 91)
    # Four QKV/output calls (spatial weights shared, not their execution) and a 4× MLP.
    projections = (4 * 4 + 2 * 4) * width**2
    # QK and AV over three spatial axes and the causal temporal triangle.
    attention = width * (2 * (18 + 12 + 8) + frames + 1)
    # Forward and both gradients. Only the last frame passes through the decoder.
    blocks = 6 * depth * frames * (projections + attention)
    return patches * (inputs + blocks + 6 * width * 72)


def load(path):
    groups = {name: {"monitor": {}, "full": {}} for name in MODELS}
    with path.open() as f:
        for r in csv.DictReader(f):
            x = int(r["examples"])
            if x != 4 * int(r["step"]) or x % 4000 or not 0 <= x <= 200000:
                raise ValueError("Not a batch-four checkpoint")
            bucket = groups[r["job"]][r["scope"]]
            if x in bucket:
                raise ValueError("Duplicate measurement")
            q = {"minutes": float(r["training_s"]) / 60, "examples": x / 1000}
            if r["job"] in AXIAL:
                _, width, parameters = AXIAL[r["job"]]
                if int(r["parameters"]) != parameters:
                    raise ValueError("Wrong model for compute estimate")
                q["pflop"] = x * training_flops(width) / 1e15
            if x and not q["minutes"] > 0:
                raise ValueError("Missing GPU time")
            for k in ("valid", "train"):
                q[k + "_loss"] = float(r[k + "_loss"])
                if k == "train" and r["scope"] == "full":
                    if r[k + "_h4_loss"] or r[k + "_lead_4"]:
                        raise ValueError("Unexpected full train rollout")
                    continue
                leads = [float(r[f"{k}_lead_{i}"]) for i in range(1, 5)]
                q[k + "_lead_4"] = leads[-1]
                q[k + "_h4_loss"] = float(r[k + "_h4_loss"])
                if not math.isclose(sum(leads) / 4, q[k + "_h4_loss"], rel_tol=1e-10):
                    raise ValueError("Inconsistent leads")
            if not all(
                math.isfinite(v) and v > 0 for k, v in q.items() if k.startswith(("valid", "train"))
            ):
                raise ValueError("Invalid score")
            bucket[x] = q
    for g in groups.values():
        mon = g["monitor"]
        if list(mon) != list(range(0, max(mon) + 1, 4000)) or len(mon) < 2:
            raise ValueError("Missing monitor")
        if any(mon[k]["minutes"] <= mon[k - 4000]["minutes"] for k in mon if k):
            raise ValueError("Non-monotonic training time")
        for n, q in g["full"].items():
            if n not in (40000, 100000, 200000) or mon[n]["minutes"] != q["minutes"]:
                raise ValueError("Invalid full measurement")
    return groups


def render(groups, chart, filename):
    scaling = chart == "axial-compute"
    if scaling:
        title = "Axial-T   /   Training compute"
        panels = [
            ("Estimated FLOPs", list(AXIAL), "pflop"),
            ("Measured time", list(AXIAL), "minutes"),
        ]
    else:
        title = "E2   /   " + ("H100 training time" if chart == "minutes" else "Training examples")
        panels = [(label, names, chart) for label, names in PANELS]
    all_trained = all(200000 in g["monitor"] for g in groups.values())
    if all_trained and 200000 not in groups["xl"]["full"]:
        status = "200k trained   ·   XL final score: monitor only"
    elif all(200000 in g["full"] for g in groups.values()):
        status = "200k completed"
    else:
        status = "Interim   ·   curves end at last score"
    fig, axes = plt.subplots(2, 3, figsize=(16, 10.6))
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.115, top=0.78, hspace=0.61, wspace=0.24)
    fig.text(0.035, 0.937, title, color=INK, fontsize=23, weight="bold")
    fig.text(
        0.965,
        0.942,
        status,
        ha="right",
        color=MUTED,
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.036,
        0.896,
        "Four input frames   ·   Batch 4   ·   H=1 training only   ·   Same ordered targets   ·   Standardized MSE, lower is better",
        fontsize=13,
        color=MUTED,
    )
    for i, (label, names, view) in enumerate(panels):
        y = 0.839 - i * 0.397
        fig.text(0.035, y, label, fontsize=16, weight="bold", color=INK)
        legend = []
        for name in names:
            caption, color = MODELS[name]
            if scaling:
                size, _, params = AXIAL[name]
                seen = max(groups[name]["monitor"]) // 1000
                caption = f"{size} · {params / 1e6:.2f}M · {seen}k targets"
            legend.append(Line2D([], [], lw=3, color=color, label=caption))
        fig.legend(
            handles=legend,
            loc="center left",
            bbox_to_anchor=(0.215, y + 0.006),
            ncol=len(legend),
            frameon=False,
            labelcolor=INK,
            fontsize=11.6,
            columnspacing=1.5,
        )
        for ax, (metric, heading) in zip(axes[i], METRICS, strict=True):
            ax.set_title(heading, loc="left", size=13, color=INK, pad=10)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_axisbelow(True)
            ax.grid(color="#dfe6ec", lw=0.8)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=10)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            if view == "examples":
                shared = min(max(groups[n]["monitor"]) for n in names)
                if shared < 200000:
                    ax.axvline(shared / 1000, color="#98aabc", lw=1, ls=":", zorder=0.3)
            xs, ys = [], []
            for name in names:
                g = groups[name]
                c = MODELS[name][1]
                mon = [row for n, row in g["monitor"].items() if n]
                x = [row[view] for row in mon]
                xs += x
                for split, ls, lw, alpha in [
                    ("train", (0, (4, 2)), 1.15, 0.68),
                    ("valid", "-", 2.05, 1),
                ]:
                    vals = [row[split + "_" + metric] for row in mon]
                    ys += vals
                    ax.plot(x, vals, color=c, lw=lw, ls=ls, alpha=alpha)
                for row in g["full"].values():
                    val = row["valid_" + metric]
                    ys.append(val)
                    ax.plot(row[view], val, "o", mfc="white", mec=c, ms=6, mew=1.55, zorder=4)
            lo, hi = min(xs) * 0.88, max(xs) * 1.12
            ax.set_xlim(lo, hi)
            xlabel, ticks = AXES[view]
            ticks = [t for t in ticks if lo <= t <= hi]
            ax.set_xticks(ticks, labels=[f"{t}k" if view == "examples" else str(t) for t in ticks])
            ax.set_xlabel(xlabel, color=MUTED, labelpad=7, size=11)
            lo, hi = min(ys) * 0.9, max(ys) * 1.10
            ax.set_ylim(lo, hi)
            ticks = [
                v / 100
                for v in (
                    0.5,
                    0.75,
                    1,
                    1.25,
                    1.5,
                    2,
                    2.5,
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    9,
                    10,
                    12,
                    14,
                    16,
                    18,
                    20,
                    25,
                    30,
                    40,
                )
                if lo <= v / 100 <= hi
            ]
            ticks = ticks[:: max(1, math.ceil(len(ticks) / 8))]
            ax.set_yticks(ticks, labels=[f"{t:g}" for t in ticks])
    fig.text(
        0.035,
        0.054,
        "Solid: validation. Dashed: train. Lines use fixed windows; hollow circles use the full validation panel. Both axes logarithmic. No extrapolation.",
        fontsize=11.5,
        color=MUTED,
    )
    if scaling:
        note = "Top: estimated forward + backward matrix FLOPs. Bottom: training only, excluding scoring and transfers. H100 SXM for S, L, XL; H100 PCIe for M."
    elif chart == "minutes":
        note = "H100 SXM for new fits, PCIe for the reused 3.62M Axial-T. Training time excludes scoring and transfers. Hardware differs; do not infer architecture-only speedups."
    else:
        note = "Full reset: 12,144 origins. Four-step: 12,096 origins. Dotted lines, where present, indicate the last checkpoint common to every curve in that row."
    fig.text(0.035, 0.025, note, fontsize=11.1, color=MUTED)
    fig.savefig(filename, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    data = load(HERE / "losses.csv")
    for chart in ("examples", "minutes", "axial-compute"):
        render(data, chart, HERE / f"{chart}.png")
