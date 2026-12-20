"""FAFT zero-shift big run · uv run --no-project --with matplotlib==3.11.2 results/E2d/big/curves.py"""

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
    "m": (3_615_240, "#0b658f"),
    "l": (9_711_752, "#00815f"),
    "xl": (28_049_704, "#a7367a"),
}
METRICS = [
    ("loss", "Reset · +2 µs"),
    ("h4_loss", "Mean of four free steps"),
    ("lead_4", "Fourth prediction · +8 µs"),
]


def load(path, *, budget=1_000_000):
    if budget not in (400_000, 1_000_000):
        raise ValueError("Unknown target schedule")
    steps = budget // 4
    warmup = steps // 50
    data = {}
    rates = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            job = r["job"]
            n = int(r["examples"])
            if (
                int(r["parameters"]) != MODELS[job][0]
                or n != 4 * int(r["step"])
                or n % 10000
                or not 0 <= n <= budget
            ):
                raise ValueError("Wrong model, batch or checkpoint interval")
            g = data.setdefault(job, {"monitor": {}, "full": {}})
            if n in g[r["scope"]] or (r["scope"] == "full" and (not n or n % 100000)):
                raise ValueError("Duplicate or off-schedule score")
            step = n // 4
            if step <= warmup:
                multiplier = step / warmup
            else:
                progress = (step - warmup) / (steps - warmup)
                multiplier = 0.1 + 0.45 * (1 + math.cos(math.pi * progress))
            if rates.setdefault(n, r["lr"]) != r["lr"] or not math.isclose(
                float(r["lr"]), 0.0003 * multiplier, rel_tol=1e-10
            ):
                raise ValueError("Learning rate does not match the target schedule")
            q = {"targets": n / 1000, "minutes": float(r["training_s"]) / 60}
            for k in ("train", "valid"):
                q[k + "_loss"] = float(r[k + "_loss"])
                if k == "train" and r["scope"] == "full":
                    if r[k + "_h4_loss"] or r[k + "_lead_4"]:
                        raise ValueError("Full training rollout not scheduled")
                    continue
                leads = [float(r[f"{k}_lead_{i}"]) for i in range(1, 5)]
                q[k + "_h4_loss"] = float(r[k + "_h4_loss"])
                q[k + "_lead_4"] = leads[3]
                if not math.isclose(sum(leads) / 4, q[k + "_h4_loss"], rel_tol=1e-10):
                    raise ValueError("Four-step mean mismatch")
            if n and not all(math.isfinite(x) and x > 0 for x in q.values()):
                raise ValueError("Bad observation")
            g[r["scope"]][n] = q
    for g in data.values():
        mon = g["monitor"]
        if list(mon) != list(range(0, max(mon) + 1, 10000)) or len(mon) < 2:
            raise ValueError("Incomplete monitor series")
        if any(mon[k]["minutes"] <= mon[k - 10000]["minutes"] for k in mon if k):
            raise ValueError("Nonmonotonic compute")
        if any(mon[k]["minutes"] != v["minutes"] for k, v in g["full"].items()):
            raise ValueError("Full/monitor checkpoint mismatch")
    return data


def plot(data, path, *, title="Million-target schedule"):
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 9.3), sharey="col")
    fig.subplots_adjust(left=0.064, right=0.97, top=0.784, bottom=0.14, wspace=0.20, hspace=0.39)
    fig.text(
        0.035,
        0.925,
        f"FAFT zero-shift   /   {title}",
        color=INK,
        fontsize=22,
        weight="bold",
    )
    fig.text(0.97, 0.931, "C = 4    ·    B = 4    ·    H = 1", color=MUTED, fontsize=14, ha="right")
    handles = []
    for key, (params, color) in MODELS.items():
        if key not in data:
            continue
        n = max(data[key]["monitor"]) // 1000
        count = "1M" if n == 1000 else f"{n}k"
        label = f"{key.upper()} · {params / 1e6:.2f}M parameters · {count} targets"
        handles.append(Line2D([], [], color=color, lw=3, label=label))
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.027, 0.864),
        ncol=len(handles),
        frameon=False,
        labelcolor=INK,
        fontsize=12,
    )
    for i, (axis, xlabel) in enumerate(
        (("targets", "Sampled targets"), ("minutes", "Training GPU-minutes"))
    ):
        for ax, (metric, head) in zip(axes[i], METRICS, strict=True):
            if i == 0:
                ax.set_title(head, loc="left", color=INK, fontsize=14, pad=12)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.grid(color="#dfe6ec", lw=0.8)
            ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10, labelleft=True)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            times = []
            losses = []
            for key, group in data.items():
                c = MODELS[key][1]
                mon = [v for n, v in group["monitor"].items() if n]
                x = [v[axis] for v in mon]
                times.extend(x)
                for split, ls, lw in (("train", "--", 1.4), ("valid", "-", 2.3)):
                    y = [r[split + "_" + metric] for r in mon]
                    losses.extend(y)
                    ax.plot(x, y, ls, color=c, lw=lw, alpha=0.72 if split == "train" else 1)
                for row in group["full"].values():
                    y = row["valid_" + metric]
                    losses.append(y)
                    ax.plot(row[axis], y, "o", mec=c, mfc="white", ms=7, mew=1.8, zorder=4)
            lo, hi = min(times) * 0.92, max(times) * 1.09
            ticks = (
                [10, 20, 40, 100, 200, 400, 1000]
                if axis == "targets"
                else [2, 4, 8, 15, 30, 60, 120, 240, 480, 960]
            )
            ticks = [v for v in ticks if lo <= v <= hi]
            ax.set_xlim(lo, hi)
            labels = [str(v) for v in ticks]
            if axis == "targets":
                labels = ["1M" if v == 1000 else f"{v}k" for v in ticks]
            ax.set_xticks(ticks, labels=labels)
            ax.set_xlabel(xlabel, color=MUTED, labelpad=8, size=11)
            lo, hi = min(losses) * 0.88, max(losses) * 1.12
            values = [
                a * 10.0**b
                for b in (-4, -3, -2, -1, 0)
                for a in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9)
                if lo <= a * 10.0**b <= hi
            ]
            values = values[:: max(1, math.ceil(len(values) / 8))]
            ax.set_ylim(lo, hi)
            ax.set_yticks(values, labels=[f"{v:g}" for v in values])
    fig.text(
        0.035,
        0.062,
        "Standardized MSE (lower is better). Solid: validation. Dashed: training. Lines: fixed windows. Hollow markers: full validation. Both axes logarithmic.",
        color=MUTED,
        fontsize=11,
    )
    fig.text(
        0.035,
        0.029,
        "No extrapolation. Training time excludes evaluation and transfers. M and L: H100 SXM. XL: H100 PCIe. Initialization omitted.",
        color=MUTED,
        fontsize=11,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(load(HERE / "losses.csv"), HERE / "curves.png")
