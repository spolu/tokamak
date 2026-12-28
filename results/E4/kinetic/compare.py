"""E4-C: matched full-panel forecasts only, from the authenticated evidence cache."""

import argparse
import csv
import json
from pathlib import Path

import e4_kinetic as exp
import numpy as np
from forecast import exports
from forecast.e5_inputs import require

PIN = "ef7aa862be7e480dbcdd4e73d56a856ef30e78c1"
LABELS = dict(zip(exp.ARMS, ("N", "M", "K", "MK"), strict=True))
PAIRS = (("MK", "M"), ("K", "N"), ("K", "M"), ("M", "N"))
METRICS = ("reset", "four", "lead4")


def read(path):
    return json.loads(path.read_bytes())


def reduce_panel(record, cases):
    panels, support = [], []
    for key, horizon, total in (("validation", 1, 2424), ("four", 4, 2411)):
        section = record[key]
        rows = section["by_run"]
        x = np.asarray([row["errors"] for row in rows])
        require(
            [row["sid"] for row in rows] == [c.sid for c in cases]
            and sum(row["origins"] for row in rows) == section["origins"] == total
            and x.shape == (16, horizon, 9)
            and np.isfinite(x).all()
            and (x >= 0).all()
            and np.isclose(x.mean(), section["mse"], rtol=1e-12, atol=0),
            "Bad full validation panel",
        )
        support.append([(row["target_sha256"], row["origins"]) for row in rows])
        panels.append(x)
    return np.concatenate(panels, axis=1), support


def metrics(x):
    return np.stack((x[:, 0].mean(1), x[:, 1:].mean((1, 2)), x[:, -1].mean(1)))


def collect(root, through):
    cases = exports.cohort("validation")
    draws = read(root / "panel/draws.json")
    origin = read(root / "panel/origin.json")
    reference = None
    progress, matched = [], []
    require(through in exp.schedule(exp.N).select_at, "Not a full checkpoint")
    for step in range(10_000, through + 1, 10_000):
        scores = {}
        for run, label in LABELS.items():
            folder = root / run
            identity = read(folder / "identity.json")
            cfg = identity["settings"]
            require(
                identity["revision"] == PIN
                and cfg["run"] == run
                and cfg["batch"] == 8
                and cfg["history"] == 8
                and tuple(cfg["side"]) == exp.SIDE[run]
                and cfg["continuation_sha256"] == origin["continuation"]["sha256"]
                and cfg["side_scales"] == origin["scales"]
                and draws[run] == draws[exp.N]
                and str(step) in draws[run],
                "Arm or sampler mismatch",
            )
            full = read(folder / f"scores/{step:06}.json")
            monitor = read(folder / f"monitor/{step:06}.json")["curve"]
            curve = full["curve"]
            x, support = reduce_panel(full, cases)
            signature = (support, identity["inputs"], identity["transforms"], cfg["initial_sha256"])
            if reference is None:
                reference = signature
            score = scores[label] = metrics(x)
            require(
                reference == signature
                and curve["scope"] == "full"
                and curve["step"] == step
                and curve["examples"] == step * 8
                and curve["checkpoint_sha256"] == monitor["checkpoint_sha256"]
                and curve["training_s"] == monitor["training_s"]
                and np.allclose(
                    score.mean(1),
                    [curve[k] for k in ("valid_loss", "valid_h4_loss", "valid_lead_4")],
                    rtol=1e-12,
                    atol=0,
                ),
                "Unmatched scores",
            )
            progress.append(
                {
                    "targets": step * 8,
                    "arm": label,
                    "optimizer_gpu_h": curve["training_s"] / 1800,
                    "train_reset_monitor": monitor["train_loss"],
                    **dict(zip(METRICS, score.mean(1), strict=True)),
                    "lead4_elc_M1": x[:, -1, 2].mean(),
                    "lead4_other8": np.delete(x[:, -1], 2, axis=1).mean(),
                }
            )
        for alt, base in PAIRS:
            for i, key in enumerate(METRICS):
                a, b = scores[alt][i], scores[base][i]
                row = {
                    "targets": step * 8,
                    "arm": alt,
                    "baseline": base,
                    "metric": key,
                    "change_pct": 100 * (a.mean() / b.mean() - 1),
                    "wins": int((a < b).sum()),
                }
                for kappa in (1.2, 1.8):
                    mask = np.array([c.kappa == kappa for c in cases])
                    row[f"k{kappa}_pct"] = 100 * (a[mask].mean() / b[mask].mean() - 1)
                matched.append(row)
    return progress, matched


def export(root, dest, through):
    import matplotlib.pyplot as plt

    progress, matched = collect(root, through)
    dest.mkdir(exist_ok=False)
    for file, rows in (("progress", progress), ("matched", matched)):
        with (dest / f"{file}.csv").open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    colors = ("#324a60", "#0b9270", "#d0540a", "#7051b8")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.21, top=0.7, wspace=0.29)
    fig.text(
        0.025,
        0.91,
        "E4-C  ·  Does a kinetic snapshot improve the next forecast?",
        fontsize=16,
        weight="bold",
    )
    for ax, metric, title in zip(
        axes, METRICS, ("Reset · +2 µs", "Four-step mean", "Fourth step · +8 µs"), strict=True
    ):
        for arm, color, marker, name in zip(
            LABELS.values(),
            colors,
            "os^D",
            ("History only", "M3", "Kinetic", "M3 + kinetic"),
            strict=True,
        ):
            rows = [r for r in progress if r["arm"] == arm]
            ax.plot(
                [r["targets"] / 1000 for r in rows],
                [r[metric] for r in rows],
                marker=marker,
                ms=5,
                lw=1.8,
                color=color,
                label=f"{arm} · {name}",
            )
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.set_xticks(np.arange(80, through * 8 / 1000 + 1, 80))
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(length=0, labelsize=9, pad=5)
    axes[0].set_ylabel("Standardized MSE ↓")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.016, 0.9),
        ncol=4,
        frameon=False,
    )
    fig.text(
        0.5,
        0.045,
        "Training targets (thousands)  ·  Full validation, 16 runs  ·  Same frozen XL from step two onward",
        ha="center",
        fontsize=10,
    )
    fig.savefig(dest / "progress.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("through", type=int)
    args = parser.parse_args()
    export(args.root, args.dest, args.through)
