"""XL batch ablation. Compare whole validation runs at matched updates and matched draws."""

import argparse
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from results.E5.grid.curves import load, read, write
from results.E5.progress import METRICS, reduce_record
from results.E5.train_valid import training

ROOT = Path(__file__).parent
PIN = "6f84866a8adbc21110670881c4c152f2cb26f5f3"
LABELS = {4: ("B4 · 1.6M", "#1069ad"), 8: ("B8 · 3.2M", "#b64814")}


def check_pair(source, ids):
    import xl_batch
    from forecast.exports import digest

    draw_file = source / "panel/draws.json"
    streams = load(draw_file)
    contract = []
    for run in xl_batch.RUNS:
        data = load(source / run / "identity.json")
        cfg = data["settings"]
        plan = xl_batch.schedule(run)
        for k, expected in asdict(plan).items():
            if cfg[k] != (list(expected) if isinstance(expected, tuple) else expected):
                raise ValueError(f"Changed setting: {k}")
        if (
            data["revision"] != PIN
            or data["panel"] != "train220"
            or data["model"]["depth"] != 6
            or data["model"]["variant"] != "faft-zero"
            or data["model"]["width"] != 544
            or cfg["objective"] != "relative"
            or cfg.pop("run") != run
            or cfg.pop("devices") != list(xl_batch.DEVICES[run])
            or cfg["world"] != 4
            or cfg["train_ids"] != ids
            or cfg["proofs"]["draws.json"] != digest(draw_file)
            or set(streams[run]) != {str(step) for step in range(10_000, 400_001, 10_000)}
        ):
            raise ValueError("Wrong XL batch comparison")
        for k in ("batch", "peak_lr"):
            cfg.pop(k)
        contract.append(data)
    if contract[0] != contract[1]:
        raise ValueError("Input or initialization mismatch")
    for step in range(10_000, 200_001, 10_000):
        a, b = streams[xl_batch.B4][str(2 * step)], streams[xl_batch.B8][str(step)]
        # Raw interval hashes differ because each step packs run IDs then local targets.
        for key in (
            "sampler",
            "unique",
            "per_run",
            "padded_by_target",
            "padded_unique",
            "targets_4_to_31",
        ):
            if a[key] != b[key]:
                raise ValueError("Draw streams diverge at matched exposure")


def comparisons(scores):
    """Use only measured pairs of the same scope. Never interpolate opposite clocks."""
    for clock in ("updates", "targets"):
        for (batch, scope, step), b in sorted(scores.items()):
            if batch != 8 or not step:
                continue
            other = step if clock == "updates" else step * 2
            a = scores.get((4, scope, other))
            if a is None:
                continue
            if a.shape != (3, 16) or b.shape != a.shape or not np.isfinite([a, b]).all():
                raise ValueError("Incomplete or nonfinite score pair")
            row = {"clock": clock, "scope": scope, "step_b4": other, "step_b8": step}
            for k, x, y in zip(METRICS, a, b, strict=True):
                if (x < 0).any() or (y < 0).any() or x.mean() == 0:
                    raise ValueError("Invalid MSE denominator or sign")
                row[k + "_b4"] = x.mean()
                row[k + "_b8"] = y.mean()
                row[k + "_change"] = y.mean() / x.mean() - 1
                row[k + "_wins_b8"] = int((y < x).sum())
            yield row


def export(source, dest):
    import xl_batch
    from forecast import e5_panel, exports

    ids = [c.sid for c in exports.cohort("validation")]
    train_ids = [c.sid for c in e5_panel.training()]
    shared = [c.sid for c in exports.cohort("train32")]
    check_pair(source, train_ids)
    rows, scores, origins = [], {}, {}
    for run in xl_batch.RUNS:
        folder = source / run
        plan = xl_batch.schedule(run)
        links = {}
        for name, scope in (("monitor", "monitor"), ("scores", "full")):
            full = scope == "full"
            files = sorted((folder / name).glob("*.json"))
            steps = plan.select_at if full else range(0, plan.updates + 1, plan.recover_every)
            if [f.name for f in files] != [f"{s:06}.json" for s in steps[: len(files)]]:
                raise ValueError("Missing or unexpected score")
            if (not full and not files) or (full and len(files) < sum(s < max(links) for s in steps)):
                raise ValueError("Missing earlier measurements")
            for f in files:
                step = int(f.stem)
                data = load(f)
                c = data["curve"]
                h = c["checkpoint_sha256"]
                if (c["scope"], c["step"], c["examples"]) != (scope, step, step * plan.batch):
                    raise ValueError("Incorrect step or target count")
                if (not step and h is not None) or (step and not re.fullmatch("[0-9a-f]{64}", h or "")):
                    raise ValueError("Unexpected checkpoint")
                if full and links.get(step) != h:
                    raise ValueError("Unmatched monitor and full checkpoint")
                links[step] = h
                values = reduce_record(data, ids, full)
                for key in ("validation", "four"):
                    counts = [r["origins"] for r in data[key]["by_run"]]
                    if origins.setdefault((scope, key), counts) != counts or (
                        not full and counts != [16] * 16
                    ):
                        raise ValueError("Different validation windows")
                scores[plan.batch, scope, step] = values
                panel = data["train"]
                if full:
                    if panel is not None or c["train_loss"] is not None:
                        raise ValueError("Unexpected training scan")
                    if (folder / "selection.json").exists() and load(folder / "selection.json")[
                        "terminal"
                    ] == c:
                        panel = load(folder / "terminal_train.json")
                train = None
                if panel is not None:
                    train = training(panel, train_ids, shared, np.ones(9), full)[0]
                if not full:
                    np.testing.assert_allclose(train, c["train_loss"], rtol=1e-12)
                rows.append(
                    {
                        "batch": plan.batch,
                        "scope": scope,
                        "step": step,
                        "targets": c["examples"],
                        "training_s": c["training_s"],
                        "train": train,
                        **dict(zip(METRICS, values.mean(1), strict=True)),
                    }
                )
    np.testing.assert_array_equal(scores[4, "monitor", 0], scores[8, "monitor", 0])
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "progress.csv", rows)
    paired = list(comparisons(scores))
    if paired:
        write(dest / "matched.csv", paired)


def plot(dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    records = [r for r in read(dest / "progress.csv") if int(r["step"])]
    if not records:
        raise ValueError("No trained checkpoints")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharex="row", sharey="col")
    fig.subplots_adjust(left=0.083, right=0.975, top=0.8, bottom=0.14, hspace=0.38, wspace=0.27)
    for panels, clock, label in zip(
        axes, ("step", "targets"), ("AdamW updates (k)", "Sampled targets (k)"), strict=True
    ):
        for ax, (key, title) in zip(panels, METRICS.items(), strict=True):
            for batch, (_, color) in LABELS.items():
                for scope in ("monitor", "full"):
                    subset = [r for r in records if int(r["batch"]) == batch and r["scope"] == scope]
                    x = [int(r[clock]) / 1000 for r in subset]
                    y = [float(r[key]) for r in subset]
                    if scope == "monitor":
                        ax.plot(x, y, color=color, lw=1.9, marker="." if len(x) <= 8 else None)
                    else:
                        ax.scatter(x, y, color=color, s=48, edgecolors="white", zorder=3)
            ax.set_xlabel(label, color="#435766")
            ax.grid(axis="y", color="#d7e2ea")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=4, colors="#435766")
            ax.set_axisbelow(True)
            if clock == "step":
                ax.set_title(title, fontsize=12, weight="bold", loc="left", color="#173344", pad=12)
    fig.text(
        0.06,
        0.94,
        "XL · relative L2 training at two batch sizes",
        weight="bold",
        size=18,
        color="#173344",
    )
    handles = [Line2D([], [], lw=2.4, color=c, label=name) for name, c in LABELS.values()]
    handles.append(Line2D([], [], ls="", color="#263c51", marker="o", label="Full validation"))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.98), ncol=3, frameon=False)
    fig.text(
        0.06,
        0.886,
        "Validation MSE ↓   ·   Same optimizer clock above, same exposure below   ·   B8 uses √2 × the B4 learning rate",
        size=11,
        color="#435766",
    )
    fig.text(
        0.06,
        0.034,
        "Lines: 16 fixed windows per run. Circles: all eligible windows. All 16 simulations count equally. Initialization excluded.",
        size=10,
        color="#435766",
    )
    fig.savefig(dest / "progress.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--dest", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.source:
        export(args.source, args.dest)
    plot(args.dest)
