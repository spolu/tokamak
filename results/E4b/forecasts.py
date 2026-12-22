"""E4b matched short-forecast readout. Never selects weights or touches the trainer."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from forecast.data import FIELDS
from forecast.exports import cohort
from nullstart.fit import PLAN, POLICY

HERE = Path(__file__).parent
METRICS = ("valid_loss", "valid_h4_loss", "valid_lead_4")


def read(path):
    return json.loads(path.read_bytes())


def validate(original, trained):
    a, b = [read(root / "identity.json") for root in (original, trained)]
    if (
        a.pop("revision") != "bf8193adb78bb4f449056cbe7c467afe3f9d6140"
        or b.pop("revision") != "75a33ece28ba06afec371f646fe3a9fd1afebe26"
        or b["settings"].pop("startup") != POLICY
        or a != b
        or tuple(a["field_order"]) != FIELDS
    ):
        raise ValueError("Not the paired original and startup-trained XL 400k fits")


def reduce_full(record):
    cases = cohort("validation")
    reset = record["validation"]
    free = record["rollout"]["valid"]
    scores = reset["by_run"]
    if (
        set(scores) != {c.sid for c in cases}
        or sum(x["targets"] for x in scores.values()) != reset["targets"]
        or reset["targets"] != 12144
        or free["origins"] != 12096
    ):
        raise ValueError("Changed evaluation support")
    first = np.array([scores[c.sid]["mse"] for c in cases])
    four = np.array(free["by_run"])
    if first.shape != (16, 9) or four.shape != (16, 4, 9):
        raise ValueError("Incomplete run/lead/field scores")
    data = np.stack((first, four.mean(axis=1), four[:, -1]))
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("Bad squared error")
    np.testing.assert_allclose(
        data.mean(axis=(1, 2)), [record["curve"][k] for k in METRICS], rtol=1e-12
    )
    np.testing.assert_allclose(four.mean(axis=(0, 2)), free["lead_mse"], rtol=1e-12)
    return data


def export(original, trained, through, dest=HERE):
    validate(original, trained)
    if through % (PLAN.recover_every * PLAN.batch) or not 0 < through <= PLAN.updates * PLAN.batch:
        raise ValueError("Expected a 10k boundary")
    with (HERE.parent / "E2d/double/losses.csv").open() as stream:
        published = {
            (int(r["step"]), r["scope"]): r for r in csv.DictReader(stream) if r["job"] == "xl"
        }
    rows = []
    for step in range(0, through // PLAN.batch + 1, PLAN.recover_every):
        monitors = [read(d / f"monitor/{step:05d}.json") for d in (original, trained)]
        for scope in ("monitor", "full") if step in PLAN.select_at else ("monitor",):
            pair = (
                monitors
                if scope == "monitor"
                else [read(d / f"scores/{step:05d}.json") for d in (original, trained)]
            )
            curves = [p["curve"] for p in pair]
            for monitor, p in zip(monitors, pair, strict=True):
                row = p["curve"]
                if (
                    (row["scope"], row["step"], row["examples"]) != (scope, step, step * PLAN.batch)
                    or monitor["checkpoint_sha256"] != p["checkpoint_sha256"]
                    or bool(step) != bool(p["checkpoint_sha256"])
                ):
                    raise ValueError("Unmatched checkpoint")
            if curves[0]["lr"] != curves[1]["lr"]:
                raise ValueError("Learning rates differ")
            full = [reduce_full(p) for p in pair] if scope == "full" else None
            for i, metric in enumerate(METRICS):
                a, b = [float(v[metric]) for v in curves]
                if (
                    a != float(published[step, scope][metric])
                    or not np.isfinite([a, b]).all()
                    or a <= 0
                    or (step == 0 and a != b)
                ):
                    raise ValueError("Control score, initial state or numeric mismatch")
                wins = contribution = None
                if full is not None:
                    delta = full[1][i] - full[0][i]
                    wins = int((delta.mean(axis=1) < 0).sum())
                    if delta.sum() != 0:
                        contribution = delta[:, FIELDS.index("elc_M1")].sum() / delta.sum()
                rows.append(
                    {
                        "targets": step * PLAN.batch,
                        "scope": scope,
                        "metric": metric,
                        "original": a,
                        "trained": b,
                        "relative_change": b / a - 1,
                        "trained_wins": wins,
                        "elc_M1_share_of_change": contribution,
                    }
                )
    with (dest / "forecasts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw(dest=HERE):
    import matplotlib.pyplot as plt

    with (dest / "forecasts.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.7), sharey=True)
    fig.subplots_adjust(left=0.067, right=0.982, bottom=0.22, top=0.69, wspace=0.10)
    ink = "#163148"
    fig.text(
        0.028,
        0.90,
        "Short forecasts on the original validation windows",
        size=18,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.028,
        0.818,
        "Startup-trained vs original XL 400k  ·  positive means higher error  ·  lines: fixed monitor  ·  diamonds: full validation",
        color="#405a70",
        size=11,
    )
    for ax, metric, title in zip(
        axes, METRICS, ("Reset · +2 µs", "Four-step mean", "Fourth step · +8 µs"), strict=True
    ):
        for scope in ("monitor", "full"):
            points = [
                (int(r["targets"]) / 1000, 100 * float(r["relative_change"]))
                for r in rows
                if r["scope"] == scope and r["metric"] == metric
            ]
            if not points:
                continue
            x, y = zip(*points, strict=True)
            if scope == "monitor":
                ax.plot(x, y, "o-", lw=1.6, ms=4, color="#107887")
            else:
                ax.scatter(
                    x, y, marker="D", s=55, color="#c34a16", edgecolors="white", lw=0.75, zorder=3
                )
        ax.axhline(0, color=ink, lw=0.9)
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=11)
        ax.set_xlabel("Training targets (thousands)", color=ink)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors="#405a70")
        ax.grid(axis="y", color="#dee8ee")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Change in validation MSE (%)", color=ink)
    fig.text(
        0.028,
        0.042,
        "Both models see four observed frames. These are not frame-zero rollouts. One seed per schedule.",
        size=10,
        color="#405a70",
    )
    fig.savefig(dest / "forecasts.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--original", type=Path)
    cli.add_argument("--trained", type=Path)
    cli.add_argument("--through", type=int)
    args = cli.parse_args()
    if args.original or args.trained or args.through:
        if not (args.original and args.trained and args.through):
            cli.error("Supply both evidence directories and a common target count")
        export(args.original, args.trained, args.through)
    draw()
