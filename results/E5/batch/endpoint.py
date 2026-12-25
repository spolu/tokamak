"""Terminal physics of the two XL relative-L2 fits. No training or inference."""

import argparse
from pathlib import Path

import numpy as np
import xl_batch
from forecast import e5_panel, exports

from results.E5 import endpoints, physics
from results.E5.batch.compare import LABELS, PIN, check_pair
from results.E5.grid.curves import load, read

ROOT = Path(__file__).parent
MODELS = {"b4": xl_batch.B4, "b8": xl_batch.B8}


def export(source, fields, receipts, ledger, dest):
    check_pair(source, [c.sid for c in e5_panel.training()])
    publication = load(ledger)
    if publication["status"] != "complete" or publication["revision"] != PIN:
        raise ValueError("Wrong terminal ledger")
    for name in MODELS.values():
        folder = source / name
        for key in ("selection.json", "identity.json", "physics.json", "terminal_train.json"):
            exports.verify_file(folder / key, publication["artifacts"][f"{name}/{key}"])
        selection = load(folder / "selection.json")
        terminal = selection["terminal"]
        step = terminal["step"]
        if (
            publication["artifacts"][f"{name}/recover/{step:06}.pt"]["sha256"]
            != terminal["checkpoint_sha256"]
            or terminal["examples"] != step * xl_batch.schedule(name).batch
            or selection["draws"] != load(source / "panel/draws.json")[name][str(step)]
        ):
            raise ValueError("Changed terminal checkpoint or sample stream")
    physics.export(source, dest, alternative=xl_batch.B8)
    endpoints.correction(source, fields, receipts, ledger, dest, models=MODELS, table=endpoints.load)
    endpoints.summarize(dest, models=MODELS, table=endpoints.load)
    for row in read(dest / "summary.csv"):
        if row["window"] == "warm":
            counts = read(dest / "correction.csv")
            measured = sum(int(r["grid_pass"]) for r in counts if r["model"] == row["model"])
            if measured != int(row["grid_pass"]):
                raise ValueError("Warm correction and validity disagree")


def plot(dest):
    import matplotlib.pyplot as plt

    rows = read(dest / "separatrix.csv")
    ids = [c.sid for c in exports.cohort("validation")]
    windows = {"age": "Cold · 800–998 µs", "tail": "Cold · final window", "warm": "Warm · final window"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.79, bottom=0.17, wspace=0.08)
    for ax, (window, title) in zip(axes, windows.items(), strict=True):
        # Keep the 8.7× outlier visible without compressing the near-zero reversals.
        ax.set_xscale("symlog", linthresh=1.5, linscale=1.5)
        ax.set_xticks([0, 0.5, 1, 1.5, 3, 6, 9], ["0", "0.5", "1", "1.5", "3", "6", "9"])
        ax.set_xlim(-0.2, 10.5)
        ax.axvspan(0, 0.5, color="#f6e8df", zorder=0)
        for x in (0, 0.5, 1):
            ax.axvline(x, color="#879aab", ls="--" if x == 0.5 else "-", lw=1)
        for i, (n, name) in enumerate(zip(LABELS, MODELS.values(), strict=True)):
            sub = [r for r in rows if r["model"] == name and r["window"] == window]
            ratios = {r["run"]: float(r["ratio"]) for r in sub}
            if (
                len(sub) != 16
                or set(ratios) != set(ids)
                or not np.isfinite(list(ratios.values())).all()
            ):
                raise ValueError("Missing separatrix value; inspect before plotting")
            label, color = LABELS[n]
            y = np.arange(16) + (2 * i - 1) * 0.13
            for j, sid in enumerate(ids):
                if ratios[sid] > 4:
                    ax.annotate(
                        f"{ratios[sid]:.2f}×",
                        (ratios[sid], y[j]),
                        xytext=(-8, 0),
                        textcoords="offset points",
                        color=color,
                        ha="right",
                        va="center",
                    )
            ax.scatter(
                [ratios[sid] for sid in ids],
                y,
                label=label,
                color=color,
                s=28,
                marker=("o", "s")[i],
                zorder=3,
            )
        ax.set_title(title, fontsize=12, weight="bold", loc="left", color="#173344", pad=10)
        ax.set_yticks(range(16), ids)
        ax.set_ylim(15.6, -0.6)
        ax.grid(axis="y", color="#e1e9ee", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=4, colors="#435766")
        ax.set_axisbelow(True)
    fig.text(
        0.055,
        0.92,
        "XL · separatrix turbulence from two initializations",
        weight="bold",
        size=17,
        color="#173344",
    )
    fig.text(
        0.055,
        0.858,
        "Turbulent particle flux / Gkeyll   ·   Negative = inward   ·   Dashed = half the reference   ·   Log scale above 1.5",
        color="#435766",
        size=11,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.982, 0.975),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.055,
        0.048,
        "Cold: feedback from the first prediction. Warm: four observed frames, then 100 predictions without resets. Each row is one validation simulation.",
        size=10,
        color="#435766",
    )
    fig.savefig(dest / "flux.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--source", type=Path, nargs=4, metavar=("EVIDENCE", "FIELDS", "RECEIPTS", "LEDGER")
    )
    cli.add_argument("--dest", type=Path, default=ROOT / "physics")
    args = cli.parse_args()
    if args.source:
        export(*args.source, args.dest)
    plot(args.dest)
