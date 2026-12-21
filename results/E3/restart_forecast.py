"""E3-2b: distinguish step size from errors against the same archived continuation."""

import argparse
import csv
from pathlib import Path

import numpy as np
from forecast.exports import digest, verify_file
from freerun.diagnostics import horizon

from .restart_correlations import FIELDS, HERE, N, load_json, reference, restart

MODEL = "faft-zero-xl-1m"
OUTPUT = HERE / "restart-forecast.csv"


def measure(archive, trajectory):
    """Inputs are already standardized. Both start at the origin and use the same clock."""
    if archive.shape != trajectory.shape:
        raise ValueError("Mismatched trajectories")
    scores = horizon(archive[0], archive[1:], trajectory[1:], np.ones(archive.shape[1]))
    for i, row in enumerate(scores["leads"], 1):
        step = trajectory[i] - trajectory[i - 1]
        error = trajectory[i] - archive[i]
        profile = error.mean(axis=2, keepdims=True)
        mean_mse = np.mean(profile**2)
        fluctuation_mse = np.mean((error - profile) ** 2)
        mse = np.mean(row["mse"])
        np.testing.assert_allclose(mean_mse + fluctuation_mse, mse, rtol=1e-12, atol=0)
        yield {
            "lead_us": row["lead_us"],
            "step_mse": np.mean(step**2),
            "archive_mse": mse,
            "mean_mse": mean_mse,
            "fluctuation_mse": fluctuation_mse,
            "rho": np.mean(row["correlation"]),
        }


def export(references, low, high):
    scales = HERE.parent / "E0/train32-scales.json"
    if digest(scales) != "a40014f4108ce0393fbb4f6b92867f4773c532ce19d3b9b7fb37d82c5eefbd0f":
        raise ValueError("Expected frozen training scales")
    q = load_json(scales)["moment9"]
    if tuple(q["fields"]) != FIELDS:
        raise ValueError("Field order changed")
    mean, std = (np.array(q[key])[:, None, None, None] for key in ("mean", "std"))
    data = []
    for state, folder in [("low", low), ("high", high)]:
        ref = references / state
        meta, times, sha, archive = reference(ref, state)
        _, d0 = restart(folder, "d0", meta, times, sha)
        verify_file(ref / "neural.npz", load_json(ref / "verified.json")["neural.npz"])
        with np.load(ref / "neural.npz", allow_pickle=False) as rec:
            predicted = rec[MODEL]
            if predicted.shape != archive[1:].shape or not np.isfinite(predicted).all():
                raise ValueError("Incomplete aligned forecast")
        truth = (archive - mean) / std
        neural = np.concatenate((truth[:1], predicted))
        for name, trajectory in [("archive", truth), ("d0", (d0 - mean) / std), (MODEL, neural)]:
            for row in measure(truth, trajectory):
                data.append({"state": state, "trajectory": name, **row})
    with OUTPUT.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with OUTPUT.open() as f:
        data = list(csv.DictReader(f))
    colors = {"archive": "#526980", "d0": "#007978", MODEL: "#c04c0b"}
    labels = {"archive": "Gkeyll archive", "d0": "Gkeyll restart", MODEL: "FAFT zero-shift XL 1M"}
    t = np.arange(2, 2 * N, 2)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.9))
    fig.subplots_adjust(left=0.052, right=0.987, bottom=0.18, top=0.70, wspace=0.27)
    fig.text(
        0.029,
        0.91,
        "Similar frame-to-frame changes, different forecast accuracy",
        size=18,
        color="#172f47",
        weight="bold",
    )
    handles = [Line2D([], [], lw=2, color=color, label=labels[name]) for name, color in colors.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.022, 0.882), frameon=False, ncols=3)
    for ax, key, title in zip(
        axes,
        ("step_mse", "archive_mse", "rho"),
        ("MSE vs previous frame", "MSE vs archive · log scale", "Fluctuation ρ vs archive"),
        strict=True,
    ):
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=11, loc="left", color="#172f47", weight="bold", pad=10)
        ax.set_xticks([2, 8, 16, 24, 32])
        ax.tick_params(length=0, pad=5, colors="#526980", labelsize=10)
        ax.grid(axis="y", color="#dce4ec", lw=0.8)
        if key == "archive_mse":
            ax.set_yscale("log")
        elif key == "rho":
            ax.axhline(0.5, ls="--", color="#8395a6", lw=1)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        for name, color in colors.items():
            if name == "archive" and key != "step_mse":
                continue
            lines = []
            for state in ("low", "high"):
                rows = [r for r in data if r["state"] == state and r["trajectory"] == name]
                if [int(r["lead_us"]) for r in rows] != list(t):
                    raise ValueError("Unmatched plot support")
                lines.append([float(r[key]) for r in rows])
            ax.plot(
                t,
                np.mean(lines, axis=0),
                color=color,
                lw=1.9,
                marker="o",
                ms=3.5,
                ls="--" if name == "archive" else "-",
            )
        if key == "step_mse":
            ax.set_ylim(bottom=0)
        ax.set_xlabel("Lead (µs)", labelpad=6)
    fig.text(
        0.029,
        0.031,
        "Two 0.5 MW origins, equally weighted   ·   Nine standardized fields   ·   Correlation removes each field’s own binormal mean",
        size=10,
        color="#526980",
    )
    fig.savefig(HERE / "restart-forecast.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, nargs=3, metavar=("REFERENCES", "LOW_D0", "HIGH_D0"))
    args = cli.parse_args()
    if args.inputs:
        export(*args.inputs)
    else:
        plot()
