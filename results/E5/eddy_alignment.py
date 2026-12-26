"""Plot the two viewer forecasts using only clip averages. --export needs private replays."""

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
MODELS = {
    "deep": ("Deep XXL 3.2M", "#bd5016"),
    "xxl": ("XXL 1.6M", "#078473"),
    "xl": ("XL 1M", "#a84e98"),
}


def alignment(truth, forecast):
    """Native [lead, x, y] samples in physical units. Do not shift or rescale either map."""

    def fluctuations(a):
        a = a.astype(np.float64)
        return a - a.mean(axis=2, keepdims=True)

    x, y = fluctuations(truth), fluctuations(forecast)
    a, b = (np.linalg.norm(q, axis=(1, 2)) for q in (x, y))
    if not ((a > 0) & (b > 0)).all():
        raise ValueError("Undefined fluctuation correlation")
    return (x * y).sum(axis=(1, 2)) / (a * b), b / a


def export(path, pair):
    from eddies.predict import CASES, HISTORY, STEPS, guard
    from eddies.profiles import DEEP, XL_1M, XXL
    from eddies.render import MID, combine, load_clip
    from forecast.data import FIELDS
    from forecast.exports import digest

    guard()
    available = {"deep": DEEP, "xxl": XXL, "xl": XL_1M}
    profiles = {k: available[k] for k in pair}
    pins = {k: digest(p.folder / "faft-zero.pt") for k, p in profiles.items()}
    field = FIELDS.index("elc_M0")
    clips = []
    for case in CASES:
        guard()
        runs = {k: load_clip(case, p, pins[k]) for k, p in profiles.items()}
        combine(*runs.values())
        row = {}
        for k, ((obs, free, reset), _, _) in runs.items():
            truth = obs[HISTORY:, field, :, :, MID]
            row[k + "_r"], row[k + "_rms"] = alignment(truth, free[:, field, :, :, MID])
            row[k + "_reset_r"], _ = alignment(truth, reset[:, field, :, :, MID])
        clips.append(row)
    avg = {k: np.mean([r[k] for r in clips], axis=0) for k in clips[0]}
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["elapsed_us", *avg])
        for i in range(STEPS):
            writer.writerow([2 * (i + 1), *(f"{v[i]:.9f}" for v in avg.values())])


def plot(path, pair):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    data = np.genfromtxt(path, names=True, delimiter=",")
    t = data["elapsed_us"]
    np.testing.assert_array_equal(t, np.arange(2, 201, 2))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.1))
    fig.subplots_adjust(left=0.065, right=0.97, top=0.73, bottom=0.2, wspace=0.21)
    ink = "#172b41"
    fig.text(0.065, 0.9, "Electron density fluctuations vs Gkeyll", size=17, weight="bold", color=ink)
    fig.text(
        0.065, 0.825, "Free rollout  /  Plane 9  /  Mean of four 1 MW validation clips", color="#4a6074"
    )
    for ax, title in zip(
        (left, right), ("Spatial correlation · first 48 µs", "RMS retained · full 200 µs"), strict=True
    ):
        ax.set_title(title, loc="left", color=ink, size=11, weight="bold", pad=9)
        ax.set_xlabel("Time since last input (µs)", color=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe7ed")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#43596b", pad=5, labelsize=9)
    early = t <= 48
    for k in pair:
        name, color = MODELS[k]
        left.plot(t[early], data[k + "_r"][early], ".-", lw=2.1, ms=5, label=name, color=color)
        right.plot(t, data[k + "_rms"], lw=1.8, color=color)
    left.set(xticks=np.arange(0, 49, 8), xlim=(0, 49), yticks=np.arange(-0.25, 1.01, 0.25))
    left.axhline(0.5, color="#7b8d9f", ls="--", lw=1, zorder=1)
    right.set(xticks=np.arange(0, 201, 40), xlim=(0, 201))
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.axhline(1, color="#7b8d9f", ls="--", lw=1, zorder=1)
    fig.legend(loc="upper right", bbox_to_anchor=(0.98, 0.97), frameon=False, ncol=2)
    fig.savefig(path.with_suffix(".png"), dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", action="store_true", help="Recompute from the two private trajectory caches"
    )
    parser.add_argument("--deep", action="store_true", help="Compare Deep XXL with six-block XXL")
    args = parser.parse_args()
    pair = ("deep", "xxl") if args.deep else ("xxl", "xl")
    csv_path = ROOT / ("deep-eddy-alignment.csv" if args.deep else "eddy-alignment.csv")
    if args.export:
        export(csv_path, pair)
    plot(csv_path, pair)
