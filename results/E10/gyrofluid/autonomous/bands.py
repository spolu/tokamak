"""Post hoc split of the 48-cell electron-density spectra at the 24-cell Nyquist limit."""

import csv
from pathlib import Path

import numpy as np

SHAPES = {
    "00194": "Negative triangularity   ·   δ = −0.60",
    "00222": "Positive triangularity   ·   δ = +0.60",
}


def bands(power):
    """No aliasing or filtering of the data. Use the existing one-sided power bins."""
    p = np.asarray(power, dtype=float)
    if p.shape != (24,) or not np.isfinite(p).all() or p.min() < 0 or not p.sum() > 0:
        raise ValueError("Invalid 48-cell spectrum")
    # k=12 has a conjugate on the fine grid, unlike k=12 at 24 cells.
    a, b, c = p[:11].sum(), p[11], p[12:].sum()
    return {
        "rms": np.sqrt(p.sum()),
        "mode": int(np.argmax(p)) + 1,
        "mode_share": p.max() / p.sum(),
        "rms_le12": np.sqrt(a + b),
        "rms_gt12": np.sqrt(c),
        "share_k12": b / p.sum(),
        "share_gt12": c / p.sum(),
    }


def load(source):
    def records(key):
        with (source / f"{key}.csv").open() as f:
            return [r for r in csv.DictReader(f) if r["arm"] == "y48" and r.get("field", "ne") == "ne"]

    onset = records("onset")
    if (
        len(onset) != 2
        or {r["run"] for r in onset} != set(SHAPES)
        or any(r["joint_gate"] != "1" or r["complete"] != "1" for r in onset)
    ):
        raise ValueError("Both original checks and both complete refined runs required")
    spectra = records("spectrum")
    trace = records("trace")
    rows = []
    images = {}
    for s in SHAPES:
        (gate,) = [r for r in onset if r["run"] == s]
        frames = [r for r in trace if r["run"] == s and 1 <= int(r["tag"]) <= 8]
        if [int(r["tag"]) for r in frames] != list(range(1, 9)):
            raise ValueError("Missing or repeated native frame")
        first = next((r["tag"] for r in frames if float(r["rms"]) > 1e-4), "")
        if first != gate["tag"]:
            raise ValueError("Wrong threshold frame")
        mats = []
        for r in frames:
            f = [v for v in spectra if (v["run"], v["tag"]) == (s, r["tag"])]
            if [int(v["k"]) for v in f] != list(range(1, 25)) or any(
                v["ny"] != "48" or v["us"] != r["us"] for v in f
            ):
                raise ValueError("Inconsistent clocks or bins")
            p = np.array([float(v["power"]) for v in f])
            rec = bands(p)
            for k in ("rms", "mode", "mode_share"):
                np.testing.assert_allclose(float(r[k]), rec[k], rtol=1e-12, atol=0.0)
            rows.append(
                {
                    "run": s,
                    "frame": int(r["tag"]),
                    "us": float(r["us"]),
                    "first_crossing": int(r["tag"] == gate["tag"]),
                    **rec,
                }
            )
            mats.append(100 * p / p.sum())
        images[s] = np.array(mats)
    return rows, images


def draw(rows, images, target):
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.8))
    fig.subplots_adjust(left=0.085, right=0.67, top=0.816, bottom=0.15, hspace=0.46)
    fig.text(
        0.028,
        0.944,
        "Which waves dominate as density fluctuations grow?",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.029,
        0.904,
        "48 binormal cells  /  Whole-domain electron density  /  Color: share of each frame’s fluctuation power  /  Number: leading mode",
        fontsize=10,
        color="#495767",
    )
    for ax, (s, shape) in zip(axes, SHAPES.items(), strict=True):
        ax.set_title(shape, loc="left", weight="bold", fontsize=11, pad=11)
        image = ax.imshow(
            images[s],
            aspect="auto",
            cmap="Blues",
            norm=PowerNorm(gamma=0.5, vmin=0, vmax=100),
            interpolation="nearest",
        )
        ax.axvline(11.5, color="#9b4124", linestyle="--", lw=1.35)
        ax.set(xticks=range(24), xticklabels=range(1, 25), yticks=range(8), yticklabels=range(2, 17, 2))
        ax.set_ylabel("Time (µs)", fontsize=10)
        ax.tick_params(labelsize=8, length=0, pad=5)
        ax.tick_params(axis="y", pad=12)
        for sp in ax.spines.values():
            sp.set_visible(False)
        transform = ax.get_yaxis_transform()
        columns = [(1.09, "k > 12"), (1.285, "RMS  k ≤ 12"), (1.47, "RMS  k > 12")]
        for x, title in columns:
            ax.text(x, -1.03, title, transform=transform, ha="center", weight="bold", fontsize=9)
        for i, r in enumerate(v for v in rows if v["run"] == s):
            label = "white" if r["mode_share"] > 0.23 else "#102339"
            ax.text(
                r["mode"] - 1,
                i,
                str(r["mode"]),
                color=label,
                fontsize=9,
                weight="bold",
                ha="center",
                va="center",
            )
            if r["first_crossing"]:
                ax.plot(
                    -0.009, i, marker=">", color="#bc4814", ms=6, transform=transform, clip_on=False
                )
            values = [
                f"{100 * r['share_gt12']:.1f}%",
                f"{r['rms_le12']:.2e}",
                f"{r['rms_gt12']:.2e}",
            ]
            for (x, _), v in zip(columns, values, strict=True):
                ax.text(
                    x,
                    i,
                    v,
                    ha="center",
                    va="center",
                    transform=transform,
                    fontsize=9,
                    weight="bold" if r["first_crossing"] else "normal",
                )
    axes[-1].set_xlabel("Binormal mode k", fontsize=10)
    legend = fig.add_axes([0.72, 0.097, 0.25, 0.016])
    bar = fig.colorbar(
        image, cax=legend, orientation="horizontal", ticks=[0, 5, 20, 50, 100], format="%g%%"
    )
    bar.ax.tick_params(labelsize=8)
    fig.text(
        0.029,
        0.067,
        "Arrow: first sampled RMS > 10⁻⁴. Dashed line: the 24-cell grid ends at k = 12.",
        fontsize=9,
    )
    fig.text(
        0.029,
        0.031,
        "RMS in units of n₀. Nominal frame times. Modes above k = 12 cannot be separately resolved on the 24-cell grid.",
        fontsize=9,
        color="#495767",
    )
    fig.savefig(target, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).parent
    records, images = load(root / "startup")
    with (root / "startup/bands.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        out.writeheader()
        out.writerows(records)
    draw(records, images, root / "bands.png")
