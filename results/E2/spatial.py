"""Full validation, 200k examples. Run: uv run --no-project --with matplotlib==3.11.2 results/E2/spatial.py"""

import csv
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

HERE = Path(__file__).resolve().parent
INK, MUTED = "#14283d", "#52667b"
MODELS = {
    "local": "Local-T",
    "fno": "FNO-T",
    "afno": "AFNO-T",
    "faft-zero": "FAFT zero-shift",
    "faft": "FAFT",
}
FIELDS = {
    "elc_M0": "e M₀",
    "ion_M0": "i M₀",
    "elc_M1": "e M₁",
    "ion_M1": "i M₁",
    "elc_M2par": "e M₂∥",
    "ion_M2par": "i M₂∥",
    "elc_M2perp": "e M₂⊥",
    "ion_M2perp": "i M₂⊥",
    "phi": "φ",
}
LEADS = [
    ("Reset · +2 µs", "reset", "valid_loss", "reset", 12144),
    ("Fourth free prediction · +8 µs", "free_lead_4", "valid_lead_4", "fourth", 12096),
]


def records(folder, name, keys):
    result = {}
    with (folder / name).open() as f:
        for row in csv.DictReader(f):
            if row["examples"] != "200000" or row.get("scope", "full") != "full":
                continue
            key = tuple(row[k] for k in keys)
            if key in result:
                raise ValueError(f"Duplicate endpoint: {key}")
            result[key] = row
    return result


def measurements(folder):
    fields = records(folder, "fields.csv", ["job", "field"])
    totals = records(folder, "losses.csv", ["job"])
    pairs = records(folder, "pairs.csv", ["baseline", "candidate"])
    panels = []
    for title, field_metric, total_metric, comparison, origins in LEADS:
        metrics = {}
        for name in ("reference", *MODELS):
            values = [float(fields[name, field][field_metric]) for field in FIELDS]
            total = float(totals[name,][total_metric])
            if not all(math.isfinite(x) and x > 0 for x in values) or not math.isclose(
                sum(values) / len(values), total, rel_tol=1e-10
            ):
                raise ValueError(f"Field reduction mismatch: {name} {field_metric}")
            metrics[name] = [total, *values]
        scores, wins = [], []
        for name in MODELS:
            pair = pairs["reference", name]
            gain = [
                100 * (1 - x / ref)
                for x, ref in zip(metrics[name], metrics["reference"], strict=True)
            ]
            count = int(pair["wins_" + comparison])
            if not 0 <= count <= 16 or not math.isclose(
                gain[0], 100 * float(pair["fraction_lower_" + comparison]), abs_tol=1e-9
            ):
                raise ValueError(f"Paired comparison mismatch: {name} {comparison}")
            scores.append(gain)
            wins.append(count)
        panels.append((title, origins, scores, wins))
    return panels


def plot(panels, path):
    palette = LinearSegmentedColormap.from_list("skill", ["#a34124", "#f6f7f8", "#00745e"])
    norm = Normalize(-35, 35, clip=True)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8.9))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.14, top=0.756, hspace=0.53)
    fig.text(
        0.038, 0.929, "E2   /   Spatial mixers vs Axial-T", color=INK, fontsize=22, weight="bold"
    )
    fig.text(
        0.965, 0.935, "200k examples   ·   Full validation", ha="right", color=MUTED, fontsize=13
    )
    fig.text(
        0.039,
        0.878,
        "Percent reduction in standardized MSE vs the 3.62M reference.",
        color=MUTED,
        fontsize=13,
    )
    fig.text(0.681, 0.878, "+ lower error", color="#00745e", fontsize=13, weight="bold")
    fig.text(0.836, 0.878, "− higher error", color="#a34124", fontsize=13, weight="bold")
    for ax, (title, origins, data, wins) in zip(axes, panels, strict=True):
        ax.imshow(data, cmap=palette, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_xlim(-0.5, 10.64)
        ax.set_xticks(range(11), labels=["All", *FIELDS.values(), "Runs won"])
        ax.set_yticks(range(5), labels=MODELS.values())
        ax.tick_params(length=0, labelcolor=INK, labelsize=12, pad=8)
        ax.xaxis.tick_top()
        ax.spines[:].set_visible(False)
        ax.text(-0.135, 1.21, title, transform=ax.transAxes, fontsize=15, color=INK, weight="bold")
        ax.text(
            0.99,
            1.21,
            f"{origins:,} origins",
            transform=ax.transAxes,
            ha="right",
            color=MUTED,
            fontsize=12,
        )
        for x in range(10):
            ax.axvline(x + 0.5, color="white", lw=5 if x == 0 else 1)
        for i, row in enumerate(data):
            ax.axhline(i + 0.5, color="white", lw=1.5)
            for j, v in enumerate(row):
                label = f"{v:+.1f}" if abs(v) >= 0.05 else "0.0"
                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="white" if abs(v) > 22 else INK,
                    weight="bold" if not j else "normal",
                )
            ax.text(10.08, i, f"{wins[i]}/16", ha="center", va="center", fontsize=12, color=INK)
    fig.text(
        0.038,
        0.077,
        "All: reduction in the nine-field mean, not the mean of field percentages. Runs won: lower nine-field MSE than Axial-T.",
        color=MUTED,
        fontsize=11.5,
    )
    fig.text(
        0.038,
        0.041,
        "e: electrons. i: ions. FAFT zero-shift: same mixer without the field-line shift. Colors saturate at ±35%; values show the full change.",
        color=MUTED,
        fontsize=11.5,
    )
    fig.savefig(path, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot(measurements(HERE), HERE / "spatial.png")
