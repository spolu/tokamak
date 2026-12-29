"""Post-hoc check of the low-κ, negative-δ corner. Uses existing reports, not the solver."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import shaping_grid as plan
from forecast.exports import digest
from freerun import startup_metrics

from . import dense
from .profiles import guard, require

CELLS = 36 * 24 * 16
DT = 2  # µs; first prediction is G1
NAMES = (
    "ne",
    "Te",
    "Ti",
    "ne_rel",
    "phi_rel",
    "ne_skew",
    "exb_turb",
    "exb_skew",
    "exb_mean",
    "exb_corr",
    "vr_rms",
    "Gammae",
    "Gammai",
    "Qe",
    "Qi",
)


def first(counts, fraction=0.05, length=20, skip=100):
    """Start time (µs) of the first consecutive excursion. No event => NaN."""
    require(counts.ndim == 2 and length > 0 and 0 <= skip <= counts.shape[1] - length, "Clock")
    high = counts[:, skip:] > fraction * CELLS
    s = np.pad(high.cumsum(axis=1), ((0, 0), (1, 0)))
    starts = (s[:, length:] - s[:, :-length]) == length
    return np.where(starts.any(axis=1), DT * (starts.argmax(axis=1) + skip + 1), np.nan)


def load(pilot, reused, fresh):
    guard(pilot, reused, fresh)
    require(startup_metrics.METRICS == NAMES, "Field order")
    refs = {c["run"]: c for c in dense.original(pilot)}
    sources = {d: json.loads((d / "result.json").read_bytes()) for d in (reused, fresh)}
    require(all(v["status"] == "complete" for v in sources.values()), "Terminal status")
    counts = []
    measure = []
    previous = []
    missing = []
    matches = {}
    for i, c in enumerate(plan.grid()):
        root, sid = (reused, c.original) if c.kind == "pilot" else (fresh, c.sid)
        files = sources[root]["artifacts"]
        key = f"stats/{sid}.npz"
        p = root / key
        require(digest(p) == files[key]["sha256"], "Report version")
        with np.load(p, allow_pickle=False) as z:
            require(
                str(z["prediction"]) == files[f"pred/{sid}.npy"]["sha256"]
                and int(z["valid"]) == 1000
                and not str(z["reason"]),
                "Trajectory",
            )
            record = dense.point(c, z)
            if root == reused:
                r = refs[sid]
                require(
                    tuple(r[a] for a in "kdp") == c.controls
                    and r["F"] == {str(k): v for k, v in record["B"].items()},
                    "Pilot mapping",
                )
                require(
                    r["stop"] == int(z["matched_end"]) and round(r["G"]["1"][1] / 2) == r["stop"],
                    "Matched clock",
                )
                matches[i] = r
            g = z["grid"]
            require(g.shape == (1000, 6) and np.all((g >= 0) & (g <= CELLS)), "Grid counts")
            counts.append(g)
            measure.append(z["fixed_values"])
            previous.append(z["fixed_previous_values"])
            missing.append(z["fixed_invalid"])
    return np.stack(counts), np.stack(measure), np.stack(previous), np.stack(missing), matches


def populations(v):
    k, d, p = np.array([c.controls for c in plan.grid()]).T
    require(np.isfinite(v[:, 0, 0]).all() and np.isfinite(v[:, 6, 11]).all(), "Incomplete map")
    low = v[:, 0, 0] < 10e18
    return (p == 5) & low & (d < 0) & (k <= 1.35), (p == 5) & ~low, (p == 5) & low


def lag_table(counts, group):
    for threshold in (0.03, 0.05, 0.07, 0.08):
        a, b, c = (first(counts[group, :, j], threshold, 1) for j in (0, 2, 4))
        lead = a - np.maximum(b, c)
        require(np.isfinite(lead).all(), "Incomplete threshold crossings")
        yield {
            "fraction": threshold,
            "runs": len(lead),
            "both_electron_components_earlier": sum(lead > 0),
            "min_lead_us": lead.min(),
            "median_lead_us": np.median(lead),
            "max_lead_us": lead.max(),
        }


def summarize(counts, v, group):
    onset = first(counts[:, :, 0])
    same = group.reshape(-1, 4).any(axis=1)
    for index, power in enumerate(plan.POWERS):
        sub = v[index::4]
        t = onset[index::4]
        yield {
            "power_MW": power,
            "shapes": len(t),
            "sustained_events": np.isfinite(t).sum(),
            "dark_cell_1": (sub[:, 0, 0] < 10e18).sum(),
            "same_shapes": same.sum(),
            "same_shapes_events": np.isfinite(t[same]).sum(),
            "same_shapes_median_ne1_1e18": np.median(sub[same, 0, 0]) / 1e18,
            "same_shapes_inward_sep": (sub[same, 6, 11] < 0).sum(),
        }


def draw(g, v, corner, output):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink = "#172e44"
    teal = "#087d74"
    red = "#b64728"
    blue = "#22568f"
    muted = "#496273"
    fig = plt.figure(figsize=(12, 8), facecolor="white")
    fig.text(
        0.052,
        0.943,
        "5 MW   /   The dark corner tracks a late density failure",
        fontsize=20,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.052,
        0.898,
        "Deep XL MSE   ·   Cold starts, 2 µs per step   ·   Top: the same 63 shapes in the lower left of the atlas",
        fontsize=11,
        color=muted,
    )
    onset = first(g[:, :, 0])
    idx = np.arange(1020).reshape(15, 17, 4)[:7, :9, 3]

    def panel(ax, label):
        ax.set_title(label, fontsize=12, weight="bold", color=ink, loc="left", pad=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=muted, labelsize=9, length=0, pad=5)

    for j, (left, label, vals) in enumerate(
        [
            (0.078, "a   Mean electron density at −3.50 cm", v[idx, 0, 0] / 1e18),
            (0.563, "b   First sustained density failure (ms)", onset[idx] / 1000),
        ]
    ):
        ax = fig.add_axes((left, 0.535, 0.382, 0.275))
        panel(ax, label)
        ax.set_facecolor("#e9eef2")
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-0.5, 6.5)
        cmap = LinearSegmentedColormap.from_list(
            "metric", ["#a43d22", "#f7c276"] if j else ["#183c66", "#257f99", "#91cbb3"]
        )
        ax.imshow(
            vals, origin="lower", aspect="auto", cmap=cmap, vmin=0.9 if j else 0, vmax=1.9 if j else 45
        )
        ax.set_xticks(range(0, 9, 2), [f"{d:.2f}" for d in plan.DELTAS[:9:2]])
        ax.set_yticks(range(7), [f"{k:.2f}" for k in plan.KAPPAS[:7]])
        ax.set_xlabel("Signed triangularity δ", fontsize=10, color=muted)
        ax.set_ylabel("Elongation κ", fontsize=10, color=muted)
        for a, b in np.ndindex(vals.shape):
            value = vals[a, b]
            absent = not np.isfinite(value)
            text = "–" if absent else f"{value:.2f}" if j else f"{value:.1f}"
            color = muted if absent else "white" if value < (1.49 if j else 30) else ink
            ax.text(b, a, text, fontsize=9, color=color, ha="center", va="center")
        for i in np.arange(0.5, 8):
            ax.axvline(i, color="white", lw=1)
        for i in np.arange(0.5, 6):
            ax.axhline(i, color="white", lw=1)
    fig.text(0.078, 0.438, "10¹⁸ m⁻³   ·   1.802–2.000 ms, outboard midplane", color=muted, fontsize=10)
    fig.text(
        0.563,
        0.438,
        "–  No 20-frame interval above 5% nonpositive nₑ by 2 ms",
        color=muted,
        fontsize=10,
    )
    left = fig.add_axes((0.078, 0.123, 0.382, 0.218))
    panel(left, "c   Same geometry, different failure times")
    for i, color in [(3, red), (2, blue), (1, teal)]:
        left.plot(
            np.arange(1, 1001) * 0.002,
            100 * g[i, :, 0] / CELLS,
            lw=1.5,
            color=color,
            label=f"{plan.POWERS[i]:g} MW",
        )
    left.set(xlim=(0, 2), ylim=(-0.25, 17), xticks=[0, 0.5, 1, 1.5, 2], yticks=[0, 5, 10, 15])
    left.set_xlabel("Time from initial state (ms)  ·  κ = 1.10, δ = −0.60", fontsize=10, color=muted)
    left.set_ylabel("Nonpositive nₑ (% of grid)", color=muted, fontsize=10)
    right = fig.add_axes((0.563, 0.123, 0.382, 0.218))
    panel(right, "d   Electron temperature flags rise first")
    steps = np.arange(-30, 41)
    centers = onset[corner].astype(int) // 2 - 1
    cuts = g[corner][np.arange(len(centers))[:, None], centers[:, None] + steps] / CELLS * 100
    for col, name, color in [(2, "T∥e", blue), (4, "T⊥e", teal), (0, "nₑ", red)]:
        right.plot(steps * 2, np.median(cuts[:, :, col], axis=0), color=color, label=name, lw=1.8)
    right.set(xlim=(-60, 80), ylim=(-0.25, 17), yticks=[0, 5, 10, 15])
    right.set_xlabel("Time relative to density failure (µs)", fontsize=10, color=muted)
    right.set_ylabel("Median flagged (% of grid)", color=muted, fontsize=10)
    right.axvline(0, color=muted, lw=0.8, ls=":")
    for ax in (left, right):
        ax.grid(axis="y", color="#d9e3ea", lw=0.8)
        ax.axhline(5, color=muted, ls="--", lw=0.8)
        ax.legend(
            loc="upper left", ncol=1, fontsize=9, frameon=False, borderaxespad=0.25, handlelength=1.5
        )
    fig.text(
        0.052,
        0.028,
        "Panel d: 21 dark low-κ, negative-δ cases at 5 MW. Aligned on density, not temperature. Timing is descriptive, not causal.",
        fontsize=10,
        color=muted,
    )
    fig.savefig(output, dpi=150)
    plt.close(fig)


def export(pilot, reused, fresh, dest):
    guard(dest)
    g, v, prev, invalid, refs = load(pilot, reused, fresh)
    corner, rest, low = populations(v)
    t = first(g[:, :, 0])
    five = np.array([c.controls[2] == 5 for c in plan.grid()])
    event = np.isfinite(t)
    require(np.array_equal(event & five, low), "5 MW coverage")
    for frac in (0.02, 0.05, 0.1):
        for n in (20, 50):
            require(np.array_equal(np.isfinite(first(g[:, :, 0], frac, n)) & five, low), "Sensitivity")
    require(
        np.allclose(
            v[:, 0, 11] * v[:, 3, 11] * v[:, 10, 11] * v[:, 9, 11], v[:, 6, 11], rtol=1e-10, atol=0
        ),
        "Flux identity",
    )
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in [("power", summarize(g, v, corner)), ("lead", lag_table(g, corner))]:
        data = list(rows)
        with (dest / (name + ".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    for key, mask in [("corner", corner), ("outside low-density set", rest)]:
        print(
            key,
            mask.sum(),
            "inward",
            sum(v[mask, 6, 11] < 0),
            "nonpositive n radii",
            np.unique(invalid[mask, :2].any(axis=1).sum(axis=1)),
        )
        for name, series in [
            ("inner", v[:, 0, 0] / 1e18),
            ("sep", v[:, 0, 11] / 1e18),
            ("flux", v[:, 6, 11] / 1e20),
            ("sigma_ne", v[:, 0, 11] * v[:, 3, 11] / 1e18),
            ("sigma_v", v[:, 10, 11]),
            ("rho", v[:, 9, 11]),
            ("ne_bad_percent", 100 * g[:, -100:, 0].mean(axis=1) / CELLS),
        ]:
            print(name, np.round(np.percentile(series[mask], [0, 50, 100]), 5))
    paired = [r for i, r in refs.items() if corner[i]]
    print("matched", len(paired), "frames", sorted(c["stop"] for c in paired))
    for col in ("G", "M"):
        print(
            col,
            np.median(
                [[r[col][k][2][i][0] for k, i in [("1", 0), ("12", 0), ("12", 3)]] for r in paired],
                axis=0,
            ),
        )
    print(
        "onset µs",
        np.percentile(t[corner], [0, 50, 100]),
        "event counts up to 1, 1.4, 1.8, 2 ms",
        [(t[corner] <= end).sum() for end in (1000, 1400, 1800, 2000)],
    )
    print("1 MW first shape", prev[2, 0, 0] / 1e18, v[2, 0, 0] / 1e18, t[2])
    draw(g, v, corner, dest / "onset.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("pilot", "reused", "fresh", "dest"):
        parser.add_argument("--" + k, type=Path, required=True)
    export(**vars(parser.parse_args()))
