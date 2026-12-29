"""Summarize the frozen 1,020-point replay without loading any held-out measurements."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import shaping_grid as plan
from forecast.exports import digest
from freerun import startup_metrics

from .comparison import CHECKPOINT
from .profiles import METRICS, guard, require

CALIBRATION = "903336ecd5c38e08f43c0ec14cecc98165200f379a71a7a70cf08fbcbc378adb"


def load(pilot, dense, calibration):
    guard(pilot, dense, calibration)
    require(digest(calibration) == CALIBRATION, "Calibration")
    limits = np.array(json.loads(calibration.read_bytes())["grid_fraction_limit"])
    ledgers = {root: json.loads((root / "result.json").read_bytes()) for root in (pilot, dense)}
    require(all(v["status"] == "complete" for v in ledgers.values()), "Missing terminal result")
    rows = []
    for c in plan.grid():
        root, sid = (pilot, c.original) if c.kind == "pilot" else (dense, c.sid)
        key = f"stats/{sid}.npz"
        records = ledgers[root]["artifacts"]
        require(digest(root / key) == records[key]["sha256"], "Report digest")
        with np.load(root / key, allow_pickle=False) as z:
            require(
                str(z["sid"]) == sid
                and str(z["checkpoint"]) == CHECKPOINT
                and str(z["prediction"]) == records[f"pred/{sid}.npy"]["sha256"]
                and tuple(z["metrics"]) == startup_metrics.METRICS,
                "Provenance",
            )
            if root == dense:
                require(tuple(z["controls"]) == c.controls and str(z["kind"]) == c.kind, "Point")
            require(
                int(z["valid"]) == int(z["fixed_end"]) == 1000 and not str(z["reason"]),
                "Incomplete trajectory",
            )
            counts = z["grid"]
            require(counts.shape == (1000, 6), "Grid coverage")
            bad = z["fixed_invalid"][:2].any(axis=0)
            cols = [startup_metrics.METRICS.index(k) for k in METRICS]
            values = z["fixed_values"][cols].T / np.array([a[2] for a in METRICS.values()])
            require(
                values.shape == (34, 6)
                and np.isnan(values[bad]).all()
                and np.isfinite(values[~bad]).all(),
                "Support mismatch",
            )
            rows.append((values, counts.mean(axis=0) / 13824 > limits))
    return tuple(np.stack(group) for group in zip(*rows, strict=True))


def summarize(profiles, failures):
    require(profiles.shape == (1020, 34, 6) and failures.shape == (1020, 6), "Incomplete panel")
    masks = {
        "all": np.ones(1020, dtype=bool),
        "reused": np.array([c.kind == "pilot" for c in plan.grid()]),
    }
    masks["new_replays"] = ~masks["reused"]
    for power in plan.POWERS:
        masks[f"{power:g}MW"] = np.array([c.controls[2] == power for c in plan.grid()])
    for label, mask in masks.items():
        v, f = profiles[mask], failures[mask]
        ok = np.isfinite(v).all(axis=2)
        # Interior cells are 1–34. Cell 12 is the first open midplane sample.
        sep = v[:, 11]
        yield {
            "group": label,
            "runs": len(v),
            "complete_profiles": ok.all(axis=1).sum(),
            "supported_radii": ok.sum(),
            "total_radii": ok.size,
            "supported_sep": ok[:, 11].sum(),
            "inward_sep_particle": (sep[:, 3] < 0).sum(),
            "inward_sep_ion_heat": (sep[:, 5] < 0).sum(),
            "negative_Te_radii": (v[:, :, 1] < 0).sum(),
            "negative_Ti_radii": (v[:, :, 2] < 0).sum(),
            "whole_grid_passes": (~f.any(axis=1)).sum(),
            **{
                f"fail_{key}": n
                for key, n in zip(
                    ("ne", "ni", "Tpar_e", "Tpar_i", "Tperp_e", "Tperp_i"), f.sum(axis=0), strict=True
                )
            },
        }


def power_order(profiles):
    curves = profiles[:, 11].reshape(255, 4, len(METRICS))
    for k, v in zip(METRICS, curves.transpose(2, 0, 1), strict=True):
        available = np.isfinite(v).all(axis=1)
        x = v[available]
        yield {
            "quantity": k,
            "supported_shapes": len(x),
            "total_shapes": len(v),
            "strictly_increasing": (np.diff(x, axis=1) > 0).all(axis=1).sum(),
            "median_5_minus_0.1": float(np.median(x[:, -1] - x[:, 0])) if len(x) else None,
        }


def quantiles(profiles):
    curves = profiles[:, 11].reshape(255, 4, len(METRICS))
    require(np.isfinite(curves).all(), "Need every separatrix measurement")
    for j, key in enumerate(METRICS):
        for i, power in enumerate(plan.POWERS):
            a, b, c = np.percentile(curves[:, i, j], [10, 50, 90])
            yield {"quantity": key, "power_MW": power, "p10": a, "median": b, "p90": c}


def draw(rows, dest):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.9))
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.15, top=0.76, hspace=0.74, wspace=0.31)
    ink, muted, teal = "#122842", "#50677c", "#087979"
    fig.text(0.045, 0.92, "Deep XL MSE   /   Separatrix at 2 ms", fontsize=21, weight="bold", color=ink)
    fig.text(
        0.045,
        0.865,
        "1,020 predictions   ·   Each point is the median across 255 shapes. Bars span the 10th–90th percentiles.",
        fontsize=12,
        color=muted,
    )
    for ax, (key, (name, unit, _)) in zip(axes.flat, METRICS.items(), strict=True):
        group = [r for r in rows if r["quantity"] == key]
        require([r["power_MW"] for r in group] == list(plan.POWERS), "Power order")
        ax.set_title(name, loc="left", color=ink, weight="bold", fontsize=12, pad=14)
        ax.text(1, 1.08, unit, ha="right", va="bottom", fontsize=9, color=muted, transform=ax.transAxes)
        ax.set_xticks(range(4), labels=["0.1", "0.5", "1", "5"])
        ax.set_xlim(-0.48, 3.48)
        ax.tick_params(length=0, pad=6, colors=muted)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce5eb", linewidth=0.7)
        ax.set_axisbelow(True)
        for i, r in enumerate(group):
            ax.vlines(i, r["p10"], r["p90"], color="#86c7c7", linewidth=5)
            ax.scatter(i, r["median"], color=teal, s=80, edgecolor="white", zorder=3)
        if key in ("Qe", "Qi", "exb_turb"):
            ax.axhline(0, color=muted, lw=1)
    fig.text(
        0.045,
        0.047,
        "Heating power (MW)   ·   Model only, not Gkeyll validation. Shape spread is not an uncertainty interval.",
        color=muted,
        fontsize=11,
    )
    fig.savefig(dest, dpi=140)
    plt.close(fig)


def export(pilot, dense, calibration, dest):
    guard(dest)
    profiles, failures = load(pilot, dense, calibration)
    dest.mkdir(parents=True, exist_ok=True)
    points = list(quantiles(profiles))
    draw(points, dest / "dense.png")
    for name, rows in (
        ("dense-support", summarize(profiles, failures)),
        ("dense-power", power_order(profiles)),
        ("dense-quantiles", points),
    ):
        data = list(rows)
        with (dest / (name + ".csv")).open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "dense", "calibration", "dest"):
        parser.add_argument("--" + key, type=Path, required=True)
    export(**vars(parser.parse_args()))
