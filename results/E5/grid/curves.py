"""Reduce verified retrospective panels. Plot from the aggregate CSV alone."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
MODELS = ("xl-400k", "xl-1.6m", "xxl-1.6m")
LABELS = ("Original XL 400k", "XL 1.6M", "XXL 1.6M")
COLORS = ("#71449a", "#1766ad", "#078473")
STRIDES = (2500, 10000, 10000)
N = 100 * 36 * 24 * 16
BASE = "faft-zero-xl-400k"


def load(p):
    return json.loads(p.read_bytes())


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def flux(rows, truth):
    # One relative L1 per complete radial profile; no per-cell division or partial medians.
    errors = []
    reached = 0
    supported = 0
    for a, b in zip(rows, truth, strict=True):
        target = np.asarray(b["flux"], float)
        if target.shape != (34,) or not np.isfinite(target).all() or target[11] <= 0:
            raise ValueError("Bad Gkeyll reference")
        if a.get("failure"):
            continue
        x = np.asarray(a["flux"], float)
        if x.shape != (34,) or np.isinf(x).any():
            raise ValueError("Bad flux profile")
        if np.isfinite(x[11]):
            supported += 1
            reached += int(x[11] >= 0.5 * target[11])
        if np.isfinite(x).all():
            errors.append(np.abs(x - target).sum() / np.abs(target).sum())
    return {
        "profiles": len(errors),
        "median_relative_l1": float(np.median(errors)) if len(errors) == 16 else None,
        "sep_support": supported,
        "half_flux": reached,
    }


def admissibility(rows, limits):
    passed = 0
    corrections = []
    for r in rows:
        if r.get("failure"):
            continue
        counts = np.asarray(r["counts"])
        sse = np.asarray(r["sse"], float)
        if (
            counts.shape != (6,)
            or counts.dtype.kind not in "iu"
            or (counts < 0).any()
            or (counts > N).any()
            or sse.shape != (9,)
            or not np.isfinite(sse).all()
            or (sse < 0).any()
            or sse[-1] != 0
        ):
            raise ValueError("Bad validity statistics")
        corrections.append(sse)
        passed += int((counts / N <= limits["grid_fraction_limit"]).all())
    if len(corrections) < 16:
        return passed, None, [None] * 9
    by_field = np.mean(corrections, axis=0) / (9 * N)
    return passed, float(by_field.sum()), by_field.tolist()


def power(rows, truth, limits):
    results = {}
    for site, tests in limits["power_log_tolerance"].items():
        for name, tol in tests.items():
            errors = []
            for a, b in zip(rows, truth, strict=True):
                if a.get("failure") or a["power"] is None:
                    continue
                v, w = (row["power"][site][name] for row in (a, b))
                if not 0 < w < np.inf:
                    raise ValueError("Bad Gkeyll power")
                if 0 < v < np.inf:
                    errors.append(abs(np.log(v) - np.log(w)))
            results[site, name] = (float(np.median(errors)) if len(errors) == 16 else None, tol)
    if len(results) != 21:
        raise ValueError("Expected seven powers at three sites")
    return results


def summarize(model, step, mode, rows, truth, limits, common):
    if len(rows) != 16 or len(truth) != 16 or model not in MODELS or mode not in ("warm", "cold"):
        raise ValueError("Expected a complete validation panel")
    done = sum(not r.get("failure") for r in rows)
    f = flux(rows, truth)
    out = {
        "model": model,
        "step": step,
        "targets": 4 * step,
        "mode": mode,
        "completed": done,
        **f,
        "power_support": None,
        "power_pass": None,
        "grid_pass": None,
        "correction_mse": None,
        "train32_power_pass": None,
        "train32_grid_pass": None,
    }
    if mode == "cold":
        return out, None, None
    out["half_flux"] = None
    out["sep_support"] = None
    out["grid_pass"], out["correction_mse"], contributions = admissibility(rows, limits)
    out["train32_grid_pass"] = admissibility(rows, common)[0]
    tests = power(rows, truth, limits)
    out["power_support"] = sum(v is not None for v, _ in tests.values())
    out["power_pass"] = sum(v is not None and v <= t for v, t in tests.values())
    out["train32_power_pass"] = sum(
        v is not None and v <= common["power_log_tolerance"][s][k] for (s, k), (v, _) in tests.items()
    )
    return out, tests, contributions


def endpoint_check(j, rows, tests, ids):
    from e0.reference import POSITIVE

    results = ROOT.parents[1]
    src = results / ("E5/physics" if j else "E3/fidelity")
    label = MODELS[j] if j else BASE
    if j:
        counts = {
            (r["run"], r["field"]): int(r["invalid"])
            for r in read(src / "violations.csv")
            if r["model"] == label and r["window"] == "warm"
        }
    else:
        counts = {
            (r["run"], k): int(r["grid_" + k])
            for r in read(src / "validity.csv")
            if r["checkpoint"] == label
            for k in POSITIVE
        }
    for sid, row in zip(ids, rows, strict=True):
        np.testing.assert_array_equal(row["counts"], [counts[sid, k] for k in POSITIVE])
    previous = {
        (r["site"], r["metric"]): r
        for r in read(src / "power.csv")
        if r.get("model", r.get("checkpoint")) == label and r["group"] == "all"
    }
    for key, (val, threshold) in tests.items():
        r = previous[key]
        np.testing.assert_allclose(
            [val, threshold], [float(r["median_abs_log"]), float(r["train_p90_abs_log"])], rtol=1e-8
        )
        if int(r["within_tolerance"]) != int(val <= threshold):
            raise ValueError("Endpoint power mismatch")


def export(source, dest):
    from forecast import data, exports
    from grid_path import order

    ids = [c.sid for c in exports.cohort("validation")]
    saved = load(source / "post/endpoints.json")
    if set(saved) != set(ids):
        raise ValueError("Missing endpoint")
    truth = [saved[s]["truth"] for s in ids]
    common = load(ROOT.parents[1] / "E3/setup.json")["rules"]
    limits = load(source.parent / "e5run/calibration.json")
    manifest = load(source / "grid.json")
    rows, fields = [], []
    plan = order()
    for mode, worker in (("warm", "w01"), ("cold", "w02")):
        for p in sorted((source / worker / "evidence").glob("*/scores.json")):
            r = load(p)
            model, step = plan[p.parent.name]
            if (
                (r["model"], r["step"], r["mode"], r["key"]) != (model, step, mode, p.parent.name)
                or r["checkpoint"] != manifest["weights"][r["key"]]["sha256"]
                or [row["sid"] for row in r["rows"]] != ids
                or [row["marker"] for row in r["rows"]]
                != manifest["identities"][model]["settings"]["validation_markers"]
            ):
                raise ValueError("Unexpected report")
            out, _, parts = summarize(
                model, step, mode, r["rows"], truth, limits if model != MODELS[0] else common, common
            )
            rows.append(out)
            if parts is not None:
                fields.append(
                    {"model": model, "step": step, **dict(zip(data.FIELDS, parts, strict=True))}
                )
    for j, model in enumerate(MODELS):
        # Original cold control and E5 endpoint profiles are already public, at 9 significant figures.
        previous = read(ROOT.parents[1] / ("E5/physics/profiles.csv" if j else "E4b/profiles.csv"))
        col = ("original", "xl", "xxl")[j]
        for mode, window in (("warm", "warm"), ("cold", "tail")):
            table = {
                (r["run"], int(r["cell"])): r
                for r in previous
                if r["metric"] == "exb_turb" and r["window"] == window
            }
            if len(table) != 544:
                raise ValueError("Incomplete historical flux panel")
            panel = []
            for sid, ref in zip(ids, truth, strict=True):
                profile = [table[sid, i] for i in range(1, 35)]
                np.testing.assert_allclose(ref["flux"], [float(r["B"]) for r in profile], rtol=1e-8)
                v = [float(r[col]) for r in profile]
                if mode == "warm":
                    np.testing.assert_allclose(saved[sid][model]["flux"], v, rtol=1e-8)
                panel.append(saved[sid][model] if mode == "warm" else {"flux": v})
            step = 40 * STRIDES[j]
            out, tests, parts = summarize(
                model, step, mode, panel, truth, limits if j else common, common
            )
            rows.append(out)
            if mode == "warm":
                endpoint_check(j, panel, tests, ids)
                fields.append(
                    {"model": model, "step": step, **dict(zip(data.FIELDS, parts, strict=True))}
                )
    if len({(r["model"], r["step"], r["mode"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate checkpoint")
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "curves.csv", sorted(rows, key=lambda r: (r["model"], r["step"], r["mode"])))
    write(dest / "contributions.csv", sorted(fields, key=lambda r: (r["model"], r["step"])))
    _, mse, parts = admissibility(truth, common)
    write(dest / "reference.csv", [{"gkeyll_mse": mse, **dict(zip(data.FIELDS, parts, strict=True))}])


def series(rows, j, mode, key, scale):
    """Keep absent checkpoints separate from present but undefined statistics."""
    expected = np.arange(1, 41) * STRIDES[j]
    panel = [r for r in rows if r["model"] == MODELS[j] and r["mode"] == mode]
    by_step = {int(r["step"]): r for r in panel}
    if len(by_step) != len(panel) or not set(by_step) <= set(expected):
        raise ValueError("Unexpected checkpoint grid")
    absent = np.array([step not in by_step for step in expected])
    y = np.full(40, np.nan)
    for i, step in enumerate(expected):
        if absent[i]:
            continue
        r = by_step[step]
        if r[key] and (key != "power_pass" or r["power_support"] == "21"):
            y[i] = float(r[key]) * scale
    return expected / 1000, y, absent


def plot(folder):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    rows = read(folder / "curves.csv")
    ref = float(read(folder / "reference.csv")[0]["gkeyll_mse"])
    fig, axes = plt.subplots(3, 2, figsize=(12, 9.5), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.835, bottom=0.115, wspace=0.21, hspace=0.46)
    fig.text(0.05, 0.955, "Physical quality over training", fontsize=20, weight="bold", color="#172e49")
    for j, (label, c) in enumerate(zip(LABELS, COLORS, strict=True)):
        fig.text(0.055 + j * 0.18, 0.91, "●  " + label, color=c, fontsize=11, weight="bold")
    counts = [sum(r["mode"] == m for r in rows) for m in ("cold", "warm")]
    fig.text(
        0.97,
        0.91,
        f"Cold {counts[0]}/120   ·   Warm {counts[1]}/120 checkpoints",
        ha="right",
        fontsize=10,
        color="#304967",
    )
    panels = [
        ("cold", "median_relative_l1", "Cold · radial flux error", 100),
        ("warm", "median_relative_l1", "Warm · radial flux error", 100),
        ("cold", "half_flux", "Cold · ≥ half the separatrix flux", 1),
        ("warm", "power_pass", "Warm · fluctuation power", 1),
        ("warm", "grid_pass", "Warm · whole-grid passes", 1),
        ("warm", "correction_mse", "Warm · physical correction MSE", 1e6),
    ]
    for ax, (mode, key, title, scale) in zip(axes.flat, panels, strict=True):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dbe5ed", lw=0.8)
        ax.tick_params(length=0, pad=6, colors="#39526c", labelsize=9)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color="#172e49", pad=10)
        cap = 21 if key == "power_pass" else 16
        unit = f"of {cap}  ↑" if scale == 1 else ("%  ↓" if scale == 100 else "×10⁻⁶  ↓")
        ax.set_title(unit, loc="right", color="#52677e", fontsize=10, pad=10)
        if scale == 1:
            ax.set_ylim(-0.6, cap + 0.7)
            ax.set_yticks([0, 5, 10, 15, 21] if cap == 21 else range(0, 17, 4))
        else:
            ax.set_ylim(bottom=0, auto=True)
        log_mse = scale == 1e6 and all(float(r[key]) > 0 for r in rows if r["mode"] == mode and r[key])
        if log_mse:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        if scale == 1e6:
            ax.axhline(ref * scale, color="#586a80", lw=1, ls="--", zorder=1)
        for j, c in enumerate(COLORS):
            x, y, absent = series(rows, j, mode, key, scale)
            for mask, marker in ((absent, "x"), (~absent & ~np.isfinite(y), "|")):
                missing = x[mask]
                if missing.size:
                    ax.scatter(
                        missing,
                        np.full_like(missing, -0.07 - j * 0.045),
                        transform=ax.get_xaxis_transform(),
                        color=c,
                        marker=marker,
                        s=36,
                        clip_on=False,
                    )
            # Different marker outlines keep exact ties visible. Never offset actual steps.
            ax.plot(x, y, color=c, lw=1.45, alpha=0.88, zorder=2)
            ax.scatter(
                x,
                y,
                marker=("s", "o", "o")[j],
                s=(32, 51, 16)[j],
                facecolor="white" if j == 1 else c,
                edgecolor=c,
                lw=1.4,
                zorder=3 + j,
            )
        if scale != 1 and not log_mse:
            ax.set_ylim(bottom=0)
        ax.set_xlim(-4, 408)
        ax.set_xticks(np.arange(0, 401, 50))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}k" if x else "0"))
    fig.text(
        0.52,
        0.055,
        "Optimizer updates   ·   4 sampled training targets per update",
        ha="center",
        fontsize=11,
        color="#172e49",
    )
    fig.text(
        0.52,
        0.017,
        "16 validation runs  ·  Tick: incomplete support  ·  ×: missing checkpoint panel  ·  Dashed: Gkeyll  ·  Fit-specific limits",
        ha="center",
        fontsize=9,
        color="#52677e",
    )
    fig.savefig(folder / "curves.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--dest", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.source:
        export(args.source, args.dest)
    plot(args.dest)
