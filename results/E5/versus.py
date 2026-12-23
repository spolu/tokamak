"""Compare E5 with the original E2d XL schedules in a common train32 error scale."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from results.E5 import progress

ROOT = Path(__file__).parent
ORIGINALS = {
    "xl-400k": ("double", "bf8193adb78bb4f449056cbe7c467afe3f9d6140", 400_000),
    "xl-1m": ("big", "eaebfef053b3c9c405ad5012b1b2e2a77f424e54", 1_000_000),
}
STYLES = {
    **progress.RUNS,
    "xl-400k": ("XL 400k", "#433c54"),
    "xl-1m": ("XL 1M", "#a84e98"),
}


def load(p):
    return json.loads(p.read_bytes())


def on_scale(values, source, target):
    """Change MSE units per field before averaging. A common mean shift cancels."""
    x, a, b = [np.asarray(v, dtype=float) for v in (values, source, target)]
    if (
        x.shape != (3, 16, 9)
        or a.shape != (9,)
        or b.shape != (9,)
        or not np.isfinite(x).all()
        or not np.isfinite([a, b]).all()
        or (x < 0).any()
        or (a <= 0).any()
        or (b <= 0).any()
    ):
        raise ValueError("Invalid run, metric, field or scale")
    return x * (a / b) ** 2


def export(evidence, xl400, xl1m, dest):
    from forecast import data, exports, panels

    from results.E4b.forecasts import METRICS, reduce_full

    if exports.digest(panels.SCALE_FILE) != panels.SCALE_PIN:
        raise ValueError("Changed E0 train32 scales")
    scale = load(panels.SCALE_FILE)["moment9"]
    current = load(evidence / "panel/scales.json")
    ids = [c.sid for c in exports.cohort("validation")]
    markers = load(xl400 / "identity.json")["settings"]["validation_markers"]
    if tuple(scale["fields"]) != data.FIELDS or len(set(markers)) != len(ids):
        raise ValueError("Invalid field order or validation roster")
    rows = []

    def check(folder, panel, n):
        identity = load(folder / "identity.json")
        cfg = identity["settings"]
        if (
            identity["panel"] != panel
            or identity["split"] != exports.PIN
            or tuple(identity["field_order"]) != data.FIELDS
            or identity["history"] != 4
            or identity["model"]["variant"] != "faft-zero"
            or cfg["validation_markers"] != markers
            or cfg["monitor_per_run"] != 16
            or (cfg["updates"] * 4, cfg["batch"], cfg["horizon"], cfg["seed"]) != (n, 4, 1, 17)
        ):
            raise ValueError("Mismatched validation contract")
        return identity

    def row(run, scope, step, values):
        return {
            "run": run,
            "scope": scope,
            "step": step,
            "targets": step * 4,
            **dict(zip(progress.METRICS, values, strict=True)),
        }

    for run, folder in zip(ORIGINALS, (xl400, xl1m), strict=True):
        job, rev, n = ORIGINALS[run]
        identity = check(folder, "train32", n)
        if identity["revision"] != rev or identity["settings"]["support_history"] != 32:
            raise ValueError("Wrong E2d control")
        np.testing.assert_array_equal(identity["transforms"]["fields"]["std"], scale["std"])
        with (ROOT.parent / "E2d" / job / "losses.csv").open() as stream:
            published = [v for v in csv.DictReader(stream) if v["job"] == "xl"]
        for scope, stride in (("monitor", 10000), ("full", 100000)):
            selected = [v for v in published if v["scope"] == scope and int(v["examples"]) > 0]
            if [int(v["examples"]) for v in selected] != list(range(stride, n + 1, stride)):
                raise ValueError("Missing historical checkpoint")
            for v in selected:
                step = int(v["step"])
                mon = load(folder / f"monitor/{step:05}.json")
                rec = mon if scope == "monitor" else load(folder / f"scores/{step:05}.json")
                if (
                    step * 4 != int(v["examples"])
                    or rec["curve"]["scope"] != scope
                    or rec["curve"]["step"] != step
                    or not mon["checkpoint_sha256"]
                    or mon["checkpoint_sha256"] != rec["checkpoint_sha256"]
                ):
                    raise ValueError("Unmatched control scores")
                values = [float(v[k]) for k in METRICS]
                np.testing.assert_allclose(values, [rec["curve"][k] for k in METRICS], rtol=1e-12)
                if scope == "full":
                    np.testing.assert_allclose(values, reduce_full(rec).mean(axis=(1, 2)), rtol=1e-12)
                rows.append(row(run, scope, step, values))

    with (dest / "progress.csv").open() as f:
        active = list(csv.DictReader(f))
    for run in progress.RUNS:
        folder = evidence / run
        identity = check(folder, "train220", 3_200_000 if run == "xl-3.2m" else 1_600_000)
        cfg = identity["settings"]
        if cfg["run"] != run or cfg["startup"]["evaluation_support_history"] != 32:
            raise ValueError("Wrong E5 run or score support")
        sigma = identity["transforms"]["fields"]["std"]
        np.testing.assert_array_equal(sigma, current["fields"]["std"])
        for v in active:
            if v["run"] != run or not int(v["step"]):
                continue
            step, scope = int(v["step"]), v["scope"]
            mon = load(folder / f"monitor/{step:06}.json")
            rec = mon if scope == "monitor" else load(folder / f"scores/{step:06}.json")
            c = rec["curve"]
            if (c["step"], c["scope"], c["examples"]) != (step, scope, 4 * step) or c[
                "checkpoint_sha256"
            ] != mon["curve"]["checkpoint_sha256"]:
                raise ValueError("Mismatched E5 score")
            expected = progress.reduce_record(rec, ids, scope == "full")
            np.testing.assert_allclose(
                expected.mean(1), [float(v[k]) for k in progress.METRICS], rtol=1e-12
            )
            reset = np.asarray([r["errors"][0] for r in rec["validation"]["by_run"]])
            leads = np.asarray([r["errors"] for r in rec["four"]["by_run"]])
            values = np.stack([reset, leads.mean(1), leads[:, -1]])
            np.testing.assert_allclose(values.mean(2), expected, rtol=1e-12)
            common = on_scale(values, sigma, scale["std"])
            rows.append(row(run, scope, step, common.mean(axis=(1, 2))))
    with (dest / "vs-xl.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    with (dest / "vs-xl.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["targets"]) >= 40000]
    stop = max(int(r["targets"]) for r in rows) / 1000
    ticks = [x for x in (40, 80, 120, 200, 300, 400, 600, 1000, 1600, 2400, 3200) if x <= stop]
    ink, muted = "#183047", "#4d6378"
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.6), sharex=True)
    fig.subplots_adjust(left=0.061, right=0.987, top=0.715, bottom=0.206, wspace=0.25)
    fig.text(
        0.028,
        0.923,
        "FAFT validation error at equal training exposure",
        size=18,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.985, 0.93, "Lower is better   ·   Common train32 scale", ha="right", size=11, color=muted
    )
    for x, label, group, original in (
        (0.028, "E5   /   220 runs", progress.RUNS, False),
        (0.61, "E2d   /   32 runs", ORIGINALS, True),
    ):
        fig.text(x, 0.832, label, color=muted, size=11, weight="bold")
        artists = [
            Line2D(
                [],
                [],
                color=STYLES[k][1],
                lw=2,
                ls="--" if original else "-",
                label=STYLES[k][0],
                marker="s" if original else "o",
                mfc="white" if original else STYLES[k][1],
                mew=1.3,
                ms=5,
            )
            for k in group
        ]
        fig.legend(
            handles=artists,
            ncol=len(artists),
            loc="center left",
            bbox_to_anchor=(x + 0.104, 0.842),
            frameon=False,
            labelcolor=ink,
            fontsize=11,
            columnspacing=1.4,
        )
    for ax, (metric, title) in zip(axes, progress.METRICS.items(), strict=True):
        ax.set_title(title, loc="left", color=ink, fontsize=13, weight="bold", pad=10)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_axisbelow(True)
        ax.grid(color="#e1e8ed", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=muted, labelsize=10)
        for run in [*ORIGINALS, *progress.RUNS]:
            color = STYLES[run][1]
            old = run in ORIGINALS
            for scope in ("monitor", "full"):
                part = [r for r in rows if r["run"] == run and r["scope"] == scope]
                x = [int(r["targets"]) / 1000 for r in part]
                y = [float(r[metric]) for r in part]
                if scope == "monitor":
                    ax.plot(
                        x,
                        y,
                        color=color,
                        lw=1.55 if old else 1.95,
                        alpha=0.78 if old else 0.92,
                        ls="--" if old else "-",
                    )
                else:
                    ax.scatter(
                        x,
                        y,
                        s=31 if old else 47,
                        marker="s" if old else "o",
                        facecolors="white" if old else color,
                        edgecolors=color if old else "white",
                        linewidths=1.4 if old else 0.85,
                        zorder=4,
                    )
        ax.set_xlim(38, stop * 1.07)
        ax.set_xticks(ticks, labels=[str(x) for x in ticks])
        lo, hi = ax.get_ylim()
        vals = [
            z * 10.0**p
            for p in range(-5, 0)
            for z in (1, 1.5, 2, 3, 4, 5, 6, 8)
            if lo < z * 10.0**p < hi
        ]
        ax.set_yticks(vals, labels=[f"{v:g}" for v in vals])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
    axes[0].set_ylabel("Validation MSE", color=muted)
    fig.text(
        0.52,
        0.092,
        "Sampled training targets (thousands)   ·   4 targets per optimizer update",
        ha="center",
        size=11,
        color=ink,
    )
    fig.text(
        0.52,
        0.027,
        "Lines: fixed monitors.   Markers: full validation.   Both axes logarithmic.   Each run stops at its latest observation.",
        ha="center",
        size=10.5,
        color=muted,
    )
    fig.savefig(dest / "vs-xl.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, nargs=3, metavar=("E5", "XL400", "XL1M"))
    parser.add_argument("--dest", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.source:
        export(*args.source, args.dest)
    plot(args.dest)
