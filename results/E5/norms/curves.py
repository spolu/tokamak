"""Compare verified E5 XXL norms against the archived MSE endpoint schedule. No inference."""

import argparse
from pathlib import Path

import numpy as np

from ..grid import curves as grid
from ..progress import METRICS, reduce_record

HERE = Path(__file__).parent
CONTROL = "xxl-1.6m"
STYLES = {
    "mse": ("MSE · control", "#405675"),
    "rmse": ("A · RMSE", "#00847d"),
    "mae": ("B · MAE", "#c14c12"),
    "relative": ("C · Relative L2", "#8055b0"),
}
PANELS = (
    ("cold", "median_relative_l1", "Cold · radial flux error", 100),
    ("warm", "median_relative_l1", "Warm · radial flux error", 100),
    ("cold", "half_flux", "Cold · ≥ half the separatrix flux", 1),
    ("warm", "power_pass", "Warm · fluctuation power", 1),
    ("warm", "grid_pass", "Warm · whole-grid passes", 1),
    ("warm", "correction_mse", "Warm · correction MSE", 1e6),
)


def short_rows(source, control, ids):
    """Only validation MSE is compared. Each run contributes equally at every scope."""
    anchor = {}
    for name in STYLES:
        folder = control / CONTROL if name == "mse" else source / name
        links = {}
        for kind, scope, start, stride in [
            ("monitor", "monitor", 0, 10000),
            ("scores", "full", 50000, 50000),
        ]:
            for i, path in enumerate(sorted((folder / kind).glob("*.json"))):
                record = grid.load(path)
                c = record["curve"]
                step = start + stride * i
                if (
                    step > 400000
                    or int(path.stem) != step
                    or (c["scope"], c["step"], c["examples"]) != (scope, step, 4 * step)
                    or (step and len(c["checkpoint_sha256"]) != 64)
                ):
                    raise ValueError("Wrong checkpoint or missing score")
                if scope == "monitor":
                    links[step] = c["checkpoint_sha256"]
                if links.get(step) != c["checkpoint_sha256"]:
                    raise ValueError("Different monitored and full checkpoints")
                x = reduce_record(record, ids, scope == "full")
                key = scope, step
                if name == "mse":
                    anchor[key] = x
                if key not in anchor:
                    raise ValueError("Missing MSE comparison")
                row = {"model": name, "step": step, "targets": step * 4, "scope": scope}
                for j, metric in enumerate(METRICS):
                    row[metric] = x[j].mean()
                    row[metric + "_wins"] = (
                        int((x[j] < anchor[key][j]).sum()) if name != "mse" else None
                    )
                yield row


def physics_rows(source, truth_file, ids):
    """Use the same 16 references and grid reducer. Missing checkpoints remain absent."""
    saved = grid.load(truth_file)
    if set(saved) != set(ids):
        raise ValueError("Unexpected validation cases")
    truth = [saved[s]["truth"] for s in ids]
    limits = grid.load(source / "panel/calibration.json")
    common = grid.load(HERE.parents[1] / "E3/setup.json")["rules"]
    for r in grid.read(HERE.parent / "grid/curves.csv"):
        if r["model"] == CONTROL:
            yield r | {"model": "mse"}
    for name in list(STYLES)[1:]:
        identity = grid.load(source / name / "identity.json")
        settings = identity["settings"]
        if settings["run"] != name or settings["updates"] != 400000 or identity["panel"] != "train220":
            raise ValueError("Wrong norm identity")
        for path in sorted((source / "grid" / name).glob("*/scores.json")):
            report = grid.load(path)
            step = int(path.parent.name)
            monitor = grid.load(source / name / f"monitor/{step:06}.json")["curve"]
            if (
                step != report["step"]
                or name != report["run"]
                or monitor["checkpoint_sha256"] != report["checkpoint"]
                or monitor["step"] != step
                or step % 10000
                or not 0 < step <= 400000
            ):
                raise ValueError("Unmatched physics panel")
            for mode in ("warm", "cold"):
                cases = report[mode]
                if [r["sid"] for r in cases] != ids or [r["marker"] for r in cases] != settings[
                    "validation_markers"
                ]:
                    raise ValueError("Mismatched validation inputs")
                # The reducer's model label selects the E5 XXL reference family, not the loss.
                r, _, _ = grid.summarize(CONTROL, step, mode, cases, truth, limits, common)
                yield r | {"model": name}


def export(source, control, truth_file, dest):
    from forecast.exports import cohort

    ids = [c.sid for c in cohort("validation")]
    forecasts = list(short_rows(source, control, ids))
    physics = list(physics_rows(source, truth_file, ids))
    if not all(any(r["model"] == name and r["step"] == 0 for r in forecasts) for name in STYLES):
        raise ValueError("Incomplete initial scores")
    keys = [(r["model"], int(r["step"]), r["mode"]) for r in physics]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate physical score")
    dest.mkdir(exist_ok=True, parents=True)
    grid.write(dest / "forecasts.csv", forecasts)
    grid.write(dest / "physics.csv", physics)


def plot(dest, *, physics):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    stem = "physics" if physics else "forecasts"
    rows = grid.read(dest / f"{stem}.csv")
    fields = PANELS if physics else [("monitor", key, title, 1) for key, title in METRICS.items()]
    fig, grid_axes = plt.subplots(
        3 if physics else 1,
        2 if physics else 3,
        figsize=(13.5, 10.1 if physics else 5.2),
        squeeze=False,
        sharex=True,
    )
    fig.subplots_adjust(
        left=0.07,
        right=0.975,
        top=0.83 if physics else 0.68,
        bottom=0.11 if physics else 0.19,
        wspace=0.21,
        hspace=0.43,
    )
    ink, soft = "#172f47", "#52677a"
    fig.text(
        0.03,
        0.946 if physics else 0.9,
        "XXL 1.6M · "
        + ("Physical quality by training loss" if physics else "Validation MSE by training loss"),
        color=ink,
        size=18,
        weight="bold",
    )
    handles = [
        Line2D([], [], lw=2, marker="o", color=color, label=label) for label, color in STYLES.values()
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.022, 0.90 if physics else 0.8),
        ncol=4,
        frameon=False,
    )
    field = "mode" if physics else "scope"
    for ax, (mode, key, title, factor) in zip(grid_axes.flat, fields, strict=True):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe7ed")
        ax.tick_params(length=0, pad=5, labelsize=9, colors=soft)
        ax.set_title(title, loc="left", color=ink, size=11.5, pad=9, weight="bold")
        if physics and factor == 1:
            cap = 21 if key == "power_pass" else 16
            ax.set_ylim(-0.7, cap + 0.7)
            ax.set_yticks([0, 5, 10, 15, 21] if cap == 21 else range(0, 17, 4))
            ax.set_title(f"of {cap}  ↑", loc="right", color=soft, size=10, pad=9)
        if factor == 100:
            ax.set_title("%  ↓", loc="right", color=soft, size=10, pad=9)
            ax.set_ylim(bottom=0, auto=True)
        if key == "correction_mse":
            ref = float(grid.read(HERE.parent / "grid/reference.csv")[0]["gkeyll_mse"])
            ax.axhline(ref * factor, ls=":", color=soft, lw=1.1)
            ax.set_title("×10⁻⁶  ↓", loc="right", color=soft, size=10, pad=9)
        if not physics or key == "correction_mse":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        for i, (name, (_, color)) in enumerate(STYLES.items()):
            points = {int(r["targets"]): r for r in rows if r["model"] == name and r[field] == mode}
            xs = np.arange(40000, 1600001, 40000)
            ys = np.array([float(points.get(t, {}).get(key) or "nan") * factor for t in xs])
            ax.plot(xs / 1000, ys, ".-", color=color, lw=1.6, ms=5)
            if physics:
                missing = [
                    t / 1000
                    for t, p in points.items()
                    if not p[key]
                    or (key == "power_pass" and int(p["power_support"]) < 21)
                    or (key == "half_flux" and int(p["sep_support"]) < 16)
                ]
                ax.plot(
                    missing,
                    [-0.026 - i * 0.021] * len(missing),
                    "|",
                    color=color,
                    ms=3,
                    clip_on=False,
                    transform=ax.get_xaxis_transform(),
                )
            else:
                full = [r for r in rows if r["model"] == name and r[field] == "full"]
                ax.scatter(
                    [int(r["targets"]) / 1000 for r in full],
                    [float(r[key]) for r in full],
                    marker="D",
                    s=30,
                    color=color,
                    edgecolor="white",
                    lw=0.6,
                    zorder=4,
                )
        ax.set_xlim(0, 1630)
        ax.set_xticks(range(0, 1601, 200 if physics else 400))
    fig.text(
        0.52,
        0.052 if physics else 0.087,
        "Sampled training targets (thousands)",
        ha="center",
        color=ink,
        size=11,
    )
    note = (
        "Ticks below panels: missing or partial support. Gaps: no complete score. Dotted line: Gkeyll correction. All models use train220 limits."
        if physics
        else "Lines: fixed monitor after initialization. Diamonds: full validation. Lower is better. All three metrics use MSE, regardless of training norm."
    )
    fig.text(0.03, 0.013, note, color=soft, size=9.5)
    fig.savefig(dest / f"{stem}.png", dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--dest", type=Path, default=HERE)
    args = parser.parse_args()
    if args.source:
        if not args.control or not args.truth:
            parser.error("--source requires --control and --truth")
        export(args.source, args.control, args.truth, args.dest)
    for kind in (False, True):
        plot(args.dest, physics=kind)
