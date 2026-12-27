"""Per-context XL readout before the other two fits finish. Not a campaign ledger."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xl_start as xs
from forecast import e5_panel, exports

from results.E5 import endpoints, physics
from results.E5.startup import compare, endpoint


def verify(source, ledgers, pair):
    compare.check_pair(source, [case.sid for case in e5_panel.training()])
    draws = endpoints.read(source / "panel/draws.json")
    for run in pair.values():
        rows = [json.loads(line) for line in (ledgers / (run + ".ledger")).read_bytes().splitlines()]
        proof = dict(rows)
        if len(proof) != len(rows) or any(not k.startswith(run + "/") for k in proof):
            raise ValueError("Wrong or duplicate fit receipt")

        def check(name, run=run, proof=proof):
            exports.verify_file(source / run / name, proof[f"{run}/{name}"])

        for name in ("selection.json", "identity.json", "physics.json", "terminal_train.json"):
            check(name)
        for case in exports.cohort("validation"):
            check(f"physics/{case.sid}.json")
            check(f"metrics/{case.sid}.npz")
        selection = endpoints.read(source / run / "selection.json")
        step = selection["terminal"]["step"]
        if selection["draws"] != draws[run][str(step)]:
            raise ValueError("Changed sampler at replay")
        for n in xs.schedule(run).select_at:
            if n > step:
                break
            key = f"scores/{n:06}.json"
            check(key)
            row = endpoints.read(source / run / key)["curve"]
            if row["checkpoint_sha256"] != proof[f"{run}/recover/{n:06}.pt"]["sha256"]:
                raise ValueError("Unmatched checkpoint")


def export(source, ledgers, slots, dest):
    pair = endpoint.PAIRS[slots]
    verify(source, ledgers, pair)
    heating = endpoint.thermal(source, exports.cohort("validation"), slots=slots)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        physics.export(source, folder, alternative=pair["boost"])
        profiles = endpoints.load(folder, "profiles")
        cases = list(endpoints.transport(profiles, models=pair, allow_missing=True))
        scores = endpoints.load(folder, "profile-scores")
        radial = list(endpoints.radial(scores, models=pair))
        holes = endpoints.load(folder, "holes")
        power = endpoints.load(folder, "power")
        screen = endpoints.load(folder, "screen")
        grid = endpoints.load(folder, "violations")
        cold = endpoints.load(folder, "cold-validity")
    summary = []
    for window in endpoints.WINDOWS:
        ref = {r["run"]: r for r in cases if r["window"] == window and r["model"] == "Gkeyll"}
        for tag, run in pair.items():
            sub = [r for r in cases if r["window"] == window and r["model"] == run]
            for row in sub:
                if row["ratio"] is None:
                    with np.load(source / run / "metrics" / (row["run"] + ".npz")) as z:
                        if not z[f"{window}_C_invalid"][:2, 11].any():
                            raise ValueError("Unexpected missing separatrix value")
            valid = [r for r in grid if r["model"] == run and r["window"] == window]
            whole = [r for r in cold if r["model"] == tag and r["window"] == "trajectory"]
            for group in (valid, whole):
                if len(group) != 96 or len({(r["run"], r["field"]) for r in group}) != 96:
                    raise ValueError("Missing validity rows")
            if any(r["complete"] != "1" for r in whole):
                raise ValueError("Partial cold trajectory")
            summary.append(
                {
                    "model": run,
                    "window": window,
                    **endpoints.flux_summary(sub, ref, allow_missing=True),
                    "grid_pass": 16 - len({r["run"] for r in valid if int(r["grid_fail"])}),
                    "plane_pass": 16 - len({r["run"] for r in valid if int(r["plane_fail"])}),
                    "whole_cold_grid_pass": 16 - len({r["run"] for r in whole if int(r["grid_fail"])}),
                }
            )
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("summary", summary),
        ("separatrix", cases),
        ("heating", heating),
        ("radial-summary", radial),
        ("profile-scores", scores),
        ("holes", holes),
        ("cold-validity", cold),
        ("power", power),
        ("screen", screen),
        ("violations", grid),
    ):
        endpoints.write(dest / f"{name}.csv", rows)


def plot_pair(rows, path, models, heading, caption, *, limits=None):
    """Use the same axes and case order for two terminal checkpoints and Gkeyll."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if len(models) != 2 or "Gkeyll" in models:
        raise ValueError("Expected two forecast models")
    cases = exports.cohort("validation")
    index = {(r["run"], r["window"], r["model"]): r["ratio"] for r in rows}
    expected = {(c.sid, w, k) for c in cases for w in endpoints.WINDOWS for k in ("Gkeyll", *models)}
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError("Missing or duplicate flux records")
    ink = "#142e4a"
    fig, axes = plt.subplots(1, 3, figsize=(14, 8.6), sharey=True)
    fig.subplots_adjust(left=0.235, right=0.972, top=0.79, bottom=0.123, wspace=0.10)
    ratios = [float(r["ratio"]) for r in rows if r["ratio"]]
    if not np.all(np.isfinite(ratios)):
        raise ValueError("Unexpected nonfinite flux")
    left, right = limits or (min(-0.15, min(ratios) * 1.25), max(1.6, max(ratios) * 1.2))
    if min(ratios) <= left or max(ratios) >= right:
        raise ValueError("Clipped flux value")
    titles = ("Cold · 800–998 µs", "Cold · final 200 µs", "Warm · final 200 µs")
    for ax, window, title in zip(axes, endpoints.WINDOWS, titles, strict=True):
        ax.set_xscale("symlog", linthresh=1.5, linscale=1.45)
        ticks = [v for v in (-6, -3, -1, 0, 0.5, 1, 1.5, 3, 6, 12) if left < v < right]
        ax.set_xticks(ticks, [str(v) for v in ticks])
        ax.set_xlim(left, right)
        ax.axvspan(0, 0.5, color="#f6e8df", zorder=0)
        for value in (0, 0.5, 1):
            ax.axvline(value, ls="--" if value == 0.5 else "-", lw=1, color="#728398")
        for y in (3.5, 7.5, 11.5):
            ax.axhline(y, color="#9babbd", lw=1)
        for i, case in enumerate(cases):
            for j, (run, (_, color)) in enumerate(models.items()):
                v = index[case.sid, window, run]
                y = i + (2 * j - 1) * 0.145
                if not v:
                    ax.text(1.1, y, "missing", ha="left", va="center", fontsize=9, color=color)
                else:
                    ax.scatter(float(v), y, marker=("o", "s")[j], color=color, s=32, zorder=3)
        ax.set_title(title, fontsize=12, weight="bold", loc="left", color=ink, pad=12)
        ax.set_yticks(
            range(16),
            [f"{c.sid}    {c.kappa:.1f}    {c.delta:+.2f}    {c.power:3.1f}" for c in cases],
            family="monospace",
        )
        ax.set_ylim(15.6, -0.6)
        ax.grid(axis="y", color="#dce6eb")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#425974")
        ax.set_axisbelow(True)
    fig.text(
        0.038,
        0.93,
        heading,
        weight="bold",
        fontsize=18,
        color=ink,
    )
    fig.text(
        0.038,
        0.875,
        "Signed turbulent particle flux at the separatrix / Gkeyll   ·   1 = reference   ·   Dashed = half   ·   Log scale above 1.5",
        size=11,
        color="#425974",
    )
    fig.text(
        0.218, 0.809, "Run        κ        δ       MW", ha="right", weight="bold", size=11, color=ink
    )
    fig.legend(
        handles=[
            Line2D([], [], lw=0, marker=m, color=color, label=label)
            for m, (label, color) in zip(("o", "s"), models.values(), strict=True)
        ],
        loc="upper right",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.985, 0.969),
        fontsize=11,
    )
    fig.text(
        0.038,
        0.042,
        caption,
        size=10,
        color=ink,
    )
    fig.savefig(path, dpi=154)
    plt.close(fig)


def plot(dest, slots):
    pair = endpoint.PAIRS[slots]
    models = {
        run: (label, compare.LABELS[run][1])
        for run, label in zip(pair.values(), ("Default", "Startup"), strict=True)
    }
    plot_pair(
        endpoints.load(dest, "separatrix"),
        dest / "flux.png",
        models,
        f"XL C{slots} · Does startup sampling sustain particle transport?",
        f"Cold: G₀ alone, then feedback. Warm: {slots} observed frames, then 100 predictions. Missing = nonpositive density blocks the statistic. Negative ratios point inward.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", nargs=2, type=Path, metavar=("EVIDENCE", "FIT_LEDGERS"))
    cli.add_argument("--slots", type=int, choices=(4, 8), required=True)
    cli.add_argument("--dest", type=Path, required=True)
    args = cli.parse_args()
    if args.source:
        export(*args.source, args.slots, args.dest)
    plot(args.dest, args.slots)
