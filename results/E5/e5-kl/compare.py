"""Offline M222 K/L vs A, F and D. Pair only equal updates and scoring windows."""

import argparse
import re
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import m_kl
import m_overlap
import m_patch
import numpy as np
from forecast import exports

from results.E5.grid.curves import load, write
from results.E5.m222 import compare as m222
from results.E5.progress import METRICS, reduce_record
from results.E5.startup.compare import collect, comparisons

real = m222.real
overlap = real.overlap
require = overlap.require
A, F, D = "m222", "mf-f", "mo-d"
RUNS = ("mk-k", "mk-l")
K, L = RUNS
LABELS = {
    A: ("A   MSE", "#405673"),
    F: ("F   Relative", "#007b75"),
    D: ("D   MSE + R", "#a54679"),
    K: ("K   ½ MSE + ½ c Relative + R", "#ca5310"),
    L: ("L   c Relative + R", "#5444ae"),
}


def verify_panel(source, deployment, reference, stream, probe_draw, calibration):
    panel = source / "panel"
    probe = load(panel / "preflight.json")
    draws = load(panel / "draws.json")
    require(
        probe["revision"] == deployment and set(probe["rows"]) == set(draws) == set(RUNS),
        "Wrong K/L panel or deployment",
    )
    path = panel / "kl.json"
    info = load(path)
    digest = exports.digest(path)
    settings = reference["settings"]
    require(
        info["initial_sha256"] == settings["initial_sha256"]
        and all(info[k] == calibration[k] for k in ("initial_sha256", "draw_sha256", "sizes")),
        "Calibration initialization or draws differ from F",
    )
    proofs = {key: exports.digest(panel / Path(key).name) for key in settings["proofs"]}
    for key, value in proofs.items():
        if key != "draws.json":
            require(settings["proofs"][key] == value, f"Changed {key}")
    penalty = m_overlap.policy(D)["penalty"]
    del penalty["base"]
    for run, alpha in ((K, 0.5), (L, 1.0)):
        policy = m_kl.policy(run, info, digest)
        require(
            policy["alpha"] == alpha
            and policy["coefficient"] == info["coefficient"]
            and policy["calibration_sha256"] == digest
            and policy["objective"] == m_kl.LOSSES[run]
            and policy["penalty"] == penalty
            and penalty["weight"] == 1,
            f"Changed objective: {run}",
        )
        cfg = settings | {
            "run": run,
            "devices": list(m_kl.DEVICES[run]),
            "objective": m_kl.LOSSES[run],
            "proofs": proofs,
            "kl_policy": policy,
        }
        row = probe["rows"][run]
        require(
            row["run"] == row["size"] == run
            and row["history"] == 4
            and row["startup_mix"] is True
            and row["ranks"] == 4
            and row["local_batch"] == 2
            and row["concurrent"] is True
            and row["resume_exact"] is True
            and row["warmup"] == 8
            and row["steps"] == 100
            and 0 <= row["parity"]["relative"] <= 0.02
            and row["parity"]["cosine"] >= 0.98
            and 0 < row["peak_bytes"] < 0.9 * row["device_bytes"]
            and row["objective"] == cfg["objective"]
            and row["kl_policy"] == policy
            and "overlap_policy" not in row
            and "fghi_policy" not in row
            and row["deterministic"] == cfg["deterministic"]
            and row["initial_sha256"] == probe["initial"][run] == cfg["initial_sha256"]
            and row["draw_sha256"] == probe_draw
            and draws[run] == stream,
            f"Wrong preflight, initialization or startup draws: {run}",
        )
        identity = source / run / "identity.json"
        if identity.exists():
            expected = reference | {"revision": deployment, "settings": cfg}
            require(load(identity) == expected, f"Changed fit contract: {run}")


def control_scores(folder, rows, ids, origins):
    """Recover per-simulation values for paired wins, never individual public rows."""
    scores = {}
    for row in rows:
        scope, step = row["scope"], row["step"]
        full = scope == "full"
        data = load(folder / ("scores" if full else "monitor") / f"{step:06}.json")
        scores[row["run"], scope, step] = reduce_record(data, ids, full)
        if full:
            for key in ("validation", "four"):
                counts = [v["origins"] for v in data[key]["by_run"]]
                require(origins.setdefault(key, counts) == counts, "Different validation windows")
    return scores


def reduce(controls, df, pair, quad, new, deployment):
    """Return aggregate progress, matched changes and actual terminal scans, in that order."""
    require(re.fullmatch("[0-9a-f]{40}", deployment), "Expected a full deployment SHA")
    require(
        deployment not in (overlap.SPLIT, overlap.DEPLOYMENT, m222.REAL_REV, m222.FG_REV),
        "Historical deployment",
    )
    require(
        m_kl.RUNS == RUNS
        and m_kl.LOSSES == {K: "mse+relative+realizability", L: "relative+realizability"}
        and m_kl.DEVICES == {K: tuple(range(4)), L: tuple(range(4, 8))}
        and m_kl.PARAMETERS == dict.fromkeys(RUNS, m_patch.PARAMETERS[A])
        and all(m_kl.schedule(run) == m_patch.schedule(A) for run in RUNS),
        "Wrong K/L roster, model or schedule",
    )
    history, sources = m222.verified(controls, df, pair, quad)
    stream = load(controls / "panel/draws.json")[A]
    if new.exists() and any(new.iterdir()):
        verify_panel(
            new,
            deployment,
            load(controls / A / "identity.json"),
            stream,
            load(controls / "panel/preflight.json")["rows"][A]["draw_sha256"],
            load(quad / "panel/fghi.json"),
        )

    ids = [case.sid for case in exports.cohort("validation")]
    rows, scores, origins, seen, terminal = [], {}, {}, set(), []
    initial = m222.fg.initial_errors(controls / A)
    for run in LABELS:
        source = new if run in RUNS else sources[run]
        folder = source / run
        selected = folder / "selection.json"
        ledger = (source.parent / f"{run}-fit.ledger").is_file()
        if run not in RUNS:
            part = [r for r in history if r["run"] == run]
            values = control_scores(folder, part, ids, origins)
        else:
            if ledger:
                require(selected.is_file(), f"Missing endpoint: {run}")
            if not (folder / "monitor/000000.json").exists():
                require(
                    not any(folder.glob("monitor/*.json"))
                    and not any(folder.glob("scores/*.json"))
                    and not selected.exists()
                    and not (folder / "terminal_train.json").exists(),
                    f"Missing initial monitor: {run}",
                )
                continue
            require((folder / "identity.json").is_file(), f"Missing identity: {run}")
            config = SimpleNamespace(RUNS=[run], schedule=m_kl.schedule)
            part, values = collect(source, config, lambda *_: None)
            overlap.chronology(folder, part, stream, origins)
            for actual, expected in zip(m222.fg.initial_errors(folder), initial, strict=True):
                np.testing.assert_array_equal(actual, expected, err_msg=run)
        real.checkpoints(source, run, part, ledger, seen)
        rows.extend(part)
        scores.update(values)
        if selected.exists():
            selection = load(selected)
            last, best = selection["terminal"], selection["selected"]
            require(
                part[-1]["scope"] == "full"
                and part[-1]["step"] == last["step"]
                and part[-1]["train"] is not None,
                f"Wrong terminal scan: {run}",
            )
            terminal.append(
                part[-1]
                | {
                    "reason": selection["reason"],
                    "selected_step": best["step"],
                    "selected_reset": best["valid_loss"],
                }
            )
    matched = list(comparisons(scores, pairs=tuple(combinations(LABELS, 2))))
    return rows, matched, terminal


def plot(rows, dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, grid = plt.subplots(2, 3, figsize=(14, 8), sharey="col")
    fig.subplots_adjust(left=0.075, right=0.98, top=0.8, bottom=0.15, wspace=0.19, hspace=0.48)
    handles = []
    for run, (label, color) in LABELS.items():
        trained = [r for r in rows if r["run"] == run and r["step"]]
        if not trained:
            continue
        handles.append(Line2D([], [], lw=2, color=color, label=label))
        for scope in ("monitor", "full"):
            scan = [r for r in trained if r["scope"] == scope]
            for i, (clock, factor) in enumerate((("step", 1e-3), ("optimizer_gpu_h", 1))):
                x = [r[clock] * factor for r in scan]
                for ax, metric in zip(grid[i], METRICS, strict=True):
                    y = [r[metric] for r in scan]
                    if scope == "full":
                        ax.scatter(x, y, color=color, edgecolors="white", lw=0.8, s=46, zorder=4)
                    else:
                        ax.plot(x, y, color=color, lw=1.7, marker="." if len(x) < 3 else None)
    for i, axes in enumerate(grid):
        axes[0].set_ylabel("Validation MSE · log scale")
        for ax, title in zip(axes, METRICS.values(), strict=True):
            overlap.style(ax)
            ax.set_yscale("log")
            ax.set_title(title, loc="left", family="serif", color=overlap.INK)
            ax.set_xlabel("Updates (thousands)" if not i else "Optimizer H100-hours")
    fig.text(
        0.055, 0.94, "M222   /   K and L vs A, F and D", family="serif", fontsize=20, color=overlap.INK
    )
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.048, 0.91),
        ncol=len(handles),
        frameon=False,
    )
    fig.text(
        0.055,
        0.03,
        "Lines: fixed monitors.   Dots: full validation.   Initialization omitted.   F used two H100s; all others four.   MSE excludes training penalties.",
        color=overlap.INK,
    )
    fig.savefig(dest / "progress.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controls", "df", "pair", "quad", "new", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--deployment", required=True, help="Full Git SHA of the K/L deployment")
    args = parser.parse_args()
    records, pairs, endpoints = reduce(
        args.controls, args.df, args.pair, args.quad, args.new, args.deployment
    )
    args.dest.mkdir(parents=True, exist_ok=False)
    write(args.dest / "progress.csv", records)
    write(args.dest / "matched.csv", pairs)
    write(args.dest / "terminal.csv", endpoints)
    plot(records, args.dest)
