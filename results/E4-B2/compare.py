"""E4-B2: compare the same common-nine origins against the archived C8 control."""

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from results.E5.grid.curves import load, read, write
from results.E5.progress import METRICS, reduce_record
from results.E5.startup.compare import PIN as CONTROL
from results.E5.train_valid import training

ROOT = Path(__file__).parent
PIN = "31dd9c648d01145638061c0ec3bfc07cd5d14d95"
LABELS = {
    "xl-c8-base": ("Nine fields", "#303f52"),
    "e4-b2-e": ("Electron M3", "#136cbe"),
    "e4-b2-i": ("Ion M3", "#b37808"),
    "e4-b2-ei": ("Both M3", "#07816b"),
    "e4-b2-aux": ("Supervision only", "#b44379"),
}
BASE, E, I, EI, AUX = LABELS
PAIRS = ((AUX, EI), (BASE, AUX), (BASE, E), (BASE, I), (BASE, EI), (E, EI), (I, EI))


def check(source, control):
    import e4_b2 as exp
    import xl_start
    from forecast import e4_fields, e5_panel, exports, startup

    train = [c.sid for c in e5_panel.training()]
    valid = [c.sid for c in exports.cohort("validation")]
    plan = xl_start.schedule(BASE)
    original = load(control / "panel/draws.json")[BASE]
    streams = load(source / "panel/draws.json")
    if (
        set(streams) != set(exp.RUNS)
        or any(stream != original for stream in streams.values())
        or set(original) != {str(step) for step in range(10_000, 400_001, 10_000)}
    ):
        raise ValueError("Training stream mismatch")
    scales = load(source / "panel/scales.json")
    extra = scales.pop("m3")
    if scales != load(control / "panel/scales.json") or extra["cells"] != 181003 * 13824:
        raise ValueError("Training scales changed")
    for key in ("calibration.json", "persistence.json"):
        if load(source / "panel" / key) != load(control / "panel" / key):
            raise ValueError("Control calibration changed")
    probe = load(source / "panel/preflight.json")
    baseline = load(control / BASE / "identity.json")
    initial = exp.initial_digests(baseline["settings"]["initial_sha256"])
    if probe["revision"] != PIN or set(probe["rows"]) != set(streams):
        raise ValueError("Preflight mismatch")
    common = []
    for run in LABELS:
        ref = run == BASE
        root = control if ref else source
        identity = load(root / run / "identity.json")
        cfg = identity["settings"]
        devices = xl_start.DEVICES[BASE] if ref else exp.DEVICES[run]
        if (
            identity.pop("revision") != (CONTROL if ref else PIN)
            or identity["panel"] != "train220"
            or identity["history"] != 8
            or cfg.pop("run") != run
            or cfg.pop("devices") != list(devices)
            or cfg["world"] != 2
            or cfg["train_ids"] != train
            or cfg["startup"] != startup.policy(180783)
            or cfg["objective"] != "relative"
            or any(cfg[k] != v for k, v in json.loads(json.dumps(asdict(plan))).items())
        ):
            raise ValueError("E4-B2 training contract mismatch")
        for key in ("draws.json", "calibration.json", "cache/scales.json", "cache/persistence.json"):
            if cfg["proofs"][key] != exports.digest(root / "panel" / Path(key).name):
                raise ValueError("Changed panel receipt")
        cfg.pop("proofs")
        first = cfg.pop("initial_sha256")
        if not ref:
            arm = e4_fields.ARMS[run]
            transform = e4_fields.scales(extra, arm)
            expected = arm.contract | {
                "m3_mean": transform.mean.tolist(),
                "m3_std": transform.std.tolist(),
                "m3_cells": extra["cells"],
            }
            row = probe["rows"][run]
            if (
                first != initial[run]
                or first != row["initial_sha256"]
                or not row["resume_exact"]
                or cfg.pop("higher_moments") != row["higher_moments"]
                or row["higher_moments"] != json.loads(json.dumps(expected))
            ):
                raise ValueError("Changed M3 or initialization contract")
        common.append(identity)
    if any(v != common[0] for v in common[1:]):
        raise ValueError("Changed common inputs, model or optimization")
    return train, valid, extra


def contrasts(scores):
    """Ratio of run means, not mean ratio. No cross-scope or unequal-step pairs."""
    for scope, step in sorted({(s, n) for _, s, n in scores if n}):
        for base, alt in PAIRS:
            x, y = [scores.get((run, scope, step)) for run in (base, alt)]
            if x is None or y is None:
                continue
            if (
                x.shape != (3, 16)
                or y.shape != x.shape
                or not np.isfinite([x, y]).all()
                or np.min([x, y]) < 0
                or np.min(x.mean(1)) <= 0
            ):
                raise ValueError("Invalid E4-B2 pair")
            row = {
                "scope": scope,
                "step": step,
                "targets": step * 8,
                "baseline": base,
                "alternative": alt,
            }
            for k, a, b in zip(METRICS, x, y, strict=True):
                row[k + "_change"] = b.mean() / a.mean() - 1
                row[k + "_wins"] = int((b < a).sum())
            yield row


def interactions(scores, ids):
    for scope, step in sorted({(s, n) for _, s, n in scores if n}):
        if all((run, scope, step) in scores for run in (BASE, E, I, EI)):
            base, e, i, ei = [scores[run, scope, step] for run in (BASE, E, I, EI)]
            for sid, v in zip(ids, (ei - e - i + base).T, strict=True):
                yield {
                    "scope": scope,
                    "step": step,
                    "sid": sid,
                    **dict(zip(METRICS, v, strict=True)),
                }


def m3_scores(record, fields):
    def errors(key, leads):
        x = np.asarray([r["m3_errors"] for r in record[key]["by_run"]])
        if x.shape != (16, leads, len(fields)) or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("Missing or invalid M3 measurements")
        return x.mean(0)

    reset, four = errors("validation", 1), errors("four", 4)
    return np.stack((reset[0], four.mean(0), four[-1]), axis=1)


def export(source, control, dest):
    import e4_b2 as exp
    from forecast import exports, moment13

    train, valid, extra = check(source, control)
    shared = [c.sid for c in exports.cohort("train32")]
    plan = exp.schedule(E)
    scores, counts, progress, higher = {}, {}, [], []
    persistence = np.mean([extra["validation"][sid] for sid in valid], axis=0)
    latest = max(int(p.stem) for k in exp.RUNS for p in (source / k / "monitor").glob("*.json"))
    for run in LABELS:
        folder = (control if run == BASE else source) / run
        links = {}
        for label, scope in (("monitor", "monitor"), ("scores", "full")):
            full = scope == "full"
            steps = plan.select_at if full else range(0, plan.updates + 1, plan.recover_every)
            files = sorted((folder / label).glob("*.json"))
            if [p.name for p in files] != [f"{s:06}.json" for s in steps[: len(files)]]:
                raise ValueError("Score gaps")
            if (not full and not files) or (full and len(files) < sum(s < max(links) for s in steps)):
                raise ValueError("Missing forecast records")
            for path in files:
                step = int(path.stem)
                if run == BASE and step > latest:
                    continue
                record = load(path)
                c = record["curve"]
                h = c["checkpoint_sha256"]
                if (
                    (c["scope"], c["step"], c["examples"]) != (scope, step, step * plan.batch)
                    or (not step and h is not None)
                    or (step and not re.fullmatch("[0-9a-f]{64}", h or ""))
                    or (full and links.get(step) != (h, c["training_s"]))
                ):
                    raise ValueError("Inconsistent score link")
                links[step] = h, c["training_s"]
                for key in ("validation", "four"):
                    support = [r["origins"] for r in record[key]["by_run"]]
                    if counts.setdefault((key, scope), support) != support or (
                        not full and support != [16] * 16
                    ):
                        raise ValueError("Different forecast origins")
                x = reduce_record(record, valid, full)
                scores[run, scope, step] = x
                panel = record["train"]
                if full:
                    if panel is not None or c["train_loss"] is not None:
                        raise ValueError("Unexpected training reset")
                    if (folder / "selection.json").exists() and load(folder / "selection.json")[
                        "terminal"
                    ] == c:
                        panel = load(folder / "terminal_train.json")
                loss = training(panel, train, shared, np.ones(9), full)[0] if panel else None
                if not full:
                    np.testing.assert_allclose(loss, c["train_loss"], rtol=1e-12)
                row = {"run": run, "scope": scope, "step": step, "targets": c["examples"]}
                progress.append(
                    row
                    | {"gpu_hours": c["training_s"] / 1800, "train": loss}
                    | dict(zip(METRICS, x.mean(1), strict=True))
                )
                if run != BASE:
                    fields = exp.e4_fields.ARMS[run].fields
                    for field, errors in zip(fields, m3_scores(record, fields), strict=True):
                        higher.append(
                            row
                            | {
                                "field": field,
                                "full_reset_persistence": persistence[moment13.M3.index(field)],
                            }
                            | dict(zip(METRICS, errors, strict=True))
                        )
    for run in exp.RUNS:
        np.testing.assert_allclose(scores[run, "monitor", 0], scores[BASE, "monitor", 0], rtol=1e-12)
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("progress", progress),
        ("matched", list(contrasts(scores))),
        ("interaction", list(interactions(scores, valid))),
        ("m3", higher),
    ):
        if rows:
            write(dest / f"{name}.csv", rows)


def plot(dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = [r for r in read(dest / "progress.csv") if int(r["step"])]
    if not rows:
        return
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.7), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.78, hspace=0.32, wspace=0.24)
    for j, (metric, label) in enumerate(METRICS.items()):
        top, bottom = axes[:, j]
        top.set_title(label, loc="left", weight="bold", color="#1c3752")
        for name, (_, color) in LABELS.items():
            for scope in ("monitor", "full"):
                points = [r for r in rows if r["run"] == name and r["scope"] == scope]
                x = [int(p["targets"]) / 1e6 for p in points]
                y = [float(p[metric]) for p in points]
                if scope == "monitor":
                    top.plot(x, y, color=color, marker=".", linewidth=1.6)
                else:
                    top.scatter(x, y, s=50, color=color, edgecolor="white", zorder=3)
        for scope in ("monitor", "full"):
            panel = {(r["run"], r["step"]): r for r in rows if r["scope"] == scope}
            t = sorted((s for k, s in panel if k == EI and (AUX, s) in panel), key=int)
            x = [int(s) * 8 / 1e6 for s in t]
            y = [100 * (float(panel[EI, s][metric]) / float(panel[AUX, s][metric]) - 1) for s in t]
            if scope == "monitor":
                bottom.plot(x, y, color=LABELS[EI][1], marker=".")
            else:
                bottom.scatter(x, y, color=LABELS[EI][1], edgecolor="white", s=50, zorder=3)
        bottom.axhline(0, color="#7b8e9f", lw=1, ls="--")
        for ax in (top, bottom):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dfe8ef")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, colors="#354f68")
    if len({r["targets"] for r in rows}) == 1:
        axes[0, 0].set_xticks([int(rows[0]["targets"]) / 1e6])
    axes[0, 0].set_ylabel("Common-nine MSE")
    axes[1, 0].set_ylabel("Both vs supervision only (%)")
    fig.suptitle(
        "E4-B2  ·  Do third moments improve the nine-field forecast?",
        x=0.07,
        y=0.98,
        ha="left",
        weight="bold",
        fontsize=18,
        color="#173553",
    )
    fig.legend(
        handles=[Line2D([], [], color=c, lw=3, label=k) for k, c in LABELS.values()],
        loc="upper left",
        bbox_to_anchor=(0.06, 0.93),
        ncol=5,
        frameon=False,
    )
    fig.text(
        0.52,
        0.072,
        "Sampled targets (millions)   ·   Lines: fixed monitors    /    Large dots: full validation",
        ha="center",
    )
    fig.text(
        0.52,
        0.025,
        "Bottom row: same 13 targets. Negative favors observing and feeding back M3.  ·  XL C8 B8, seed 17",
        ha="center",
        color="#395671",
    )
    fig.savefig(dest / "progress.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs=2, type=Path, metavar=("E4_B2", "XL_CONTROL"))
    parser.add_argument("--dest", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.source:
        export(*args.source, args.dest)
    plot(args.dest)
