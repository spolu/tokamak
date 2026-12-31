"""M patch ladder: terminal replay support, stripe contrasts and signed separatrix flux.

Read verified per-fit caches only. The node-wide ledger can still be open. Do not mix
in the retired eight-rank control, or treat a partly written fit as a complete one.
"""

import argparse
import json
from importlib import import_module
from pathlib import Path

import m_patch
import numpy as np
from forecast import e5_panel, exports, fit
from freerun import e5_replay, rules, startup_metrics, stripe

from results.E5 import physics, site_errors
from results.E5.grid.curves import load, write
from results.E5.startup.endpoint import check_history

compare = import_module("results.E5.m-patch.compare")
transport = import_module("results.E5.m-patch.transport")
WINDOWS = {"age": "Cold · 800–998 µs", "tail": "Cold · final 100", "warm": "Warm · final 100"}
SEP = 12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def endpoint(source, name, cases):
    folder = source / name
    entries = [
        json.loads(line) for line in (source.parent / f"{name}-fit.ledger").read_text().splitlines()
    ]
    files = dict(entries)
    require(len(entries) == len(files), "Repeated ledger key")

    def checked(key):
        path = folder / key
        exports.verify_file(path, files[f"{name}/{key}"])
        return path

    for key in ("identity", "selection", "terminal_train", "physics"):
        checked(key + ".json")
    contract = compare.verify(source, name, [c.sid for c in e5_panel.training()])
    identity = load(folder / "identity.json")
    selection = load(folder / "selection.json")
    terminal = selection["terminal"]
    step = terminal["step"]
    plan = m_patch.schedule(name)
    require(step in plan.select_at, "Wrong endpoint clock")
    curves = []
    for s in plan.select_at:
        if s > step:
            break
        curve = load(checked(f"scores/{s:06}.json"))["curve"]
        require(
            curve["step"] == s
            and curve["checkpoint_sha256"] == files[f"{name}/recover/{s:06}.pt"]["sha256"],
            "Checkpoint mismatch",
        )
        curves.append(curve)
        require(s == step or not m_patch.STOP.triggered(curves), "Passed stopping point")
    require(
        curves[-1] == terminal
        and fit.select(curves) == selection["selected"]
        and (step == plan.updates or m_patch.STOP.triggered(curves))
        and selection["draws"] == contract[1][str(step)],
        "Wrong selection, schedule or draws",
    )
    panel = load(folder / "physics.json")
    reports = panel["reports"]
    require([r["sid"] for r in reports] == [c.sid for c in cases], "Replay roster")
    limits = load(source / "panel/calibration.json")
    persistence = load(source / "panel/persistence.json")["validation"]["mse"]
    require(
        e5_replay.summary(folder, reports, terminal["valid_loss"], persistence, limits) == panel,
        "Replay summary mismatch",
    )
    records = {}
    for i, case in enumerate(cases):
        row = load(checked(f"physics/{case.sid}.json"))
        require(row["checkpoint_sha256"] == terminal["checkpoint_sha256"], "Wrong replay model")
        with np.load(checked(f"metrics/{case.sid}.npz"), allow_pickle=False) as z:
            require(
                str(z["sid"]) == case.sid
                and str(z["marker"]) == identity["settings"]["validation_markers"][i],
                "Wrong case",
            )
        records[case.sid] = row
    return contract, records, panel, limits


def measure(name, case, window, row, data):
    info = row["windows"][window]
    warm = window == "warm"
    prefix = "warm" if warm else "cold"
    start = info["start"]
    require(start == (400 if window == "age" else len(data["frame"]) - 100), "Window alignment")
    sl = slice(0, 100) if warm else slice(start - 1, start + 99)
    sub = row["stripe"][window]
    pred = sub["model"]
    ref = sub["reference"]
    complete = info["steps"] == 100 and not info["failure"]
    base = {
        "model": name,
        "run": case.sid,
        "window": window,
        "first_frame": start,
        "steps": info["steps"],
        "kappa": case.kappa,
        "delta": case.delta,
        "power_MW": case.power,
        "failure": info["failure"],
        "reference_status": ref["status"],
        "reference_min": ref.get("minimum"),
        "reference_starts": ";".join(map(str, ref.get("starts", []))),
        "reference_r22": ref.get("r22"),
        "status": pred["status"],
        "minimum": pred.get("minimum"),
        "starts": ";".join(map(str, pred.get("starts", []))),
        "parity": ";".join("odd" if j % 2 else "even" for j in pred.get("starts", []))
        if pred["status"] == "ok"
        else None,
        "r22": pred.get("r22"),
        "below_half": pred.get("below_half"),
    }
    values = data[f"stripe_{prefix}_mid"][sl, 1]
    if not complete:
        require(pred["status"] == "incomplete" and len(values) < 100, "Invalid stopped prefix")
        return base | {
            "blocked": None,
            "ne_bad": None,
            "ni_bad": None,
            "flux_ratio": None,
            "ti_eV": None,
            "reference_ti_eV": None,
        }, np.full(34, 4)
    require(stripe.census(values) == pred, "Stripe reduction mismatch")
    counts = data[f"stripe_{prefix}_mid_bad"][sl, :, 1:35].sum(axis=0)
    np.testing.assert_array_equal(counts, data[window + "_C_invalid"][:2])
    coded = (counts[0] > 0).astype(int) + 2 * (counts[1] > 0)
    col = SEP - 1
    flux = startup_metrics.METRICS.index("exb_turb")
    temp = startup_metrics.METRICS.index("Ti")
    b, c = (data[f"{window}_{side}_values"] for side in ("B", "C"))
    require(b[flux, col] > 0 and np.isfinite(b[temp, col]), "Unsupported reference")
    require(not np.isfinite(c[:, coded != 0]).any(), "Unsupported radius reported as valid")
    ratio = c[flux, col] / b[flux, col]
    return base | {
        "blocked": int(np.count_nonzero(coded)),
        "ne_bad": int(counts[0].sum()),
        "ni_bad": int(counts[1].sum()),
        "flux_ratio": float(ratio) if np.isfinite(ratio) else None,
        "ti_eV": float(c[temp, col]) if np.isfinite(c[temp, col]) else None,
        "reference_ti_eV": float(b[temp, col]),
    }, coded


def screen(name, cases, records, panel, limits, grid):
    pairs = [records[c.sid]["windows"]["warm"].get("pair") for c in cases]
    resolved, passed = 0, 0
    for reg, thresholds in limits["power_log_tolerance"].items():
        for key, limit in thresholds.items():
            errors = [rules.power_error(p[reg], key) if p else None for p in pairs]
            if None not in errors:
                resolved += 1
                passed += int(np.median(errors) <= limit)
    return {
        "model": name,
        "cold_steps": sum(r["cold"]["steps"] for r in records.values()),
        "warm_steps": sum(r["windows"]["warm"]["steps"] for r in records.values()),
        "cold_grid_pass": sum(grid),
        "warm_grid_pass": sum(
            not r["windows"]["warm"]["failure"] and "grid" not in panel["warm_failures"][sid]
            for sid, r in records.items()
        ),
        "warm_power_resolved": resolved,
        "warm_power_pass": passed if resolved else None,
        "warm_eligible": panel["warm_screen"]["eligible"],
    }


def export(sources, dest):
    cases = exports.cohort("validation")
    rows, screens, masks, reference = [], [], {}, {}
    site, violations, holes = [], [], []
    panels, terminals = {}, {}
    for name, source in sources.items():
        contract, records, panel, limits = endpoint(source, name, cases)
        terminals[name] = load(source / name / "selection.json")["terminal"]
        panels[name] = {}
        if not reference:
            common = contract
        require(contract == common, "Unmatched training panels")
        grid = []
        for case in cases:
            row = records[case.sid]
            with np.load(source / name / f"metrics/{case.sid}.npz", allow_pickle=False) as archive:
                data = dict(archive)
            require(
                tuple(data["metrics"]) == startup_metrics.METRICS
                and np.array_equal(data["cells"], np.arange(1, 35)),
                "Metrics or cell order",
            )
            # Additional stripe_* arrays describe predictions, not common input/reference fields.
            shared = {
                k: v
                for k, v in data.items()
                if not k.startswith(("cold_", "stripe_")) and "_C_" not in k
            }
            check_history(shared, 4)
            if case.sid not in reference:
                reference[case.sid] = (shared, row["stripe"])
            expected, contrasts = reference[case.sid]
            require(shared.keys() == expected.keys(), "Reference schema")
            physics.combine([expected, shared])
            cold = row["cold"]
            grid_counts = data["cold_grid"]
            np.testing.assert_array_equal(grid_counts[:, :2], data["stripe_cold_grid_bad"].sum(axis=2))
            n = len(grid_counts)
            require(
                n == cold["steps"] - int(bool(cold["failure"]))
                and (cold["failure"] or n == len(data["frame"]) - 1),
                "Wrong cold coverage",
            )
            passed = n > 0 and not np.any(
                grid_counts.mean(axis=0) / 13824 > limits["grid_fraction_limit"]
            )
            require(not n or passed == ("grid" not in cold["violations"]), "Cold validity mismatch")
            grid.append(passed and not cold["failure"])
            site_errors.add_case(panels[name], case.sid, data, row)
            violations.extend(transport.violations(name, row, data, limits))
            for w in WINDOWS:
                require(
                    contrasts[w]["reference"] == row["stripe"][w]["reference"],
                    "Different reference contrast",
                )
                result, flag = measure(name, case, w, row, data)
                rows.append(result)
                masks.setdefault((name, w), []).append(flag)
                site.extend(transport.separatrix(name, row, data, w, SEP))
                holes.append(transport.dip(name, row, w))
        screens.append(screen(name, cases, records, panel, limits, grid))
    dest.mkdir(exist_ok=True, parents=True)
    site_errors.publish(dest / "sites", [c.sid for c in cases], panels, terminals)
    write(dest / "rollouts.csv", rows)
    write(dest / "screens.csv", screens)
    draw(list(sources), cases, masks, dest)
    transport.publish(list(sources), cases, WINDOWS, site, violations, holes, dest)


def draw(names, cases, masks, dest):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    ink = compare.INK
    colors = ["#eaf1f3", "#ca591d", "#32688c", "#643d73", "#a9a9a9"]
    labels = ["Supported", "Electron ≤ 0", "Ion ≤ 0", "Both species", "Incomplete"]
    fig, axes = plt.subplots(len(names), 3, figsize=(14, 3.75 * len(names) + 1.85), squeeze=False)
    fig.subplots_adjust(
        left=0.077,
        right=0.982,
        top=1 - 1.42 / fig.get_figheight(),
        bottom=0.85 / fig.get_figheight(),
        hspace=0.29,
        wspace=0.10,
    )
    fig.text(
        0.036,
        1 - 0.35 / fig.get_figheight(),
        "M patch ladder   /   Where density blocks profile measurements",
        fontsize=20,
        family="serif",
        color=ink,
    )
    fig.legend(
        handles=[Patch(facecolor=c, label=l) for c, l in zip(colors, labels, strict=True)],
        loc="center left",
        bbox_to_anchor=(0.03, 1 - 0.70 / fig.get_figheight()),
        ncol=5,
        frameon=False,
        labelcolor=ink,
        fontsize=11,
    )
    for i, name in enumerate(names):
        for j, (w, title) in enumerate(WINDOWS.items()):
            ax = axes[i, j]
            a = np.asarray(masks[name, w])
            ax.imshow(
                a,
                aspect="auto",
                interpolation="nearest",
                extent=(0.5, 34.5, 15.5, -0.5),
                vmin=0,
                vmax=4,
                cmap=ListedColormap(colors),
            )
            for y in range(1, 16):
                ax.axhline(y - 0.5, color="white", lw=1.6 if y % 4 == 0 else 0.45)
            ax.axvline(11.5, color=ink, lw=0.9, ls="--")
            ax.set_yticks(range(16), [c.sid for c in cases] if not j else [], family="monospace")
            ax.set_xticks([1, 5, 10, 12, 16, 20, 24, 28, 32, 34])
            ax.tick_params(length=0, colors=ink, labelsize=9, pad=4)
            ax.spines[:].set_visible(False)
            ax.set_title(
                f"{chr(97 + 3 * i + j)}   {'×'.join(name[1:])}   /   {title}",
                loc="left",
                family="serif",
                fontsize=13,
                color=ink,
                pad=10,
            )
            ax.set_title(
                f"{(a == 0).sum()}/544", loc="right", fontsize=10, color=ink, family="monospace", pad=10
            )
    fig.text(
        0.53,
        0.37 / fig.get_figheight(),
        "Native radial cell   ·   dashed line: separatrix   ·   each row is one validation simulation",
        ha="center",
        fontsize=11,
        color=ink,
    )
    fig.text(
        0.53,
        0.105 / fig.get_figheight(),
        "Counts show supported radius-windows. One nonpositive density among 100 frames × 24 binormal cells blocks the radius. Midplane only.",
        ha="center",
        fontsize=10,
        color=ink,
    )
    fig.savefig(dest / "support.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("native", type=Path)
    cli.add_argument("split", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("runs", nargs="+", choices=tuple(compare.DEVICES))
    args = cli.parse_args()
    require(len(args.runs) == len(set(args.runs)), "Repeated fit")
    export({k: args.native if k == "m111" else args.split for k in args.runs}, args.dest)
