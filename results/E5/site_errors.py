"""Terminal validation diagnostics only. No model inputs, optimization or selection."""

import json
from importlib import import_module

import numpy as np
from forecast import exports
from freerun import e5_replay, startup, startup_metrics

from results.E3B.analyze import SITES
from results.E5.grid.curves import load, write

observation = import_module("results.E5.deep-xl.fig11").observation
FIELDS = ("ne", "Te", "Ti", "exb_turb", "Qe", "Qi")
WINDOWS = {"age": "Cold 800–998 µs", "tail": "Cold final 100", "warm": "Warm final 100"}


def score(truth, predicted):
    """One site and window. Gkeyll scales use all 16 cases, even for matched means."""
    truth = np.asarray(truth, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if truth.shape != (16, len(FIELDS)) or predicted.ndim != 3 or predicted.shape[1:] != truth.shape:
        raise ValueError("Wrong site panel")
    scale = np.abs(truth).mean(axis=0)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Undefined Gkeyll scale")
    valid = np.isfinite(predicted).all(axis=2)
    if not (valid | np.isnan(predicted).all(axis=2)).all():
        raise ValueError("Partial or infinite site estimate")
    terms = np.abs(predicted - truth) / scale
    return terms.mean(axis=2), valid


def estimates(z, window, info, cell):
    """Never interpret an invalid density or a stopped window as a zero measurement."""
    index = cell - 1
    if not 0 <= info["steps"] <= 100 or (info["steps"] < 100) != bool(info["failure"]):
        raise ValueError("Inconsistent replay completion")

    def values(side):
        prefix = f"{window}_{side}_"
        obs = [observation(z, prefix, key, index) for key in FIELDS]
        if any(item[-1] for item in obs):
            if side == "B" or not all(item[-1] == "density" for item in obs):
                raise ValueError("Missing reference or partial site")
            return None
        return [item[0] for item in obs]

    truth = values("B")
    if info["failure"]:
        return truth, None, info["failure"]
    predicted = values("C")
    return truth, predicted, "density" if predicted is None else ""


def add_case(panel, sid, z, row):
    """Collect one verified validation replay. Never join forecast-only or common-age data into final scores."""
    if row["sid"] != sid or str(z["sid"]) != sid or not np.array_equal(z["cells"], np.arange(1, 35)):
        raise ValueError("Mismatched site record")
    for w in WINDOWS:
        info = row["windows"][w]
        if info["start"] != (400 if w == "age" else len(z["frame"]) - 100):
            raise ValueError("Wrong site window")
        for cell in SITES:
            if (sid, w, cell) in panel:
                raise ValueError("Duplicate case")
            panel[sid, w, cell] = estimates(z, w, info, cell)


def fit_ledger(source, model):
    ledger = source.parent / f"{model}-fit.ledger"
    entries = [json.loads(line) for line in ledger.read_text().splitlines()]
    files = dict(entries)
    if len(files) != len(entries):
        raise ValueError("Repeated ledger key")
    return files


def endpoint(source, model, cases, full, clocks, files=None):
    """Bind replay measurements to the terminal, not the best-reset, checkpoint."""
    if files is None:
        files = fit_ledger(source, model)

    def checked(key):
        path = source / model / key
        exports.verify_file(path, files[f"{model}/{key}"])
        return path

    markers = load(checked("identity.json"))["settings"]["validation_markers"]
    end = load(checked("selection.json"))["terminal"]
    step = end["step"]
    if (
        end["scope"] != "full"
        or step != full["step"]
        or end != load(checked(f"scores/{step:06}.json"))["curve"]
        or end["checkpoint_sha256"] != files[f"{model}/recover/{step:06}.pt"]["sha256"]
    ):
        raise ValueError("Wrong terminal score")
    np.testing.assert_allclose(end["valid_loss"], full["reset"], rtol=1e-12)
    panel = load(checked("physics.json"))
    reports = panel["reports"]
    if [r["sid"] for r in reports] != [c.sid for c in cases]:
        raise ValueError("Wrong validation roster")
    limits = load(source / "panel/calibration.json")
    persistence = load(source / "panel/persistence.json")["validation"]["mse"]
    if panel != e5_replay.summary(source / model, reports, end["valid_loss"], persistence, limits):
        raise ValueError("Replay summary mismatch")
    out = {}
    for case, marker in zip(cases, markers, strict=True):
        sid = case.sid
        row = load(checked(f"physics/{sid}.json"))
        if row["sid"] != sid or row["checkpoint_sha256"] != end["checkpoint_sha256"]:
            raise ValueError("Wrong replay checkpoint")
        with np.load(checked(f"metrics/{sid}.npz"), allow_pickle=False) as archive:
            z = {k: archive[k] for k in archive if k.endswith(("_values", "_se", "_flags", "_invalid"))}
            z["metrics"] = archive["metrics"]
            if (
                str(archive["sid"]) != sid
                or str(archive["marker"]) != marker
                or tuple(z["metrics"]) != startup_metrics.METRICS
                or not np.array_equal(archive["cells"], np.arange(1, 35))
            ):
                raise ValueError("Wrong site input")
            clock = tuple(archive[k] for k in ("frame", "time_s", "revision"))
            startup.support(*clock)
            for x, y in zip(clock, clocks.setdefault(sid, clock), strict=True):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(clock[0], np.arange(len(clock[0])))
            z.update(sid=archive["sid"], frame=clock[0], cells=archive["cells"])
            add_case(out, sid, z, row)
    return out


def summarize(ids, panels, full):
    """Aggregate per run first. Intersect model support separately for each site/window."""
    if len(ids) != 16 or len(set(ids)) != 16 or not panels:
        raise ValueError("Expected 16 distinct cases and at least one model")
    summary, runs = [], []
    for w in WINDOWS:
        base = {
            name: {
                "model": name,
                "step": full[name]["step"],
                "validation_mse": full[name]["reset"],
                "window": w,
            }
            for name in panels
        }
        rows = {
            (name, kind): meta | {"support": kind}
            for name, meta in base.items()
            for kind in ("available", "matched")
        }
        for cell, label in SITES.items():
            site = label.lower()
            ref = np.empty((len(ids), len(FIELDS)))
            pred = np.full((len(panels), *ref.shape), np.nan)
            for i, panel in enumerate(panels.values()):
                for j, sid in enumerate(ids):
                    truth, value, gap = panel[sid, w, cell]
                    if i == 0:
                        ref[j] = truth
                    elif not np.array_equal(ref[j], truth):
                        raise ValueError("Different Gkeyll site values")
                    if (value is None) != bool(gap):
                        raise ValueError("Inconsistent site gap")
                    if value is not None:
                        pred[i, j] = value
            errors, valid = score(ref, pred)
            shared = valid.all(axis=0)
            for i, name in enumerate(panels):
                for kind, keep in (("available", valid[i]), ("matched", shared)):
                    r = rows[name, kind]
                    r[f"{site}_site_error"] = float(errors[i, keep].mean()) if keep.any() else None
                    r[f"{site}_runs"] = int(keep.sum())
                for j, sid in enumerate(ids):
                    runs.append(
                        {
                            "model": name,
                            "run": sid,
                            "window": w,
                            "cell": cell,
                            "site": site,
                            "site_error": float(errors[i, j]) if valid[i, j] else None,
                            "gap": panels[name][sid, w, cell][2],
                            "matched": int(shared[j]),
                        }
                    )
        summary.extend(rows.values())
    return summary, runs


def export(sources, records, dest):
    # compare.reduce has already checked model contracts, draws, selection and stopping.
    cases = exports.cohort("validation")
    full = {r["run"]: r for r in records if r["scope"] == "full"}
    clocks = {}
    panels = {m: endpoint(src, m, cases, full[m], clocks) for m, src in sources.items()}
    publish(
        dest,
        [c.sid for c in cases],
        panels,
        {m: load(src / m / "selection.json")["terminal"] for m, src in sources.items()},
    )


def final_rows(summary, kind):
    """One row per fit. Tail = cold final 100; age is deliberately not a seventh score."""
    wide = {}
    counts = {}
    for r in summary:
        if r["support"] != kind or r["window"] == "age":
            continue
        model = r["model"]
        start = {"tail": "cold", "warm": "warm"}[r["window"]]
        out = wide.setdefault(model, {k: r[k] for k in ("model", "step", "validation_mse")})
        for site in SITES.values():
            site = site.lower()
            key = f"{start}_{site}"
            if key + "_site_error" in out:
                raise ValueError("Duplicate final window")
            out[key + "_site_error"] = r[site + "_site_error"]
            counts.setdefault(model, {})[key + "_runs"] = r[site + "_runs"]
    if not wide or any(len(c) != 6 for c in counts.values()):
        raise ValueError("Missing final window")
    return [row | counts[name] for name, row in wide.items()]


def publish(dest, ids, panels, terminals):
    full = {k: {"step": v["step"], "reset": v["valid_loss"]} for k, v in terminals.items()}
    summary, runs = summarize(ids, panels, full)
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "site-errors.csv", summary)
    write(dest / "site-errors-by-run.csv", runs)
    available = final_rows(summary, "available")
    write(dest / "site-summary.csv", available)
    lines = [
        "# Cold and warm site errors",
        "",
        "[Six scores per fit](site-summary.csv) · [Window details including 800–998 µs](site-errors.csv) · [Run support](site-errors-by-run.csv)",
        "",
        "Mean normalized absolute errors over the same final 100 frames. Lower is better. Counts show usable runs out of 16. Validation MSE always covers all 16.",
        "",
        "At each site, divide each absolute model–Gkeyll difference by the mean absolute Gkeyll value across all 16 runs for that quantity. Average nₑ, Tₑ, Tᵢ, turbulent Γ, Qₑ and Qᵢ equally, then average runs. A gap is never zero.",
    ]
    for title, rows in [
        ("All usable runs", available),
        ("Same runs across models per site and start", final_rows(summary, "matched")),
    ]:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in rows:
            values = [row["model"], f"{row['validation_mse']:.6f}"]
            for start in ("cold", "warm"):
                for site in SITES.values():
                    key = start + "_" + site.lower()
                    n = row[key + "_runs"]
                    err = row[key + "_site_error"]
                    values.append(f"{err:.4f} ({n}/16)" if n else "— (0/16)")
            lines.append("| " + " | ".join(values) + " |")
    (dest / "site-errors.md").write_text("\n".join(lines) + "\n")
    return available
