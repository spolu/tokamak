"""E10-C8-R: frozen comparisons, descriptive response curves, coverage and decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import e5_panel, exports

from . import c8_identify as ident
from . import c8_identify_report as history
from . import c8_phase as ph
from . import c8_scan as r
from . import c8_scan_inputs as src
from .c8 import require
from .c8_dispersion_report import identity
from .c8_head_report import dump

ROSTER = e5_panel.training()
GROUPS = np.array([c.group for c in ROSTER])
PILOT = np.array([c in r.PILOTS for c in ROSTER])
PANELS = {"new212": ~PILOT, "pilot8": PILOT, "all220": np.ones_like(PILOT)}


def load(folder):
    out = folder / "scan"
    log = folder / "source/complete.json"
    proof = json.loads(log.read_bytes())
    info = json.loads((out / "done.json").read_bytes())
    require(
        info["inputs"] == exports.digest(log)
        and info["rules"] == list(r.RULES)
        and info["windows"] == list(r.WINDOWS)
        and info["calibration"] == r.t.PINS["fit"]
        and set(info["files"]) == {c.sid + ".npz" for c in ROSTER}
        and 0 <= proof["reserved"] <= src.CAP,
        "Incomplete replication",
    )
    total = sum(
        int(line.split()[0]) for line in (folder / "source/requests.log").read_text().splitlines()
    )
    require(total == proof["reserved"], "Byte ledger changed")
    rows = []
    for c in ROSTER:
        f = out / (c.sid + ".npz")
        receipt = folder / "source" / (c.sid + ".json")
        require(
            exports.digest(f) == info["files"][f.name]
            and exports.digest(receipt) == proof["receipts"][c.sid],
            "Changed scan record",
        )
        with np.load(f) as z:
            row = {k: z[k] for k in z.files if k != "profile"}
        row["adjacent"] = json.loads(receipt.read_bytes()).get("adjacent", 0)
        rows.append(row)
    results = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    require(
        results["loss"].shape == (220, 7, len(r.RULES), 18)
        and results["modes"].shape == (220, 7, len(r.RULES), 18, 5)
        and (results["loss"] > 0).all()
        and (results["modes"] > 0).all()
        and (results["validity"][:, :, 1, :2] == 0).all(),
        "Incomplete density or score support",
    )
    return results, {"reserved": total, "gain": info["gamma"], "beta": info["beta"]}


def strata():
    yield from PANELS.items()
    for key in ("kappa", "delta", "power"):
        a = np.array([getattr(c, key) for c in ROSTER])
        for level in sorted(set(a[~PILOT])):
            yield f"{key}={level:g}", (~PILOT) & (a == level)


def comparisons(loss_a, loss_b, mask):
    """Positive gain always means smaller loss for a. Empty matches are not victories."""
    require(np.array_equal(loss_a == 0, loss_b == 0), "Different support")
    ok = mask & (loss_b > 0)
    gain = 1 - loss_a[ok] / loss_b[ok]
    require(len(gain) > 0, "Empty panel")
    groups = GROUPS[ok]
    group_values = [np.median(gain[groups == g]) for g in np.unique(groups)]
    wins = int((gain > 0).sum())
    n = int(mask.sum())
    return {
        "n": n,
        "observed": len(gain),
        "median": np.median(gain),
        "lo": gain.min(),
        "hi": gain.max(),
        "wins": wins,
        "groups": len(np.unique(GROUPS[mask])),
        "group_wins": int(np.count_nonzero(np.array(group_values) > 0)),
        "median_group": np.median(group_values),
    }


def passes(row):
    return bool(
        row["observed"] == row["n"]
        and row["median"] > 0
        and 2 * row["wins"] > row["n"]
        and 2 * row["group_wins"] > row["groups"]
    )


def coverage(data, cases, counts):
    for j, c in enumerate(ROSTER):
        row = {
            **identity(c),
            "pilot": int(PILOT[j]),
            "adjacent": data["adjacent"][j],
            "quiet_rms": np.median(np.sort(data["intensity"][j])[:9]),
            "active_rms": np.median(np.sort(data["intensity"][j])[9:]),
        }
        # Descriptive accounting: which region supplies the denominator?
        for rule in ("stationary", "E", "half"):
            profile = data["loss"][j, 0, r.RULES.index(rule)]
            row[f"{rule}_closed_share"] = profile[:6].sum() / profile.sum()
        for t, name in enumerate(r.WINDOWS[:2]):
            pts, means, small = data["validity"][j, t]
            for k, key in enumerate(("ne", "ni", "pe", "pi")):
                row[f"{name}_{key}_point"] = int(pts[k])
                row[f"{name}_{key}_mean"] = int(means[k])
                if k < 2:
                    row[f"{name}_{key}_min"] = small[k]
        counts.append(row)
        for region, sl in ph.REGIONS.items():
            loss = data["loss"][j, :, :, sl].sum(-1)
            for w, key in enumerate(r.WINDOWS):
                ratios = loss[w] / loss[w, 0]
                cases.append(
                    {
                        **identity(c),
                        "pilot": int(PILOT[j]),
                        "region": region,
                        "window": key,
                        **dict(zip(r.RULES, ratios, strict=True)),
                    }
                )


def panels(data):
    """Spatial phase is primary. Additional diagnoses use the same coefficient grid."""
    for region, sl in ph.REGIONS.items():
        for k, w in enumerate(r.WINDOWS):
            yield w, region, "spatial", data["loss"][:, k, :, sl].sum(-1), k == 0
        modes = data["modes"][:, 0, :, sl].sum(2)
        for j in range(5):
            yield "terminal", region, f"k{j + 1}", modes[..., j], False
    for x in range(18):
        yield "terminal", f"x{x}", "spatial", data["loss"][:, 0, :, x], False


def spatial(data):
    tests, grid, sensitivity = [], [], []
    for window, region, signal, score, include_strata in panels(data):
        norm = score / score[:, :1]
        for cohort, mask in strata() if include_strata else PANELS.items():
            key = {"panel": cohort, "window": window, "region": region, "signal": signal}
            for j, rule in enumerate(r.BASE):
                if rule == "half":
                    continue
                tests.append(
                    {
                        **key,
                        "reference": rule,
                        "skill_reference": np.median(1 - norm[mask, j]),
                        "skill_half": np.median(1 - norm[mask, 4]),
                        **comparisons(score[:, 4], score[:, j], mask),
                    }
                )
            candidates = norm[mask][:, r.SWEEP]
            avg = candidates.mean(0)
            opt = candidates.argmin(1)
            for j, alpha in enumerate(r.ALPHAS):
                grid.append(
                    {
                        **key,
                        "alpha": alpha,
                        "mean_skill": 1 - avg[j],
                        "median_skill": np.median(1 - candidates[:, j]),
                        "individual_minima": int((opt == j).sum()),
                        "panel_minimum": int(j == avg.argmin()),
                    }
                )
            if key != {
                "panel": "new212",
                "window": "terminal",
                "region": "all",
                "signal": "spatial",
            }:
                continue
            for g in np.unique(GROUPS[mask]):
                for drop, subset in ((0, mask & (GROUPS == g)), (1, mask & (GROUPS != g))):
                    for j, rule in enumerate(r.BASE[1:], 1):
                        if rule == "half":
                            continue
                        sensitivity.append(
                            {
                                "group": g,
                                "omit": drop,
                                "reference": rule,
                                **comparisons(score[:, 4], score[:, j], subset),
                            }
                        )
    return tests, grid, sensitivity


def temporal(data):
    tests, runs, past = [], [], []
    for g, region in enumerate(ph.REGIONS):
        contrasts = data["diff"][:, g]
        require(np.array_equal((contrasts == 0).all(-1), data["support"][:, g] == 0), "Empty set")
        for j, case in enumerate(ROSTER):
            past.append(
                {
                    "run": case.sid,
                    "region": region,
                    **dict(zip(history.HISTORY, data["past"][j, g], strict=True)),
                }
            )
            for m, sample in enumerate(ident.SETS):
                e = contrasts[j, m]
                runs.append(
                    {
                        "run": case.sid,
                        "region": region,
                        "sample": sample,
                        "count": data["support"][j, g, m],
                        **dict(zip(r.CONTRASTS, e, strict=True)),
                    }
                )
        for cohort, mask in PANELS.items():
            info = {"panel": cohort, "region": region}
            for m, sample in enumerate(ident.SETS):
                error = contrasts[:, m]
                for candidate, ref in ((1, 0), (2, 0), (1, 2), (2, 1), (3, 0)):
                    tests.append(
                        {
                            **info,
                            "sample": sample,
                            "rule": r.CONTRASTS[candidate],
                            "reference": r.CONTRASTS[ref],
                            **comparisons(error[:, candidate], error[:, ref], mask),
                        }
                    )
            h = data["past"][:, g]
            for candidate, ref in ((4, 1), (4, 3), (1, 3), (2, 1)):
                tests.append(
                    {
                        **info,
                        "sample": "history",
                        "rule": history.HISTORY[candidate],
                        "reference": history.HISTORY[ref],
                        **comparisons(h[:, candidate], h[:, ref], mask),
                    }
                )
    return tests, runs, past


def decisions(phase, contrasts):
    baseline = {
        x["reference"]: x
        for x in phase
        if (x["panel"], x["window"], x["region"], x["signal"])
        == ("new212", "terminal", "all", "spatial")
    }
    changes = {
        (x["sample"], x["rule"], x["reference"]): x
        for x in contrasts
        if x["panel"] == "new212" and x["region"] == "closed"
    }
    return {
        "primary": all(passes(baseline[r]) for r in ("E", "legacy")),
        "closed_reversal": passes(changes["levels", "half", "ion"])
        and passes(changes["all", "ion", "half"]),
        "closed_hybrid": all(passes(changes["history", "hybrid", r]) for r in ("half", "past")),
    }


def run(root, folder, out):
    src.guard(root, folder, folder / "source", folder / "scan")
    data, info = load(folder)
    cases, counts = [], []
    coverage(data, cases, counts)
    tests, grid, groups = spatial(data)
    changes, runs, past = temporal(data)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for key, rows in (
        ("cases", cases),
        ("support", counts),
        ("phase", tests),
        ("sweep", grid),
        ("groups", groups),
        ("changes", changes),
        ("comparisons", runs),
        ("history", past),
    ):
        dump(out, key, rows)
    src.write_json(
        out,
        "summary.json",
        {
            **info,
            **decisions(tests, changes),
            "runs": len(cases) // (len(r.WINDOWS) * 3),
            "pilots": int(PILOT.sum()),
            "groups": len(np.unique(GROUPS[~PILOT])),
            "origins_per_window": 19,
            "adjacent_float32": int(data["adjacent"].sum()),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
