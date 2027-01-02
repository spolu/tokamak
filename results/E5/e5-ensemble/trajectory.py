"""Equal-weight physical estimates from independent, verified E5 validation trajectories.

Average signed diagnostics per case, window and site, never fields or errors. A missing
member blocks that estimate. Completion and validity screens describe the member runs,
not a new trajectory or a physics gate for the estimator.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from forecast import exports

from results.E5 import physics, scorecard, site_errors
from results.E5.grid.curves import load, write
from results.E5.m222 import compare

A, F, I, D = CONTROLS = ("m222", "mf-f", "mf-i", "mo-d")
ENSEMBLES = {"trajectory-AD": (A, D), "trajectory-FD": (F, D), "trajectory-AFID": CONTROLS}
FINAL = {"cold": "tail", "warm": "warm"}
DIAGNOSTICS = ("cold_complete", "cold_grid", "warm_complete", "warm_grid", "warm_stable")


def average(panels, members):
    first = panels[members[0]]
    if len(set(members)) != len(members) or any(panels[m].keys() != first.keys() for m in members):
        raise ValueError("Duplicate member or different trajectory support keys")
    out = {}
    for key, (truth, _, _) in first.items():
        gaps, values = [], []
        for model in members:
            ref, pred, gap = panels[model][key]
            if not np.array_equal(ref, truth):
                raise ValueError("Different Gkeyll site values")
            if (pred is None) != bool(gap):
                raise ValueError("Inconsistent site gap")
            if gap:
                gaps.append(f"{model}:{gap}")
            else:
                values.append(pred)
        out[key] = truth, None if gaps else np.mean(values, axis=0).tolist(), ";".join(gaps)
    return out


def support(folder, cases, references):
    """Use endpoint-verified archives. Check input and Gkeyll profiles across all fits."""
    warm_failures = load(folder / "physics.json")["warm_failures"]
    masks = {"warm_stable": []}
    for case in cases:
        sid = case.sid
        record = load(folder / f"physics/{sid}.json")
        with np.load(folder / f"metrics/{sid}.npz", allow_pickle=False) as archive:
            common = {
                k: archive[k]
                for k in archive
                if not k.startswith(("cold_", "stripe_")) and "_C_" not in k
            }
            ref = references.setdefault(sid, common)
            if common.keys() != ref.keys():
                raise ValueError("Different reference schema")
            physics.combine([ref, common])
            masks["warm_stable"].append(not warm_failures[sid])
            for start, w in FINAL.items():
                window = record["windows"][w]
                complete = not window["failure"]
                if start == "cold":
                    cold = record["cold"]
                    if complete != (not cold["failure"]) or (
                        complete and cold["steps"] != len(common["frame"]) - 1
                    ):
                        raise ValueError("Inconsistent cold completion")
                    failures = cold["violations"]
                else:
                    failures = warm_failures[sid]
                valid = np.zeros(34, dtype=bool)
                if complete:
                    invalid = archive[w + "_C_invalid"]
                    if invalid.shape != (6, 34):
                        raise ValueError("Wrong radius mask")
                    valid = ~invalid[:2].any(axis=0)
                masks.setdefault(start + "_radii", []).append(valid)
                masks.setdefault(start + "_complete", []).append(complete)
                masks.setdefault(start + "_grid", []).append(complete and "grid" not in failures)
    return {k: np.asarray(v) for k, v in masks.items()}


def transport(rows):
    """Signed separatrix estimates and errors, SI units, on identical usable runs."""
    pairs = [(truth[3:], pred[3:]) for truth, pred, gap in rows if not gap]
    result = {"flux_n": len(pairs)}
    values = np.asarray(pairs, dtype=float).reshape(len(pairs), 2, 3)
    truth, pred = values[:, 0], values[:, 1]
    if not np.isfinite(values).all() or np.any(truth[:, 0] <= 0):
        raise ValueError("Invalid separatrix transport")
    ratio = pred[:, 0] / truth[:, 0]
    result.update(
        flux_within20=int((np.abs(ratio - 1) <= 0.2).sum()),
        flux_at_least_half=int((ratio >= 0.5).sum()),
        inward=int((ratio < 0).sum()),
    )
    for field, x, y in zip(("flux", "qe", "qi"), truth.T, pred.T, strict=True):
        result[field + "_sign"] = int((np.sign(x) == np.sign(y)).sum())
        result[field + "_gkeyll"] = float(x.mean()) if pairs else None
        result[field + "_mean"] = float(y.mean()) if pairs else None
        result[field + "_mae"] = float(np.abs(y - x).mean()) if pairs else None
    return result


def summarize(cases, panel, masks):
    """Intersect member support per run and radius, not counts or whole profiles."""
    shared = {k: np.logical_and.reduce([m[k] for m in masks]) for k in masks[0]}
    row = {k: int(v.sum()) for k, v in shared.items()}
    for start, w in FINAL.items():
        radii = shared[start + "_radii"]
        row[start + "_profiles"] = int(radii.all(axis=1).sum())
        for case, valid in zip(cases, radii, strict=True):
            for cell in site_errors.SITES:
                if valid[cell - 1] != (not panel[case.sid, w, cell][2]):
                    raise ValueError("Site and profile support disagree")
        stats = transport([panel[c.sid, w, 12] for c in cases])
        row.update({start + "_" + k: v for k, v in stats.items()})
    return row | scorecard.heating(cases, panel)


def collect(controls, df, pair, quad):
    """Return (endpoint panels, summaries), both keyed by CONTROLS then ENSEMBLES.

    Panels map (sid, window, cell) to (truth, prediction or None, gap) in site_errors.FIELDS
    order. Summaries: step/validation_mse only for fits; cold_/warm_ profiles (all 34),
    radii (of 544), complete/grid and warm_stable count all-member passes. Separatrix
    flux_n, flux_within20, flux_at_least_half, inward and {flux,qe,qi}_{sign,mean,gkeyll,mae}
    use available final windows. cold_heating_pairs and cold_heating_eV vs gkeyll_heating_eV
    use common-age Ti (1 minus 0.1 MW); require all four geometry pairs for the mean.
    """
    rows, sources = compare.verified(controls, df, pair, quad)
    full = {r["run"]: r for r in rows if r["scope"] == "full"}
    cases = exports.cohort("validation")
    panels, summaries, masks, clocks, references = {}, {}, {}, {}, {}
    seen, ends = set(), {}
    for model in CONTROLS:
        src = sources[model]
        folder = src / model
        selection = load(folder / "selection.json")
        end = ends[model] = selection["terminal"]
        if end["step"] != 400_000 or end != selection["selected"] or end["checkpoint_sha256"] in seen:
            raise ValueError("Unexpected or repeated terminal checkpoint")
        seen.add(end["checkpoint_sha256"])
        panels[model] = site_errors.endpoint(src, model, cases, full[model], clocks)
        masks[model] = support(folder, cases, references)
    for name, members in ENSEMBLES.items():
        panels[name] = average(panels, members)
    for name, panel in panels.items():
        members = ENSEMBLES.get(name, (name,))
        summaries[name] = {
            "step": ends[name]["step"] if name in ends else None,
            "validation_mse": ends[name]["valid_loss"] if name in ends else None,
            **summarize(cases, panel, [masks[m] for m in members]),
        }
    return panels, summaries


class _NoForecast(str):
    """Empty CSV field; site_errors.publish formats the Markdown column with .6f."""

    def __format__(self, spec):
        return "—"


def publish(dest, ids, panels, summaries):
    terminals = {
        name: {
            "step": row["step"],
            "valid_loss": _NoForecast() if name in ENSEMBLES else row["validation_mse"],
        }
        for name, row in summaries.items()
    }
    dest.mkdir(parents=True, exist_ok=False)
    available = site_errors.publish(dest, ids, panels, terminals)
    md = dest / "site-errors.md"
    md.write_text(
        md.read_text().replace(
            "Validation MSE always covers all 16.",
            "Validation MSE covers all 16 for controls only. Trajectory means have no forecast MSE.\n\n"
            "Average signed physical estimates equally after diagnosis, before scoring. "
            "Require every member at each site and window. [Member diagnostics](member-diagnostics.csv) "
            "count runs where every member passed, not a gate on the mean. "
            "[Transport](available.csv) uses SI units at the separatrix. Heating compares "
            "1 vs 0.1 MW at 800–998 µs (Ti, eV).",
        )
    )
    full = {name: {"step": t["step"], "reset": t["valid_loss"]} for name, t in terminals.items()}
    sites, _ = site_errors.summarize(ids, panels, full)
    write(dest / "matched.csv", site_errors.final_rows(sites, "matched"))
    write(dest / "available.csv", [r | summaries[r["model"]] for r in available])
    write(
        dest / "member-diagnostics.csv",
        [
            {"model": name, "members": ";".join(ENSEMBLES.get(name, (name,)))}
            | {key: row[key] for key in DIAGNOSTICS}
            for name, row in summaries.items()
        ],
    )
    pairs = [
        row
        for table, row in compare.replays.site_contrasts(
            ids, panels, pairs=tuple(combinations(panels, 2))
        )
        if table == "site-pairs"
    ]
    write(dest / "pairs.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controls", "df", "pair", "quad", "dest"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    data = collect(args.controls, args.df, args.pair, args.quad)
    publish(args.dest, [c.sid for c in exports.cohort("validation")], *data)
