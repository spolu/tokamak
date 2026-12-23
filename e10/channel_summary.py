"""Rebuild all E10 NT minus PT comparisons from public run-level diagnostics."""

import argparse
import csv
from pathlib import Path

import numpy as np

from e9.score import write

from .channels import LOCATIONS, ORIGINAL, UNIT, WINDOWS, check, pairs

POWERS = (0.1, 0.5, 1.0, 5.0)


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def indexed(rows, keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate row")
    return result


def matrix(nt, pt, keys):
    return {k: np.array([[float(r[k]) for r in group] for group in (nt, pt)]) for k in keys}


def groups(roster, include_powers):
    for tag in ("new", "original", "all"):
        keep = [
            i
            for i, (a, _) in enumerate(roster)
            if tag == "all" or (a in ORIGINAL) == (tag == "original")
        ]
        for p in (None, *POWERS) if include_powers else (None,):
            use = np.array([i for i in keep if p is None or roster[i][0].power == p])
            if not len(use):
                continue
            shapes = np.array([roster[i][0].group for i in use])
            header = {
                "panel": tag,
                "MW": "all" if p is None else f"{p:g}",
                "pairs": len(use),
                "groups": len(set(shapes)),
            }
            yield header, use, shapes


def distribution(a, shapes):
    nt, pt = a
    d = nt - pt
    omitted = [d[shapes != s].mean() for s in sorted(set(shapes))]
    return {
        "NT_mean": nt.mean(),
        "PT_mean": pt.mean(),
        "mean_delta": d.mean(),
        "median_delta": np.median(d),
        "NT_median": np.median(nt),
        "PT_median": np.median(pt),
        "NT_higher": int(sum(d > 0)),
        "NT_positive": int(sum(nt > 0)),
        "PT_positive": int(sum(pt > 0)),
        "loo_min": min(omitted),
        "loo_max": max(omitted),
    }


def joint(particle, energy):
    n, p = particle
    f, g = energy
    dn = n - p
    df = f - g
    both = (n > 0) & (p > 0) & (f > 0) & (g > 0)
    sep = (dn > 0) & (df < 0)
    counts = {}
    for label, sign in [("up", 1), ("down", -1)]:
        for name, value in [("up", 1), ("down", -1)]:
            counts[label + "_" + name] = int(((sign * dn > 0) & (value * df > 0)).sum())
    counts["ties"] = len(n) - sum(counts.values())
    return {
        **counts,
        "both_outward": int(both.sum()),
        "nonoutward": int((~both).sum()),
        "strict": int((both & sep).sum()),
        "same_sign": int((dn * df > 0).sum()),
        "mean_dN": dn.mean(),
        "mean_dF": df.mean(),
    }


def decompose(temperature, gamma, q, flux):
    a, b = temperature
    n, p = gamma
    via_n = UNIT * (n - p) * (a + b) / 2
    via_t = UNIT * (a - b) * (n + p) / 2
    via_q = q[0] - q[1]
    np.testing.assert_allclose(via_n + via_t + via_q, flux[0] - flux[1], rtol=1e-7, atol=2e-5)
    return {
        "via_Gamma": via_n.mean(),
        "via_T": via_t.mean(),
        "via_Q": via_q.mean(),
        "dF": (flux[0] - flux[1]).mean(),
    }


def base(source, roster):
    records = indexed(load(source / "runs.csv"), ("run", "window", "site"))
    profiles = indexed(load(source / "profiles.csv"), ("run", "window"))
    drift = indexed(load(source / "drifts.csv"), ("run", "site"))
    expected = 2 * len(roster)
    if (len(records), len(profiles), len(drift)) != (expected * 15, expected * 5, expected * 3):
        raise ValueError("Incomplete paired tables")
    summaries, channels, budget = [], [], []
    for window in WINDOWS:
        for site in LOCATIONS:
            both = []
            for i in range(2):
                side = []
                for pair in roster:
                    c = pair[i]
                    r = records[c.sid, window, site]
                    if (float(r["kappa"]), float(r["delta"]), float(r["MW"])) != (
                        c.kappa,
                        c.delta,
                        c.power,
                    ):
                        raise ValueError("Changed case identity")
                    if site == "sep":
                        r = {**r, **profiles[c.sid, window]}
                    if window == "common":
                        r = {**r, **drift[c.sid, site]}
                    side.append(r)
                both.append(side)
            ignore = {"run", "panel", "kappa", "delta", "MW", "window", "site"}
            keys = [
                k for k in both[0][0] if k not in ignore and not k.endswith(("_flag", "_sampled"))
            ]
            metrics = matrix(*both, keys)
            for head, idx, shapes in groups(roster, window == "common"):
                info = {**head, "window": window, "site": site}
                d = {k: v[:, idx] for k, v in metrics.items()}
                for k, v in d.items():
                    if not k.startswith(("N_", "F_", "stored_")):
                        summaries.append({**info, "metric": k, **distribution(v, shapes)})
                comparisons = [
                    ("ion", "Gammai", "Fi"),
                    ("sum", "Gammai", "Fsum"),
                    ("electron", "Gammae", "Fe"),
                    ("speeds", "uNi", "uFi"),
                    ("combined_speed", "uNi", "uFsum"),
                    ("m9", "m9_Gammai", "m9_Fi"),
                ]
                if window == "common":
                    comparisons.append(("stored", "stored_Gammai", "stored_Fi"))
                    for component in ("turbulent", "flow", "exb", "gradB"):
                        for s in ("i", "e"):
                            comparisons.append(
                                (component + "_" + s, "N_" + component + s, "F_" + component + s)
                            )
                for name, pkey, fkey in comparisons:
                    channels.append({**info, "comparison": name, **joint(d[pkey], d[fkey])})
                for species in ("i", "e"):
                    info2 = decompose(*(d[k + species] for k in ("T", "Gamma", "Q", "F")))
                    budget.append({**info, "species": species, **info2})
    return summaries, channels, budget


def adjacent(source, roster):
    records = indexed(load(source / "mirror.csv"), ("run", "window", "site", "z"))
    subset = [p for p in roster if (p[0].sid, "terminal", "sep", "8") in records]
    if (
        len(records) != 288
        or len(subset) != 12
        or not all(a in ORIGINAL and b in ORIGINAL for a, b in subset)
    ):
        raise ValueError("Wrong mirror roster")
    rows = []
    for period in ("terminal", "overlap"):
        for site in LOCATIONS:
            sides = {}
            for z in ("7", "8"):
                sides[z] = [
                    [records[pair[i].sid, period, site, z] for pair in subset] for i in range(2)
                ]
            for s in ("i", "e"):
                for name in ("full", "exb", "turbulent", "flow", "gradB"):
                    n, f = "N_" + name + s, "F_" + name + s
                    a, b = [matrix(*sides[z], (n, f)) for z in ("7", "8")]
                    for ring, x in [
                        ("7", a),
                        ("8", b),
                        ("mean", {k: (a[k] + b[k]) / 2 for k in a}),
                    ]:
                        rows.append(
                            {
                                "window": period,
                                "site": site,
                                "species": s,
                                "component": name,
                                "ring": ring,
                                "pairs": len(subset),
                                "N_higher": int((x[n][0] > x[n][1]).sum()),
                                "F_higher": int((x[f][0] > x[f][1]).sum()),
                                **joint(x[n], x[f]),
                            }
                        )
    return rows


def main(source, dest):
    check(source, dest)
    roster = pairs()
    summary, channels, budget = base(source, roster)
    mirror = adjacent(source, roster)
    for name, rows in [
        ("summary", summary),
        ("joint", channels),
        ("budget", budget),
        ("mirror-summary", mirror),
    ]:
        write(dest / (name + ".csv"), rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    main(**vars(cli.parse_args()))
