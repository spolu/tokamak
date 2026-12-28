"""E10-C8-I: paired comparisons and a separately specified causal-history check."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import exports

from . import c8_dispersion as t
from . import c8_identify as i
from . import c8_phase as ph
from . import c8_scan_inputs as src
from .c8 import require
from .c8_dispersion_report import describe, identity
from .c8_head_report import dump

HISTORY = ("E", "half", "ion", "past", "hybrid")


def history(v, beta):
    """Use all earlier sampled profiles, no contemporaneous or future background."""
    prior = np.cumsum(v[:-1], axis=0) / np.arange(1, len(v))[:, None, None, None]
    e, s, q = np.moveaxis(v[1:], 1, 0)
    a = e + 0.5 * prior[:, 1]
    return np.stack((e, e + 0.5 * s, e + beta * q, a, a + beta * (q - prior[:, 2])), 1)


def history_loss(c, v, beta):
    errs = t.mode_errors(c[1:], history(v, beta)[..., None])
    return np.stack([errs[:, :, :, sl].sum((0, 3, 4, 5)) for sl in ph.REGIONS.values()])


def load(folder):
    path = folder / "identify"
    info = json.loads((path / "done.json").read_bytes())
    coeff = path / "coefficients.json"
    require(
        info["fit"] == exports.digest(coeff)
        and info["source"] == exports.digest(folder / "heads/done.json")
        and list(i.SETS) == info["sets"]
        and list(i.RULES) == info["rules"]
        and list(t.LABELS) == info["fields"]
        and list(ph.REGIONS) == info["regions"]
        and len(info["files"]) == 16,
        "Changed comparisons",
    )
    cfg = json.loads(coeff.read_bytes())
    require(cfg["source"] == exports.digest(folder / "pilot/done.json"), "Changed coefficients")
    rows = []
    for case, r in t.records(folder, "heads"):
        f = path / (case.sid + ".npz")
        require(info["files"][f.name] == exports.digest(f), "Changed temporal losses")
        with np.load(f) as z:
            vals = dict(z)
        vals["past"] = history_loss(r["cross"], r["profiles"], cfg["ion"])
        rows.append((case, vals))
    data = {k: np.stack([v[k] for _, v in rows]) for k in rows[0][1]}
    require((data["support"] > 0).all() and (data["loss"] > 0).all(), "Empty comparison")
    return cfg, [c for c, _ in rows], data


def compare(keys, rows, rules, refs, loss):
    for ref in refs:
        for k, rule in enumerate(rules):
            if ref == rule:
                continue
            gain = 1 - loss[:, k] / loss[:, rules.index(ref)]
            rows.append({**keys, "rule": rule, "reference": ref, **describe(gain)})


def run(root, folder, out):
    src.guard(root, folder)
    cfg, cases, data = load(folder)
    out.mkdir(parents=True, exist_ok=False)
    totals = data["loss"].sum(-1)
    summary, past, runs, coverage, powers, by_mode, historic = [], [], [], [], [], [], []
    for g, region in enumerate(ph.REGIONS):
        for j, field in enumerate(t.LABELS):
            head = {"region": region, "field": field}
            errors = data["past"][:, g, j]
            compare(head, past, HISTORY, ("half", "past"), errors)
            for k, case in enumerate(cases):
                historic.append(
                    {
                        **identity(case),
                        **head,
                        **dict(zip(HISTORY, errors[k] / errors[k, 0], strict=True)),
                    }
                )
            for m, category in enumerate(i.SETS):
                keys = {**head, "sample": category}
                values = totals[:, g, m, j]
                compare(keys, summary, i.RULES, i.REFS, values)
                support = data["support"][:, g, m]
                amount = data["mass"][:, g, m, j].sum(-1)
                base = data["mass"][:, g, int(m != 0), j].sum(-1)
                coverage.append(
                    {
                        **keys,
                        "count": support.sum(),
                        "min_run": support.min(),
                        "max_run": support.max(),
                        "median_weight_fraction": np.median(amount / base),
                    }
                )
                if region != "closed" or field != "density":
                    continue
                for k, case in enumerate(cases):
                    runs.append(
                        {
                            **identity(case),
                            "sample": category,
                            "count": support[k],
                            **dict(zip(i.RULES, values[k] / values[k, 0], strict=True)),
                        }
                    )
                keep = ("E", "half", "ion", "split", "reverse")
                cols = [i.RULES.index(key) for key in keep]
                for power in sorted({c.power for c in cases}):
                    which = np.array([c.power == power for c in cases])
                    compare(
                        {"power_MW": power, "sample": category},
                        powers,
                        keep,
                        ("E", "ion"),
                        values[which][:, cols],
                    )
                for k in range(5):
                    compare(
                        {"mode": k + 1, "sample": category},
                        by_mode,
                        keep,
                        ("E", "ion"),
                        data["loss"][:, g, m, j, :, k][:, cols],
                    )
    main = [
        x
        for x in summary
        if x["region"] == "closed" and x["field"] == "density" and x["rule"] == "half"
    ]

    def decision(reference, names):
        a = [x for x in main if x["reference"] == reference and x["sample"] in names]
        require(len(a) == 2, "Decision support")
        return all(x["median"] > 0 and x["wins"] > 8 for x in a)

    src.write_json(
        out,
        "summary.json",
        {
            "pressure_change": decision("E", ("pressure", "all")),
            "electron_preference": decision("ion", ("disagree", "top20")),
            "pilots": 8,
            "validation": len(cases),
            "time_pairs": 171,
            "coefficients": {k: v for k, v in cfg.items() if k != "source"},
            "zero_weight_signed_products": int(data["zeros"][:, 0].sum()),
        },
    )
    for key, rows in zip(
        ("paired", "history", "cases", "support", "powers", "modes", "history-cases"),
        (summary, past, runs, coverage, powers, by_mode, historic),
        strict=True,
    ):
        dump(out, key, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
