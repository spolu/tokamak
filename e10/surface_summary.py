"""Rebuild the pooled and stratified E10 shell results from public aggregates only."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from e9.score import write

from .surface import FACTOR
from .surface_check import load_csv
from .surface_panel import guard


def vector(rows, key):
    out = np.array([float(r[key]) for r in rows])
    if not len(out) or not np.isfinite(out).all():
        raise ValueError("Missing or nonfinite " + key)
    return out


def fractions(rows):
    a, b, u, v = [vector(rows, k) for k in ("G_nt", "G_pt", "low_nt", "low_pt")]
    if min(a.min(), b.min()) <= 0:
        raise ValueError("Non-outward turbulent flux in fraction check")
    return u / a, v / b


def describe(rows):
    ans = {}
    for key in ("G", "low", "mid", "k1", "k2", "high", "ends", *FACTOR):
        x = vector(rows, key)
        ans.update(
            {key: x.mean(), key + "_median": np.median(x), key + "_positive": int((x > 0).sum())}
        )
    for key in ("G_nt", "G_pt", "low_nt", "low_pt"):
        ans[key] = vector(rows, key).mean()
    return ans


def change(rows):
    """Share of each run's outward turbulent channel, not of its signed total with drifts."""
    nt, pt = fractions(rows)
    gt, gp = vector(rows, "G_nt"), vector(rows, "G_pt")
    via_size = (gt - gp) * (nt + pt) / 2
    via_fraction = (gt + gp) * (nt - pt) / 2
    np.testing.assert_allclose(via_size + via_fraction, vector(rows, "low"), atol=2e-6)
    return {
        "NT_fraction": nt.mean(),
        "PT_fraction": pt.mean(),
        "NT_larger_fraction": int(sum(nt > pt)),
        "via_total": via_size.mean(),
        "via_fraction": via_fraction.mean(),
    }


def crossover(rows):
    groups = {
        x: sorted([r for r in rows if r["x"] == x], key=lambda r: r["nt"]) for x in ("5", "26")
    }
    edge, sol = groups.values()
    if [(r["nt"], r["pt"]) for r in edge] != [(r["nt"], r["pt"]) for r in sol]:
        raise ValueError("Unmatched radial observations")
    a, b = fractions(edge)
    c, d = fractions(sol)
    lo = vector(edge, "low") - vector(edge, "mid")
    hi = vector(sol, "low") - vector(sol, "mid")
    return {
        "pairs": len(edge),
        "NT_rise": (c - a).mean(),
        "PT_rise": (d - b).mean(),
        "NT_up": int(sum(c > a)),
        "PT_up": int(sum(d > b)),
        "larger_rise_NT": int(sum(c - a > d - b)),
        "band_gap_increased": int(sum(hi > lo)),
        "strict_crossing": int(sum((hi > 0) & (lo < 0))),
    }


def groups(rows, full):
    yield "all", "all", rows
    if full:
        for by in ("MW", "kappa", "abs_delta"):
            for k in sorted({r[by] for r in rows}, key=float):
                yield by, k, [r for r in rows if r[by] == k]


def transport(rows, lookup):
    pairs = defaultdict(list)
    seen = set()
    for r in rows:
        case = lookup[r["run"]]
        key = (case["nt"], r["x"], r["window"], r["channel"])
        if (*key, r["run"]) in seen:
            raise ValueError("Repeated observation")
        seen.add((*key, r["run"]))
        pairs[key].append(r)
    pieces = defaultdict(list)
    for (nt, x, win, ch), data in pairs.items():
        if {r["run"] for r in data} != {nt, lookup[nt]["pt"]}:
            raise ValueError("Missing paired channel")
        a, b = sorted(data, key=lambda r: r["run"] != nt)
        for k in ("turb", "flow", "gradB", "total"):
            if k == "gradB" and ch.startswith("K"):
                continue
            pieces[x, win, ch, k].append((float(a[k]), float(b[k])))
    for (x, win, ch, k), values in pieces.items():
        nt, pt = np.array(values).T
        d = nt - pt
        yield {
            "x": x,
            "window": win,
            "channel": ch,
            "term": k,
            "pairs": len(nt),
            "NT": nt.mean(),
            "PT": pt.mean(),
            "delta": d.mean(),
            "median_delta": np.median(d),
            "NT_higher": int(sum(d > 0)),
        }


def main(source, dest):
    guard(source, dest)
    surface = load_csv(source / "surface.csv")
    local = load_csv(source / "local-radii.csv")
    lookup = {r[k]: r for r in surface for k in ("nt", "pt")}
    scores, trend = [], []
    for panel, rows in [
        ("surface", surface),
        ("new", [r for r in local if r["panel"] == "new"]),
        ("original", [r for r in local if r["panel"] == "original"]),
    ]:
        for window in ("overlap" if panel == "surface" else "common", "early", "late", "terminal"):
            sample = [r for r in rows if r["window"] == window]
            for by, value, block in groups(sample, window in ("common", "overlap")):
                info = {"panel": panel, "window": window, "by": by, "value": value}
                trend.append({**info, **crossover(block)})
                for x in sorted({r["x"] for r in block}, key=int):
                    ring = [r for r in block if r["x"] == x]
                    scores.append(
                        {**info, "x": x, "pairs": len(ring), **describe(ring), **change(ring)}
                    )
    for name, records in [
        ("summary", scores),
        ("fractions", trend),
        ("transport", list(transport(load_csv(source / "energy.csv"), lookup))),
    ]:
        write(dest / (name + ".csv"), records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    main(**vars(cli.parse_args()))
