"""E10 replication: rebuild rates, crossing tests and sensitivity tables from public CSVs."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from e9.dataset import ROSTER
from e9.score import write

from . import channels as prior
from .replica import CONTROLS, pilot_check
from .surface import FACTOR, RADII
from .surface_check import SHELLS, load_csv
from .surface_panel import guard

WINDOWS = ("common", "early", "late", "terminal", "shared", "overlap", "spectral", *CONTROLS)
PANELS = ("new104", "pooled116", "pilot12", "expansion92", "old12")
TAG = ("nt", "pt", "panel", "kappa", "abs_delta", "MW")


def expected():
    return {
        a.sid: (
            b.sid,
            "pilot" if a in ROSTER else "old_extra" if a in prior.ORIGINAL else "expansion",
            a.kappa,
            -a.delta,
            a.power,
        )
        for a, b in prior.pairs()
    }


def verify(row, identities):
    if identities[row["nt"]] != (
        row["pt"],
        row["panel"],
        float(row["kappa"]),
        float(row["abs_delta"]),
        float(row["MW"]),
    ):
        raise ValueError("Pair or controls changed")


def ingest(source):
    identities = expected()
    audit = load_csv(source / "audit.csv")
    if len(audit) != 116 or {r["nt"] for r in audit} != set(identities):
        raise ValueError("Incomplete audit")
    overlap = {r["nt"]: int(r["overlap_frames"]) for r in audit if int(r["overlap_frames"])}
    if len(overlap) != 96 or min(overlap.values()) < 60:
        raise ValueError("Missing overlap")
    for r in audit:
        verify(r, identities)
        for k, bound in [
            ("area_error", 0.05),
            ("metric_error", 1e-4),
            ("metric_ulp", 2),
            ("direct_error", 1e-7),
        ]:
            if not 0 <= float(r[k]) <= bound:
                raise ValueError("Audit failed: " + k)
    grouped = defaultdict(lambda: defaultdict(dict))
    all_profiles = load_csv(source / "profiles.csv")
    for row in all_profiles:
        verify(row, identities)
        key, sid, x = row["window"], row["nt"], int(row["x"])
        size = int(row["frames"])
        if key not in WINDOWS or x not in SHELLS or x in grouped[key][sid]:
            raise ValueError("Unexpected or duplicate profile")
        if key == "shared":
            if not 98 <= size <= 200:
                raise ValueError("Incomplete shared clock")
        elif size != {"overlap": overlap.get(sid, 0), "early": 100, "late": 100}.get(key, 200):
            raise ValueError("Wrong clock")
        for k in ("G", "low", "mid", "measure"):
            for side in ("nt", "pt"):
                col = k + "_" + side
                row[col] = float(row[col])
                if not np.isfinite(row[col]) or (k == "measure" and row[col] <= 0):
                    raise ValueError("Bad rate or weight")
        row["x"] = x
        grouped[key][sid][x] = row
    pilot_check(all_profiles)
    for key in WINDOWS:
        wanted = set(overlap if key == "overlap" else identities)
        if set(grouped[key]) != wanted or any(set(q) != set(SHELLS) for q in grouped[key].values()):
            raise ValueError("Missing pair or radius")
    return grouped


def cohort(tag, block):
    return [
        k
        for k in sorted(block)
        if {
            "pooled116": True,
            "new104": block[k][1]["panel"] != "pilot",
            "pilot12": block[k][1]["panel"] == "pilot",
            "expansion92": block[k][1]["panel"] == "expansion",
            "old12": block[k][1]["panel"] == "old_extra",
        }[tag]
    ]


def extract(block, ids):
    def matrix(k):
        return np.array([[block[i][x][k] for x in SHELLS] for i in ids])

    return {
        k + "_" + side: matrix(k + "_" + side)
        for k in ("G", "low", "mid", "measure")
        for side in ("nt", "pt")
    }


def curves(raw, normalized=False):
    def level(k, sign):
        a = raw[k + "_" + sign]
        return a / raw["measure_" + sign] if normalized else a

    q = {k: level(k, "nt") - level(k, "pt") for k in ("G", "low", "mid")}
    q["D"] = q["low"] - q["mid"]
    return q


def summary(q, weights=None):
    """The two regions average radial rates, not losses summed across nested shells."""
    d = q["D"]
    if d.ndim != 2 or d.shape[1] != 34 or not len(d) or not np.isfinite(d).all():
        raise ValueError("Invalid difference curve")
    inside = d[:, :11].mean(1)
    outside = d[:, 11:].mean(1)

    def avg(a):
        return np.average(a, weights=weights, axis=0)

    shape = avg(d)
    changes = np.flatnonzero(np.sign(shape[:-1]) != np.sign(shape[1:])) + 2
    nc = int((shape[:11] < 0).sum())
    no = int((shape[11:] > 0).sum())
    return {
        "pairs": len(d),
        "closed": avg(inside),
        "open": avg(outside),
        "rise": avg(outside - inside),
        "median_closed": np.median(inside),
        "median_open": np.median(outside),
        "median_rise": np.median(outside - inside),
        "closed_negative": int(sum(inside < 0)),
        "open_positive": int(sum(outside > 0)),
        "rise_positive": int(sum(outside > inside)),
        "both_signs": int(sum((inside < 0) & (outside > 0))),
        "x10": shape[9],
        "x11": shape[10],
        "x12": shape[11],
        "x13": shape[12],
        "negative_cells_inside": nc,
        "positive_cells_outside": no,
        "transitions": ";".join(map(str, changes)),
        "broad": int(avg(inside) < 0 < avg(outside) and avg(outside > inside) > 0.5),
        "bracket": int(shape[9] < 0 < shape[12]),
        "exact": int(nc == 11 and no == 23),
    }


def fraction_rows(block, ids, raw):
    """Edge and outer SOL only. Preserve every pair, with explicit denominator failure."""
    for i, sid in enumerate(ids):
        tag = {k: block[sid][1][k] for k in TAG}
        values = {}
        for sign in ("nt", "pt"):
            g = raw["G_" + sign][i, [4, 25]]
            low = raw["low_" + sign][i, [4, 25]]
            if np.all(g > 0):
                edge, sol = low / g
                values["edge_" + sign] = edge
                values["sol_" + sign] = sol
                values["rise_" + sign] = sol - edge
            else:
                for name in ("edge", "sol", "rise"):
                    values[name + "_" + sign] = ""
        valid = "" not in values.values()
        yield {
            **tag,
            "valid": int(valid),
            **values,
            "difference": values["rise_nt"] - values["rise_pt"] if valid else "",
        }


def strata(block, ids):
    for name in ("MW", "abs_delta", "kappa", "geometry"):
        g = defaultdict(list)
        for j, sid in enumerate(ids):
            r = block[sid][1]
            key = r[name] if name != "geometry" else r["kappa"] + "_" + r["abs_delta"]
            g[key].append(j)
        for key in sorted(g):
            yield name, key, np.array(g[key])


def summaries(data):
    results, means, by_pair, shares = [], [], [], []
    for w in WINDOWS:
        block = data[w]
        for tag in PANELS:
            ids = cohort(tag, block)
            if not ids:
                continue
            raw = extract(block, ids)
            if tag == "pooled116" and w not in ("turn", "open", "spectral"):
                shares.extend({"window": w, **r} for r in fraction_rows(block, ids, raw))
            for normalized in (False, True):
                q = curves(raw, normalized)
                base = {"cohort": tag, "window": w, "units": "normalized" if normalized else "rate"}
                results.append({**base, "by": "all", "value": "all", **summary(q)})
                if w == "common" and tag in ("new104", "pooled116"):
                    sizes = np.zeros(len(ids))
                    for group, key, idx in strata(block, ids):
                        results.append(
                            {
                                **base,
                                "by": group,
                                "value": key,
                                **summary({k: v[idx] for k, v in q.items()}),
                            }
                        )
                        if group == "geometry":
                            sizes[idx] = len(idx)
                            results.append(
                                {
                                    **base,
                                    "by": "omit_geometry",
                                    "value": key,
                                    **summary({k: np.delete(v, idx, axis=0) for k, v in q.items()}),
                                }
                            )
                    results.append(
                        {**base, "by": "equal_geometry", "value": "all", **summary(q, 1 / sizes)}
                    )
                for j, x in enumerate(SHELLS):
                    row = {**base, "x": int(x), "pairs": len(ids)}
                    for k, v in q.items():
                        a = v[:, j]
                        row.update(
                            {
                                k: a.mean(),
                                k + "_median": np.median(a),
                                k + "_positive": int((a > 0).sum()),
                            }
                        )
                    means.append(row)
                if tag == "pooled116" and w == "common":
                    for j, sid in enumerate(ids):
                        r = block[sid][1]
                        d = q["D"][j]
                        by_pair.append(
                            {
                                **{k: r[k] for k in TAG},
                                "units": base["units"],
                                "closed": d[:11].mean(),
                                "open": d[11:].mean(),
                                "rise": d[11:].mean() - d[:11].mean(),
                                "x10": d[9],
                                "x11": d[10],
                                "x12": d[11],
                                "x13": d[12],
                            }
                        )
    return {"tests": results, "means": means, "pairs": by_pair, "shares": shares}


def factors(source, data):
    group = data["common"]
    rows = load_csv(source / "mechanism.csv")
    index = {(r["nt"], int(r["x"])): r for r in rows}
    if len(rows) != len(index) or len(index) != len(SHELLS) * 116:
        raise ValueError("Mechanism coverage")
    for (sid, x), r in index.items():
        raw = group[sid][x]
        for k in TAG:
            if raw[k] != r[k]:
                raise ValueError("Changed mechanism identity")
        for k in ("G", "low", "mid"):
            val = float(r[k])
            if (
                abs(raw[k + "_nt"] - raw[k + "_pt"] - val) > 3e-6
                or abs(sum(float(r[k + "_" + t]) for t in ("geom", "fields", "parallel")) - val)
                > 3e-6
            ):
                raise ValueError("Independent spectra or geometry split did not reconcile")
        for prefix in ("", "order_"):
            if abs(sum(float(r[prefix + k]) for k in FACTOR) - float(r["low"])) > 3e-6:
                raise ValueError("Attribution did not reconcile")
    for tag in PANELS:
        ids = cohort(tag, group)
        for x in RADII:
            q = [index[sid, x] for sid in ids]
            row = {"cohort": tag, "x": x, "pairs": len(q)}
            for key in (
                "G",
                "low",
                "k1",
                "k2",
                "mid",
                *FACTOR,
                *("order_" + k for k in FACTOR),
                "G_geom",
                "G_fields",
                "G_parallel",
                "low_geom",
                "low_fields",
                "low_parallel",
            ):
                values = np.array([float(r[key]) for r in q])
                row[key] = values.mean()
                row[key + "_positive"] = int(sum(values > 0))
            yield row


def diagnostics(data):
    """Post-hoc: distinguish a regional sign change from an exact change at a given cell."""
    locations, composition = [], []
    for w in WINDOWS:
        for tag in ("new104", "pooled116"):
            block = data[w]
            ids = cohort(tag, block)
            raw = extract(block, ids)
            d = curves(raw)["D"]
            left, right = d[:, :11].mean(1), d[:, 11:].mean(1)
            strong = np.array([float(block[sid][1]["abs_delta"]) >= 0.30 for sid in ids])
            label = {"cohort": tag, "window": w, "pairs": len(ids)}
            locations.append(
                {
                    **label,
                    "strong": int(strong.sum()),
                    "strong_both": int(sum(strong & (left < 0) & (right > 0))),
                    "x10_x13": int(sum((d[:, 9] < 0) & (d[:, 12] > 0))),
                    "x11_x12": int(sum((d[:, 10] < 0) & (d[:, 11] > 0))),
                    "all_radii": int(sum((d[:, :11] < 0).all(1) & (d[:, 11:] > 0).all(1))),
                }
            )
            # Split the band difference B=L-M exactly into size and composition terms.
            # Restrict ratios to the four stated sites, with strictly outward G in both arms.
            for x in RADII:

                def pair(k, j=x - 1, source=raw):
                    return np.stack([source[k + "_" + s][:, j] for s in ("nt", "pt")])

                g = pair("G")
                if not np.all(g > 0):
                    raise ValueError("Nonpositive G; composition diagnostic incomplete")
                low, mid = pair("low"), pair("mid")
                f = (low - mid) / g
                scale = (g[0] - g[1]) * f.mean(0)
                mix = g.mean(0) * (f[0] - f[1])
                np.testing.assert_allclose(scale + mix, d[:, x - 1], atol=1e-10)
                composition.append(
                    {
                        **label,
                        "x": x,
                        "D": d[:, x - 1].mean(),
                        "via_total": scale.mean(),
                        "via_mix": mix.mean(),
                        "mix_positive": int(sum(mix > 0)),
                        "low_share_nt": (low[0] / g[0]).mean(),
                        "low_share_pt": (low[1] / g[1]).mean(),
                        "low_above_mid_nt": int(sum(low[0] > mid[0])),
                        "low_above_mid_pt": int(sum(low[1] > mid[1])),
                    }
                )
    return locations, composition


def main(source, dest):
    guard(source, dest)
    data = ingest(source)
    output = summaries(data)
    output["accounting"] = list(factors(source, data))
    output["locations"], output["composition"] = diagnostics(data)
    for k, records in output.items():
        write(dest / (k + ".csv"), records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    main(**vars(cli.parse_args()))
