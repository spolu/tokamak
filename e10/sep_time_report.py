"""E10-SEP-T: time support, within-pair changes, and unchanged-window comparisons."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from forecast.exports import digest

from e9.score import write

from .replica_report import expected
from .sep_time import HERE, METRICS, STAT, SUPPORT, TARGET, T, check, running
from .surface_check import load_csv

SLOTS = (4, 8, 16, 32, 50, 100, 200)
LABELS = (*METRICS, "joint")
REGIONS = ("closed", "open", "x11", "x12")


def regional(p):
    if p.shape[-1] != 34 or not np.isfinite(p).all():
        raise ValueError("Missing radial support")
    return np.stack((p[..., :11].mean(-1), p[..., 11:].mean(-1), p[..., 10], p[..., 11]), axis=-1)


def classify(y):
    """Last two axes are three signed metrics, four regions."""
    if y.shape[-2:] != (3, 4) or not np.isfinite(y).all():
        raise ValueError("Missing measurements")

    def joint(a):
        return np.concatenate([a, a.all(axis=-1, keepdims=True)], axis=-1)

    closed, opened = joint(y[..., 0] < 0), joint(y[..., 1] > 0)
    return {
        "closed": closed,
        "open": opened,
        "hit": closed & opened,
        "adjacent": joint((y[..., 2] < 0) & (y[..., 3] > 0)),
    }


def count(b):
    return np.asarray(b).sum(axis=0, dtype=np.int64)


def pairs_of_windows(h, n):
    """h has one boolean per start. Adjacent windows *within* a placement share no frames."""
    first, last = h[:-n], h[n:]
    return {
        "HH": count(first & last),
        "HM": count(first & ~last),
        "MH": count(~first & last),
        "MM": count(~first & ~last),
        "HMH": count(h[: -2 * n] & ~h[n:-n] & h[2 * n :]),
    }


def opposite_half(h, n, half):
    """Contingency with an equally defined reference from the non-overlapping other half."""
    m = T // 2 - n + 1
    if m <= 0:
        return {k: np.zeros(h.shape[1:], dtype=int) for k in ("yy", "yn", "ny", "nn")}
    trial = np.stack((h[:m], h[-m:]))
    ref = half[[1, 0], None]
    return {
        key: np.count_nonzero(a & b, axis=(0, 1))
        for key, a, b in [
            ("yy", trial, ref),
            ("yn", trial, ~ref),
            ("ny", ~trial, ref),
            ("nn", ~trial, ~ref),
        ]
    }


def census(y, n):
    """Input time, pair, support, metric, region. Retain all placements."""
    if y.shape[0] != T or n not in SLOTS:
        raise ValueError("Unexpected duration")
    masks = classify(running(y, n))
    h = masks["hit"]
    totals = {k: count(v) for k, v in masks.items()}
    totals.update(pairs_of_windows(h, n))
    half = classify(np.stack([v.mean(0) for v in np.split(y, 2)]))["hit"]
    totals.update(opposite_half(h, n, half))
    if 2 * n <= T:
        whole = classify(running(y, 2 * n))["hit"]
        totals["MH_whole"] = count(~h[:-n] & h[n:] & whole)
    else:
        totals["MH_whole"] = np.zeros_like(totals["hit"])
    totals["full"] = classify(y.mean(0))["hit"].astype(int)
    return totals


def read_pairs(src):
    lookup = expected()
    manifest = json.loads((src / "complete.json").read_bytes())
    if set(manifest["files"]) != set(lookup):
        raise ValueError("Incomplete reduction")
    audits = []
    samples = []
    odd = []
    for nt in sorted(lookup):
        path = src / (nt + ".npz")
        if path.is_symlink() or digest(path) != manifest["files"][nt]:
            raise ValueError("Changed pair")
        with np.load(path, allow_pickle=False) as rec:
            pt, _, k, d, p = lookup[nt]
            if str(rec["nt"]) != nt or str(rec["pt"]) != pt:
                raise ValueError("Wrong identity")
            v = rec["profiles"]
            u = rec["odd"]
            if v.shape != (T, 2, 3, 34) or u.shape != (2, 193, 2) or not np.isfinite(u).all():
                raise ValueError("Missing support")
            err, parseval, profile = rec["errors"]
            prev, pref = rec["reference"]
            if not (
                max(err, parseval, profile) < 1e-8
                and prev < 2e-6
                and pref < 1e-8
                and float(rec["skew"]) < 0.05
            ):
                raise ValueError("Unverified reduction")
            samples.append(regional(v))
            odd.append(u)
            audits.append(
                {
                    "nt": nt,
                    "pt": pt,
                    "kappa": k,
                    "abs_delta": d,
                    "MW": p,
                    "first_frame": int(rec["first"]),
                    "max_skew_us": float(rec["skew"]),
                    "mode_check": err,
                    "parseval": parseval,
                    "shell_check": profile,
                    "prior_profile": prev,
                    "prior_coherence": pref,
                }
            )
    return audits, np.stack(samples, axis=1), np.stack(odd)


def reversals(ids, u):
    # u: pair, side, consecutive 8-slot starts, observable. Require all
    # components positive before and all negative after, not just a mean flip.
    for sid, block in zip(ids, u, strict=True):
        for side, sel in [("nt", slice(1)), ("pt", slice(1, 2)), ("both", slice(None))]:
            for metric, sl in zip(
                (*STAT, "joint"), (slice(1), slice(1, 2), slice(None)), strict=True
            ):
                values = block[sel, :, sl]
                pos = (values > 0).all(axis=(0, 2))
                neg = (values < 0).all(axis=(0, 2))
                yield {
                    "nt": sid,
                    "side": side,
                    "metric": metric,
                    "windows": len(pos),
                    "positive": pos.sum(),
                    "negative": neg.sum(),
                    "placements": len(pos) - 8,
                    "positive_first": pos[:-8].sum(),
                    "reversals": (pos[:-8] & neg[8:]).sum(),
                }


def restart(y, first):
    other = load_csv(HERE / "phase/shaping.csv")
    phase = {(r["window"], r["support"], r["metric"], r["region"]): r for r in other}
    for w, start, n in [("early", 506, 8), ("late", 514, 8), ("all", 506, 16)]:
        if not 0 <= start - first <= T - n:
            raise ValueError("Missing phase clocks")
        values = running(y, n)
        for si, s in enumerate(SUPPORT):
            for j, label in enumerate(METRICS):
                for i, region in enumerate(REGIONS):
                    row = phase[w, s, label, region]
                    sample = values[:, si, j, i]
                    v = sample[start - first]
                    yield {
                        "window": w,
                        "support": s,
                        "metric": label,
                        "region": region,
                        "archive": v,
                        "windows": len(sample),
                        "at_or_below": int((sample <= v).sum()),
                        "p10": np.quantile(sample, 0.1),
                        "p50": np.median(sample),
                        "p90": np.quantile(sample, 0.9),
                        **{k: float(row[k]) for k in ("A_min", "A_mean", "A_max", "B")},
                    }


def measure(src, dest):
    audits, y, u = read_pairs(src)
    ids = [r["nt"] for r in audits]
    rows = []
    panel = []
    for n in SLOTS:
        tally = census(y, n)
        pooled = classify(running(y.mean(axis=1), n))
        for j, s in enumerate(SUPPORT):
            for k, label in enumerate(LABELS):
                tag = {"support": s, "metric": label, "us": 2 * n}
                panel.append(
                    {
                        **tag,
                        "starts": T - n + 1,
                        **{name: int(count(a)[j, k]) for name, a in pooled.items()},
                    }
                )
                for i, nt in enumerate(ids):
                    rows.append(
                        {
                            "nt": nt,
                            "pt": audits[i]["pt"],
                            **tag,
                            **{key: int(value[i, j, k]) for key, value in tally.items()},
                        }
                    )
    at = ids.index(TARGET[0])
    if audits[at]["pt"] != TARGET[1]:
        raise ValueError("Phase pair changed")
    for name, data in [
        ("audit", audits),
        ("windows", rows),
        ("aligned", panel),
        ("coherence", list(reversals(ids, u))),
        ("restart", list(restart(y[:, at], audits[at]["first_frame"]))),
    ]:
        write(dest / (name + ".csv"), data)


def groups(nt, lookup):
    pt, sub, _, d, _ = lookup[nt]
    yield "pooled116"
    if sub != "pilot":
        yield "new104"
    yield "weak29" if d == 0.15 else "strong87"
    if (nt, pt) == TARGET:
        yield "phase1"


def total(rows, name):
    return sum(int(r[name]) for r in rows)


def summarize(src):
    lookup = expected()
    data = defaultdict(list)
    seen = set()
    for r in load_csv(src / "windows.csv"):
        nt, s, label, us = r["nt"], r["support"], r["metric"], int(r["us"])
        n = us // 2
        key = (nt, s, label, us)
        if (
            key in seen
            or s not in SUPPORT
            or label not in LABELS
            or us != 2 * n
            or n not in SLOTS
            or r["pt"] != lookup[nt][0]
        ):
            raise ValueError("Unexpected pair or window")
        seen.add(key)
        if not (
            all(0 <= int(r["hit"]) <= int(r[key]) <= T - n + 1 for key in ("closed", "open"))
            and 0 <= int(r["adjacent"]) <= T - n + 1
            and all(int(r[k]) >= 0 for k in ("HH", "HM", "MH", "MM", "yy", "yn", "ny", "nn"))
            and r["full"] in ("0", "1")
            and sum(int(r[a]) for a in ("HH", "HM", "MH", "MM")) == max(0, T - 2 * n + 1)
            and sum(int(r[a]) for a in ("yy", "yn", "ny", "nn")) == 2 * max(0, 101 - n)
            and 0 <= int(r["MH_whole"]) <= int(r["MH"])
            and 0 <= int(r["HMH"]) <= max(0, T - 3 * n + 1)
        ):
            raise ValueError("Invalid placement counts")
        for group in (*groups(nt, lookup), "long_yes" if int(r["full"]) else "long_no"):
            data[group, s, label, us].append(r)
    if len(seen) != len(lookup) * len(SLOTS) * len(SUPPORT) * len(LABELS):
        raise ValueError("Incomplete counts")
    for (group, s, label, us), rows in sorted(data.items()):
        n = us // 2
        size = len(rows)
        m = T - n + 1
        hits = np.array([int(r["hit"]) for r in rows])
        q = np.quantile(hits / m, [0.1, 0.5, 0.9])
        record = {
            "panel": group,
            "support": s,
            "metric": label,
            "us": us,
            "pairs": size,
            "windows": m * size,
            "fraction": hits.sum() / (m * size),
            "p10": q[0],
            "median": q[1],
            "p90": q[2],
            "majority": int((2 * hits > m).sum()),
            "always": int((hits == m).sum()),
            "never": int((hits == 0).sum()),
            "doubles": max(0, T - 2 * n + 1) * size,
            "triples": max(0, T - 3 * n + 1) * size,
        }
        for k in (
            "hit",
            "closed",
            "open",
            "adjacent",
            "full",
            "HH",
            "HM",
            "MH",
            "MM",
            "HMH",
            "MH_whole",
            "yy",
            "yn",
            "ny",
            "nn",
        ):
            record[k] = total(rows, k)
        for k in ("HM", "MH", "HMH", "MH_whole"):
            record["pairs_" + k] = sum(int(r[k]) > 0 for r in rows)
        yield record


def preference(src):
    lookup = expected()
    data = defaultdict(list)
    seen = set()
    for r in load_csv(src / "coherence.csv"):
        nt = r["nt"]
        key = (nt, r["side"], r["metric"])
        if (
            key in seen
            or r["side"] not in ("nt", "pt", "both")
            or r["metric"] not in (*STAT, "joint")
            or not (
                int(r["windows"]) == 193
                and int(r["placements"]) == 185
                and 0 <= int(r["reversals"]) <= int(r["positive_first"]) <= 185
            )
        ):
            raise ValueError("Invalid preference row")
        seen.add(key)
        for g in groups(nt, lookup):
            data[g, *key[1:]].append(r)
    if len(seen) != 116 * 9:
        raise ValueError("Incomplete coherence panel")
    for (group, side, label), rows in sorted(data.items()):
        yield {
            "panel": group,
            "side": side,
            "metric": label,
            "pairs": len(rows),
            "pairs_reversing": sum(int(r["reversals"]) > 0 for r in rows),
            **{
                k: total(rows, k)
                for k in (
                    "windows",
                    "positive",
                    "negative",
                    "placements",
                    "positive_first",
                    "reversals",
                )
            },
        }


def main(src, dest, *, from_cuts=False):
    check(src / "complete.json", src, dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    if from_cuts:
        measure(src, dest)
        src = dest
    check(src / "complete.json", src, dest)
    write(dest / "summary.csv", list(summarize(src)))
    write(dest / "reversals.csv", list(preference(src)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--from-cuts", action="store_true")
    for name in ("src", "dest"):
        cli.add_argument(name, type=Path)
    main(**vars(cli.parse_args()))
