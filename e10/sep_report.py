"""E10-SEP: clock- and pair-matched scale, angular and connection statistics."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import digest

from e9.score import write

from .replica_report import expected, summary
from .sep import FIELDS, LINKS, LY, SHIFTS, WINDOWS, guard, lag_weight, smooth
from .surface_check import SHELLS, K, load_csv

MODES = tuple(f"k{i}" for i in K)
PANELS = ("pooled116", "new104")
TESTS = (
    "D",
    "without_k1",
    "without_k2",
    "ends",
    "neighbors",
    "interior",
    "central8",
    "lag",
    "smooth",
    "lag_rates",
    "smooth_rates",
    "lag_labels",
    "smooth_labels",
    "lag_coord",
    "smooth_coord",
    "lag_miller",
    "smooth_miller",
    "lag_interior",
    "smooth_interior",
)


def load(src, ids, controls):
    pins = json.loads((src / "complete.json").read_bytes())["files"]
    cases = [v for i in ids for v in (i, controls[i][0])]
    if len(cases) != 232 or set(cases) != set(pins):
        raise ValueError("Invalid run panel")
    data = []
    for key in cases:
        f = src / (key + ".npz")
        if digest(f) != pins[key]:
            raise ValueError("Reduction changed")
        with np.load(f, allow_pickle=False) as rec:
            data.append(dict(rec))
    out = {}
    for name in data[0]:
        v = np.stack([s[name] for s in data])
        if not np.isfinite(v).all():
            raise ValueError("Invalid reduction")
        out[name] = v.reshape(len(ids), 2, *v.shape[1:])
    if out["modes"].shape != (116, 2, 4, 34, 16, 12) or out["links"].shape != (116, 2, 2, 34, 7):
        raise ValueError("Bad support")
    np.testing.assert_allclose(out["modes"][:, :, 0], out["modes"][:, :, 1:3].mean(2))
    if out["real_error"].max() > 1e-8 or out["reference_error"].max() > 1e-6:
        raise ValueError("Covariance or published profiles changed")
    return out


def delta(a):
    return a[:, 0] - a[:, 1]


def angular(a, b):
    """Sum at each angle, before integration. a: pairs, arms, windows, x, z, k."""
    return np.einsum("pawxzk,paxzk->pawxz", a, b)


def views(modes, length, center):
    differences = delta(modes)
    d = differences[..., :2].sum(-1) - differences[..., 2:5].sum(-1)
    v = {
        "ends": d[..., [0, -1]].sum(-1),
        "neighbors": d[..., [1, -2]].sum(-1),
        "interior": d[..., 2:14].sum(-1),
        "central8": d[..., 4:12].sum(-1),
    }
    np.testing.assert_allclose(v["ends"] + v["neighbors"] + v["interior"], d.sum(-1), atol=1e-12)
    v.update(zip(MODES, np.moveaxis(differences.sum(-2), -1, 0), strict=True))
    positions = {"D": d}
    for name, weights in (("lag", lag_weight), ("smooth", lambda L: smooth(L, 80))):
        w = weights(length)
        rates = np.einsum("pwxzk,pxzk->pwxz", differences, w.mean(1))
        labels = np.einsum("pwxzk,pxzk->pwxz", modes.mean(1), delta(w))
        full = delta(angular(modes, w))
        np.testing.assert_allclose(rates + labels, full, atol=1e-12)
        positions[name] = full
        v[name] = full.sum(-1)
        v[name + "_interior"] = full[..., 2:14].sum(-1)
        v[name + "_labels"] = labels.sum(-1)
        v[name + "_rates"] = rates.sum(-1)
        v[name + "_coord"] = (differences * weights(np.asarray(LY))).sum((-1, -2))
        v[name + "_miller"] = delta(angular(modes, weights(center))).sum(-1)
    return v, positions


def compare(d):
    base = summary({"D": d})
    far_c, far_o = d[:, :9].mean(1), d[:, 13:].mean(1)
    step = np.diff(d, axis=1)
    mean = step.mean(0)
    return {
        **base,
        "adjacent_signs": int(((d[:, 10] < 0) & (d[:, 11] > 0)).sum()),
        "step": mean[10],
        "step_positive": int((step[:, 10] > 0).sum()),
        "largest_step": mean.max(),
        "largest_right_x": int(mean.argmax()) + 2,
        "largest_at_LCFS": int(((step[:, 10] > 0) & (step[:, 10] == step.max(1))).sum()),
        "far_closed": far_c.mean(),
        "far_open": far_o.mean(),
        "far_both": int(((far_c < 0) & (far_o > 0)).sum()),
    }


def derived(v):
    d = v["k1"] + v["k2"] - v["k3"] - v["k4"] - v["k5"]
    np.testing.assert_allclose(d, v["ends"] + v["neighbors"] + v["interior"], rtol=2e-7, atol=5e-7)
    for name in ("lag", "smooth"):
        np.testing.assert_allclose(
            v[name], v[name + "_labels"] + v[name + "_rates"], rtol=2e-7, atol=5e-7
        )
    return {**v, "D": d, "without_k1": d - v["k1"], "without_k2": d - v["k2"]}


def selections(ids, controls):
    mask = np.array([controls[i][1] != "pilot" for i in ids])
    if mask.sum() != 104 or len(ids) != 116:
        raise ValueError("Incomplete panels")
    return dict(zip(PANELS, [np.ones(len(ids), dtype=bool), mask], strict=True))


def link_row(samples):
    same, other = samples[:, 0], samples[:, 1]
    n = len(SHIFTS)
    return {
        "runs": len(samples),
        **dict(zip(LINKS, samples.mean(0), strict=True)),
        "deck_over_turn": int((same > other).sum()),
        "deck_first": int((same > samples[:, 1:n].max(1)).sum()),
        "zero_first": int((samples[:, n - 1] > samples[:, : n - 1].max(1)).sum()),
    }


def connections(links, masks):
    for group, mask in masks.items():
        for name, selected in (("both", slice(None)), ("nt", slice(1)), ("pt", slice(1, 2))):
            v = links[mask, selected].reshape(-1, 2, 34, len(LINKS))
            for i, field in enumerate(FIELDS):
                tag = {"group": group, "arm": name, "field": field}
                for region, sl in (("closed", slice(11)), ("open", slice(11, None))):
                    yield {**tag, "region": region, **link_row(v[:, i, sl].mean(1))}
                for j, x in enumerate(SHELLS):
                    yield {**tag, "region": x, **link_row(v[:, i, j])}


def private(src, dest, ids, controls, masks):
    data = load(src, ids, controls)
    a, length = data["modes"], data["length"]
    v, angles = views(a, length, data["center"])
    audit, observations = [], []
    for i, sid in enumerate(ids):
        pt = controls[sid][0]
        for j, key in enumerate((sid, pt)):
            l = length[i, j]
            audit.append(
                {
                    "run": key,
                    **{k: data[k][i, j] for k in ("reference_error", "real_error", "gxx_ulp")},
                    "min_L_m": l.min(),
                    "max_L_m": l.max(),
                    "center_error": abs(l / data["center"][i, j] - 1).max(),
                }
            )
        for w, window in enumerate(WINDOWS):
            for x in SHELLS:
                observations.append(
                    {
                        "nt": sid,
                        "pt": pt,
                        "window": window,
                        "x": x,
                        **{k: val[i, w, x - 1] for k, val in v.items()},
                    }
                )
    write(dest / "audit.csv", audit)
    write(dest / "series.csv", observations)
    write(dest / "connections.csv", list(connections(data["links"], masks)))
    cells = []
    for group, mask in masks.items():
        angle_means = {name: arr[mask, 0].mean(0) for name, arr in angles.items()}
        local = delta(a[mask, :, 0]).mean(0)
        for j, x in enumerate(SHELLS):
            for z in range(16):
                cells.append(
                    {
                        "group": group,
                        "x": x,
                        "z": z,
                        **dict(zip(MODES, local[j, z], strict=True)),
                        **{k: mean[j, z] for k, mean in angle_means.items()},
                    }
                )
    write(dest / "angles.csv", cells)
    sweep = []
    for s in range(40, 161, 2):
        guard(src / "complete.json", src, dest)
        responses = delta(angular(a, smooth(length, s))).sum(-1)
        if s == 80:
            np.testing.assert_allclose(responses, v["smooth"], atol=1e-12)
        for group, mask in masks.items():
            for w, window in enumerate(WINDOWS):
                sweep.append(
                    {"group": group, "window": window, "mm": s, **compare(responses[mask, w])}
                )
    write(dest / "sweep.csv", sweep)


def public(src, dest, ids, controls, masks):
    rows = load_csv(src / "series.csv")
    if len(rows) != len(ids) * len(WINDOWS) * len(SHELLS):
        raise ValueError("Incomplete series")
    for i, row in enumerate(rows):
        pair, j = divmod(i, 34 * len(WINDOWS))
        w, r = divmod(j, 34)
        sid = ids[pair]
        if (row["nt"], row["pt"], row["window"], int(row["x"])) != (
            sid,
            controls[sid][0],
            WINDOWS[w],
            r + 1,
        ):
            raise ValueError("Invalid pairing or support")
    v = derived(
        {
            k: np.array([float(r[k]) for r in rows]).reshape(len(ids), len(WINDOWS), 34)
            for k in rows[0]
            if k not in ("nt", "pt", "window", "x")
        }
    )
    if not all(np.isfinite(a).all() for a in v.values()):
        raise ValueError("Nonfinite series")
    scores, profiles, strata = [], [], []
    for group, mask in masks.items():
        for w, window in enumerate(WINDOWS):
            tag = {"group": group, "window": window}
            block = {k: a[mask, w] for k, a in v.items()}
            for name in TESTS:
                scores.append({**tag, "stat": name, **compare(block[name])})
            for i, x in enumerate(SHELLS):
                profiles.append({**tag, "x": x, **{k: a[:, i].mean() for k, a in block.items()}})
            if window == "common":
                for column, key in enumerate(("kappa", "abs_delta", "MW"), 2):
                    by = np.array([controls[i][column] for i in ids])[mask]
                    for level in sorted(set(by)):
                        for name in ("D", "interior", "lag", "smooth"):
                            strata.append(
                                {
                                    "group": group,
                                    "by": key,
                                    "value": level,
                                    "stat": name,
                                    **compare(block[name][by == level]),
                                }
                            )
    write(dest / "scores.csv", scores)
    write(dest / "profiles.csv", profiles)
    write(dest / "groups.csv", strata)


def main(src, dest, *, from_cuts=False):
    guard(src / "complete.json", src, dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    controls = expected()
    ids = sorted(controls)
    masks = selections(ids, controls)
    if from_cuts:
        private(src, dest, ids, controls, masks)
    public(dest if from_cuts else src, dest, ids, controls, masks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--from-cuts", action="store_true")
    main(**vars(cli.parse_args()))
