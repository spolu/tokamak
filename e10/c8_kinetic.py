"""E10: pilot-only linear probes of local fluctuation information in temporal heads."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from forecast import data, exports, moment13
from scipy.linalg import solve

from . import c8
from . import c8_heads as hd
from .c8 import require

KINDS = ("central", "raw", "last_2us", "last_8us", "next_2us")
PRIMARY = tuple(k.replace("M3", "C3") for k in moment13.M3)
LABELS = (
    *PRIMARY,
    *moment13.M3,
    *(f"{name}_{field}" for name in KINDS[2:] for field in data.FIELDS),
)
RIDGE = 0.01
# Latest standardized moment9 patch plus seven local products per species, seven older patches,
# latest-only head values, full-context head messages, then eight cells per response.
NX = (9 + 2 * 7) * 8
NH = NX + 7 * 9 * 8
ND = len(hd.NAMES) * hd.WIDTH
NS = NH + ND
NF = NS + ND
NY = len(LABELS) * 8
X, OLD, ONE, DELTA, Y = np.split(np.arange(NF + NY), (NX, NH, NS, NF))
VIEWS = {"X": X, "H": np.r_[X, OLD], "S": np.r_[X, ONE], "HS": np.r_[X, OLD, ONE]}


def patch(a):
    """[channels,x,y,z] → [patches,channels*8]; z is fastest within a patch."""
    c = len(a)
    x, y, z = hd.GRID
    return a.reshape(c, x, 2, y, 2, z, 2).transpose(1, 3, 5, 0, 2, 4, 6).reshape(hd.PATCHES, -1)


def center(a):
    # Subtract at fixed within-patch cell, including y parity, not across radial positions.
    b = a.reshape(*hd.GRID, -1).astype(np.float64, copy=False)
    return (b - b.mean(1, keepdims=True)).reshape(hd.PATCHES, -1)


def products(fields):
    # Use the same species-specific reference speed for every order of velocity moment.
    n, m, par, perp = np.split(fields[:8].astype(np.float64) / 1e19, 4)
    v = np.array([1e6, 1e4]).reshape(2, 1, 1, 1)
    m, par, perp = m / v, par / v**2, perp / v**2
    return n, v, np.stack((n * m * par, m**3, n * m * perp, n**2 * m, m * par, m * perp, n * m))


def latest(fields, standardized):
    _, _, z = products(fields)
    return center(patch(np.concatenate([standardized, z.reshape(-1, *data.GRID)])))


def kinetic(fields, m3):
    """Division-free central moments × n² and raw M3, species then direction."""
    n, v, z = products(fields)
    raw = m3.astype(np.float64).reshape(2, 2, *data.GRID) * 1e11 / v[:, None] ** 3
    central = n[:, None] ** 2 * raw
    central[:, 0] += 2 * z[1] - 3 * z[0]
    central[:, 1] -= z[2]
    return np.concatenate([central, raw]).reshape(8, *data.GRID)


def design(rec):
    fields = rec["states"][-2]  # following state is not a predictor
    t = rec["standardized"].astype(np.float64)
    features = np.concatenate(
        [
            latest(fields, t[-1]),
            center(patch(t[:-1].reshape(-1, *data.GRID))),
            center(rec["spatial"]),
            center(rec["delta"]),
        ],
        axis=1,
    )
    response = center(
        patch(
            np.concatenate(
                [
                    kinetic(fields, rec["m3"]),
                    t[-1] - t[-2],
                    t[-1] - t[-5],
                    rec["target"] - t[-1],
                ]
            )
        )
    )
    require(
        features.shape == (hd.PATCHES, NF) and response.shape == (hd.PATCHES, NY), "Wrong design"
    )
    return features, response


def moments(features, response):
    a = np.concatenate([features, response], axis=1)
    cov = a.T @ a
    # The half-turn only changes cross terms with D; its own Gram is invariant.
    other = np.concatenate([features[:, :NS], response], axis=1)
    delta = features[:, NS:].reshape(*hd.GRID, ND)
    shifted = np.roll(delta, hd.GRID[1] // 2, axis=1).reshape(-1, ND)
    return cov, other.T @ shifted


def cache(root, folder, out, group):
    hd.guard(root, out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    hashes = {}
    for case, pos, row in hd.records(folder / group, group, hd.POSITIONS):
        hd.guard(root, out)
        gram, shift = moments(*design(row))
        if pos == hd.POSITIONS[0]:
            accum, offset = gram, shift
            nonpositive = 0
        else:
            accum += gram
            offset += shift
        nonpositive += int(np.sum(row["states"][-2, :2] <= 0))
        if pos == hd.POSITIONS[-1]:
            name = case.sid + ".npz"
            hashes[name] = hd.persist(
                out, name, gram=accum, shifted=offset, nonpositive=nonpositive
            )
            print(case.sid, "seconds", round(time.monotonic() - start, 1), flush=True)
    hd.save(out, group, "cpu", hashes, positions=hd.POSITIONS)


def load(folder, group):
    path = folder / (group + "-cov")
    info = json.loads((path / "done.json").read_bytes())
    require(
        info["group"] == group
        and info["checkpoint"] == c8.CHECKPOINT
        and tuple(info["positions"]) == hd.POSITIONS,
        "Wrong feature panel",
    )
    require(
        set(info["files"]) == {c.sid + ".npz" for c in hd.cases(group)}, "Incomplete feature panel"
    )
    for case in hd.cases(group):
        name = case.sid + ".npz"
        require(exports.digest(path / name) == info["files"][name], "Changed feature panel")
        with np.load(path / name, allow_pickle=False) as rec:
            yield case, rec["gram"], rec["shifted"], int(rec["nonpositive"])


def replace_cross(gram, offset):
    changed = gram.copy()
    untouched = np.r_[X, OLD, ONE, Y]
    changed[np.ix_(untouched, DELTA)] = offset
    changed[np.ix_(DELTA, untouched)] = offset.T
    return changed


def ridge(gram, x, y):
    """Unscaled coefficients. Equivalent to training-feature RMS scaling with a fixed penalty."""
    xx = gram[np.ix_(x, x)]
    xy = gram[np.ix_(x, y)]
    scale = np.sqrt(np.diag(xx))
    require((scale > 0).all(), "Constant feature")
    a = xx / scale[:, None] / scale[None, :]
    a.flat[:: len(x) + 1] += RIDGE
    return solve(a, xy / scale[:, None], assume_a="pos") / scale[:, None]


def errors(gram, x, y, coefficients):
    cross = gram[np.ix_(x, y)]
    second = gram[np.ix_(x, x)] @ coefficients
    err = np.diag(gram)[y] + ((second - 2 * cross) * coefficients).sum(axis=0)
    require(np.isfinite(err).all() and (err > 0).all(), "Invalid fit or error")
    return err.reshape(-1, 8).sum(1)


def head(h):
    return DELTA.reshape(-1, hd.WIDTH)[h]


def screen(train, held, target, base=X):
    xs = [base, *(np.r_[base, head(i)] for i in range(len(hd.NAMES)))]
    result = []
    for x in xs:
        w = ridge(train, x, target)
        result.append([errors(g, x, target, w) for g in held])
    return np.stack(result, axis=1)


def select(pilots):
    """Rank only primary targets, leaving out both signs of one power at a time."""
    require(tuple(pilots) == exports.cohort("pilot"), "No non-pilot labels in selection")
    target = Y[:32]
    scores = {}
    for power in sorted({c.power for c in pilots}):
        held = [c for c in pilots if c.power == power]
        require(len(held) == 2 and held[0].delta == -held[1].delta, "Power fold")
        train = sum(g for c, g in pilots.items() if c.power != power)
        err = screen(train, [pilots[c] for c in held], target)
        scores.update(zip(held, 1 - err[:, 1:] / err[:, :1], strict=True))
    z = np.stack([scores[c] for c in pilots])
    best = np.median(z, axis=0)
    h, k = np.unravel_index(best.argmax(), best.shape)
    return int(h), int(k), z


def fit(root, folder, out):
    hd.guard(root, out)
    pilots = {}
    shifts = []
    invalid = []
    for case, g, offset, count in load(folder, "pilot"):
        pilots[case] = g
        shifts.append(offset)
        invalid.append(count)
    h, k, cv = select(pilots)
    print("pilot pick", hd.NAMES[h], PRIMARY[k], "median", np.median(cv[:, h, k]), flush=True)
    train, cross = sum(pilots.values()), sum(shifts)
    y = Y[8 * k : 8 * (k + 1)]
    cols = np.r_[X, head(h)]
    direction = ridge(train, cols, y)
    expected = ridge(train, X, head(h))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    hashes = {
        "selected.npz": hd.persist(
            out,
            "selected.npz",
            h=h,
            k=k,
            cv=cv,
            direction=direction,
            expected=expected,
            invalid=invalid,
        )
    }
    hd.guard(root, out)
    hd.save(out, "pilot", "cpu", hashes, penalty=RIDGE)
    return train, cross


def choice(folder):
    meta = json.loads((folder / "done.json").read_bytes())
    name = "selected.npz"
    require(
        meta["group"] == "pilot"
        and meta["penalty"] == RIDGE
        and meta["checkpoint"] == c8.CHECKPOINT
        and exports.digest(folder / name) == meta["files"][name],
        "Unverified pilot choice",
    )
    with np.load(folder / name, allow_pickle=False) as rec:
        result = dict(rec)
    require(
        tuple(np.unravel_index(np.median(result["cv"], axis=0).argmax(), (34, 4)))
        == (int(result["h"]), int(result["k"])),
        "Pilot mismatch",
    )
    return result


def evaluate(root, folder, train, offset):
    hd.guard(root, folder)
    records = list(load(folder, "labeled"))
    require(tuple(c for c, *_ in records) == hd.KINETIC, "Unexpected validation set")
    held = [g for c, g, s, n in records]
    results = {
        "power": np.stack([np.diag(g)[Y].reshape(-1, 8).sum(1) for g in held]),
        "invalid": np.array([n for _, _, _, n in records]),
    }
    for changed in (False, True):
        fitpanel = replace_cross(train, offset) if changed else train
        tests = [replace_cross(g, s) for _, g, s, _ in records] if changed else held
        for name, base in VIEWS.items():
            for ext in ("_shift",) if changed else ("", "_D"):
                hd.guard(root, folder)
                x = np.r_[base, DELTA] if ext else base
                w = ridge(fitpanel, x, Y)
                results[name + ext] = np.stack([errors(test, x, Y, w) for test in tests])
                print(name + ext, "complete", flush=True)
    heads = screen(train, held, Y)
    np.testing.assert_allclose(heads[:, 0], results["X"], rtol=1e-10)
    results["head"] = heads[:, 1:]
    hd.guard(root, folder)
    hd.persist(folder, "validation.npz", **results)


def run(root, folder):
    for group in ("pilot", "labeled"):
        cache(root, folder, folder / (group + "-cov"), group)
        if group == "pilot":
            gram, offset = fit(root, folder, folder / "fit")
    evaluate(root, folder, gram, offset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
