"""E10-C8-R: frozen density phase tests on all 220 available training simulations."""

import argparse
import fcntl
import json
import time
from pathlib import Path

import numpy as np
from forecast import e5_panel, exports

from . import c8_dispersion as t
from . import c8_drift as d
from . import c8_drift_fit as fit
from . import c8_drift_offset as prior
from . import c8_identify as identify
from . import c8_identify_report as history
from . import c8_phase as ph
from . import c8_scan_inputs as src
from . import channels
from .c8 import require
from .c8_values import Grid

ALPHAS = (-0.5, *(j / 10 for j in range(11)), 1.25)
EXTRA = tuple(x for x in ALPHAS if x not in (0, 0.5))
BASE = ("stationary", "E", "legacy", "gain", "half", "ion", "spatial")
RULES = (*BASE, *(f"a{x:g}" for x in EXTRA))
SWEEP = [RULES.index({0: "E", 0.5: "half"}.get(x, f"a{x:g}")) for x in ALPHAS]
WINDOWS = ("terminal", "common", "double", "early", "late", "quiet", "active")
CONTRASTS = ("E", "half", "ion", "reverse")
PILOTS = frozenset(exports.cohort("pilot"))


def controls(folder):
    p = folder.parent / "diamagnetic"
    for key in ("pilot", "fit"):
        require(exports.digest(p / key / "done.json") == t.PINS[key], "Wrong pilot calibration")
    coef, _, _ = fit.fitted(p)
    offsets = prior.calibration(p)
    return float(coef["gain"][0]), float(coef["ion"][3]), offsets["spatial"]


def geometry(path, receipt):
    exports.verify_file(path, receipt)
    with np.load(path, allow_pickle=False) as g:
        geo = {k: g[k].astype(float) for k in ("x", "y", "z", "jacobgeo", "b_i", "bmag", "gij")}
    edges = [np.diff(geo[k]) for k in "xyz"]
    require(tuple(map(len, edges)) == (36, 24, 16), "Not the native grid")
    for step in edges:
        np.testing.assert_allclose(step, step[0], rtol=1e-12)
    jac = geo["jacobgeo"]
    require((jac > 0).all() and (geo["bmag"] > 0).all(), "Invalid geometry")
    grid = Grid(
        *(v[0] for v in edges), jac, geo["b_i"][2] / (jac * geo["bmag"]), geo["gij"][[0, 1, 3]]
    )
    return grid, geo


def observations(folder, cache, index, clocks, ends, c):
    branch = folder / "source"
    frames = len(clocks[c][0])
    slots, origins = src.times(frames, ends[c.group])
    x = src.load(branch, c, index[c.sid], slots)
    src.check_rows(x, slots, channels.read_case(c, index[c.sid], clocks[c]))
    meta = src.prior.marker(index, c)[src.prior.GEOMETRY]
    grid, geo = geometry(cache / "geometry" / (meta["sha256"] + ".npz"), meta)
    seq = origins[..., None] + np.arange(3)
    ix = np.searchsorted(slots, seq)
    np.testing.assert_array_equal(slots[ix], seq)
    return x, ix, grid, geo


def state(x, ix, grid):
    positions = np.unique(ix[..., 0])
    profiles = []
    frame = np.zeros((9, 36, 24, 16), np.float32)
    for pos in positions:
        frame[list(src.COLS)] = x[pos]
        profiles.append(d.profiles(frame, grid)[0])
    v = np.stack(profiles)[np.searchsorted(positions, ix[..., 0])]
    n = x[:, :2].mean(1, dtype=float) / 1e19
    z = ph.analytic(d.coarse(d.coarse(n, 1), -1))
    den = n[ix[0, :, 0], :12]
    background = den.mean(2, keepdims=True)
    intensity = np.sqrt(
        np.mean((den - background) ** 2, axis=(1, 2, 3)) / np.mean(background**2, axis=(1, 2, 3))
    )
    return z, v, intensity


def steps(v, params):
    gamma, beta, offsets = params
    e, electron, ion = np.moveaxis(v, 1, 0)
    return np.stack(
        (
            0 * e,
            e,
            1.25 * e,
            gamma * e,
            e + 0.5 * electron,
            e + beta * ion,
            e + offsets,
            *(e + a * electron for a in EXTRA),
        ),
        1,
    )


def errors(now, label, displacement):
    # Keep one rule in memory at a time; accumulate in float64. No phase unwrapping.
    mag = abs(label) * abs(now)
    require((mag > 0).all(), "Undefined endpoint phase")
    u = label / abs(label)
    costs = []
    for step in np.moveaxis(displacement, 1, 0):
        pred = d.shift(now, 2 * step)
        amp = abs(pred)
        require((amp > 0).all(), "Undefined predicted phase")
        costs.append((mag * abs(u - pred / amp) ** 2 / 2).sum((2, 3)))
    c = t.cross(now, label)
    modal = t.mode_errors(c[:, None], displacement[..., None])[:, 0].sum(3)
    return np.stack(costs, 1), modal


def windows(terminal, common, double, intensity):
    order = np.argsort(intensity, kind="stable")
    return np.stack(
        [
            r.sum(0)
            for r in (
                terminal,
                common,
                double,
                terminal[:9],
                terminal[9:],
                terminal[order[:9]],
                terminal[order[9:]],
            )
        ]
    )


def differences(c, v, beta):
    e, s, q = np.moveaxis(v, 1, 0)
    rules = np.stack((e, 1.25 * e, e + s / 2, e - s / 2, e + beta * q), axis=1)
    i, j = np.triu_indices(19, 1)
    change = identify.contrast(c, i, j)
    results, counts = [], []
    for sl in ph.REGIONS.values():
        delta = rules[j, :, sl] - rules[i, :, sl]
        sets = identify.selections(delta, i, j)
        idx = [0, 2, 4, 3]
        levels = t.mode_errors(c[:, None, sl], rules[:, idx, sl, :, None])[:, 0].sum((0, 2, 3, 4))
        diff = t.mode_errors(change[:, None, sl], delta[:, idx, ..., None])[:, 0].sum(-1)
        matched = np.einsum("mtxz,trxz->mr", sets.astype(float), diff)
        results.append(np.vstack((levels, matched)))
        counts.append([len(e) * e[:, sl].shape[1] * 8, *sets.sum((1, 2, 3))])
    return np.stack(results), np.array(counts), history.history_loss(c[:, None], v, beta)[:, 0]


def measure(x, ix, grid, params):
    z, v, intensity = state(x, ix, grid)
    data = []
    for group, lag in ((0, 1), (1, 1), (0, 2)):
        at = ix[group]
        data.append(errors(z[at[:, 0]], z[at[:, lag]], lag * steps(v[group], params)))
    primary, modes = [windows(*entry, intensity) for entry in zip(*data, strict=True)]
    c = t.cross(z[ix[0, :, 0]], z[ix[0, :, 1]])
    diff, support, past = differences(c, v[0], params[1])
    for g, sl in enumerate(ph.REGIONS.values()):
        np.testing.assert_allclose(diff[g, 0, :3], modes[0, [1, 4, 5], sl].sum((1, 2)), rtol=1e-11)
    for a in (primary, modes):
        for p in (3, 5):
            np.testing.assert_allclose(a[0], a[p] + a[p + 1], rtol=1e-12)
    support_data = []
    for ids in ix:
        frame = x[ids[:, 0], :4]
        avg = frame.mean(3, dtype=float)
        support_data.append(
            np.stack(
                ((frame <= 0).sum((0, 2, 3, 4)), (avg <= 0).sum((0, 2, 3)), avg.min((0, 2, 3)))
            )
        )
    require((primary > 0).all() and (modes > 0).all() and (past > 0).all(), "Undefined score")
    return {
        "loss": primary,
        "modes": modes,
        "diff": diff,
        "support": support,
        "past": past,
        "validity": np.stack(support_data),
        "intensity": intensity,
        "profile": v,
    }


def run(root, panel, cache, folder, wait):
    branch, out = folder / "source", folder / "scan"
    require(0 <= wait <= 6 * 3600, "Wait limit")

    def check():
        src.guard(root, out, branch, cache, cache.parent, panel.parent, cache / "geometry")

    check()
    out.mkdir(mode=0o700, exist_ok=True)
    with (out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (out / "done.json").exists(), "Scoring complete")
        index, clocks, ends, _ = src.panel_index(panel, cache)
        params = controls(folder)
        start = time.monotonic()
        roster = sorted(e5_panel.training(), key=lambda c: c not in PILOTS)
        files, receipts = {}, {}
        for k, case in enumerate(roster, 1):
            check()
            receipt = branch / (case.sid + ".json")
            while not receipt.exists():
                check()
                require(time.monotonic() - start < wait, "Waiting limit; missing " + case.sid)
                time.sleep(10)
            receipts[case.sid] = exports.digest(receipt)
            key = case.sid + ".npz"
            proof = out / (case.sid + ".json")
            if not proof.exists():
                require(not (out / key).exists(), "Uncommitted score; inspect")
                x, ids, grid, _ = observations(folder, cache, index, clocks, ends, case)
                row = measure(x, ids, grid, params)
                require(all(np.isfinite(v).all() for v in row.values()), "Nonfinite score")
                check()
                src.atomic(out, key, lambda f, rec=row: np.savez(f, **rec))
                src.write_json(
                    out,
                    proof.name,
                    {"input": receipts[case.sid], "score": exports.digest(out / key)},
                )
            files[key] = exports.digest(out / key)
            require(
                json.loads(proof.read_bytes())
                == {"input": receipts[case.sid], "score": files[key]},
                "Changed score or source",
            )
            print(time.strftime("%F %T %Z"), k, case.sid, "scored", flush=True)
        check()
        done = branch / "complete.json"
        require(json.loads(done.read_bytes())["receipts"] == receipts, "Incomplete source")
        src.write_json(
            out,
            "done.json",
            {
                "files": files,
                "inputs": exports.digest(done),
                "windows": WINDOWS,
                "rules": RULES,
                "gamma": params[0],
                "beta": params[1],
                "calibration": t.PINS["fit"],
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "cache", "folder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--wait", type=int, default=0)
    run(**vars(parser.parse_args()))
