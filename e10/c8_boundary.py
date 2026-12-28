"""E10-C8-B: apply frozen pressure rules to the completed E10-SEP-B trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import exports
from freerun.continuation import check_initial

from . import c8_dispersion as theory
from . import c8_drift as d
from . import c8_drift_fit as fit
from . import c8_identify as identify
from . import c8_phase as ph
from . import c8_scan as r
from . import c8_scan_check as check
from . import c8_scan_inputs as src
from . import sep_phase as phase
from . import sep_readout as sep
from .c8 import require
from .c8_head_report import dump

ORIGIN = "d000cb8ccc22ab1f8e0a5266e0145b224cdb537bda8ee19e334e4b4f089f4396"
VERIFIED = "8a6aea837ae64051902b545184a2535a23f3f30c81f7cfe49ed7f72cf740ce73"
STATES = {
    "nt": "e643f5d4bd82b427f6f8a7079c12a371d00b80832328dff9eabc3a09cfca9db4",
    "pt": "52de8607928b25e2b6b51e22b9902494d136bef32ec6eea53167985d2d502c38",
}
SIGNS = {"nt": phase.NT, "pt": phase.PT}
WINDOWS = {"late": slice(8, 16), "early": slice(8), "all": slice(None)}
SUPPORT = {"full": slice(None), "interior": slice(1, 7)}
CLOCKS = ("nominal", "actual")
RULES = (*r.BASE, "a0.2")
IX = [r.RULES.index(k) for k in RULES]


def guard(root, out, *other):
    p = exports.SPLIT.parent
    src.guard(
        root,
        out,
        root / "sepphase",
        root / "twinlive",
        root / "twinlast",
        p / "results/E10/sep",
        p / "results/E10/sep/phase",
        p / "results/E10/c8/boundary",
        p / "results/E10/c8/x0",
        *other,
    )


def pinned(path, sha):
    require(
        path.is_file() and not path.is_symlink() and exports.digest(path) == sha,
        "Changed source: " + path.name,
    )
    return json.loads(path.read_bytes())


def materials(root, side):
    base, sid = root / "sepphase", SIGNS[side]
    origin = pinned(base / "origins.json", ORIGIN)[sid]
    state = pinned(base / side / "state.json", STATES[side])
    clock = phase.clocks(sid, origin)
    (case,) = [c for c in exports.cohort("validation") if c.sid == sid]
    path = root / "h1/receipts" / case.prefix
    marker = pinned(path / exports.MARKER, origin["marker"])
    grid, geo = r.geometry(path / "core/geometry.npz", marker["objects"]["core/geometry.npz"])
    arc = base / side / "archive.npz"
    require(
        exports.digest(arc) == state["archive_sha"] and state["sid"] == sid,
        "Changed native archive",
    )
    with np.load(arc) as f:
        np.testing.assert_array_equal(f["time_s"], clock)
        origin_data = f["dg"][0]
    return state, clock, grid, geo, origin_data


def branches(root, out):
    evidence = pinned(root / "sepphase/verified.json", VERIFIED)
    require(
        set(evidence) == {s + "-" + a for s in SIGNS for a in sep.SCENARIOS}, "Missing branches"
    )
    for side, sid in SIGNS.items():
        _, clock, grid, geo, archived = materials(root, side)
        for branch in sep.SCENARIOS:
            arm = side + "-" + branch
            entry = evidence[arm]
            source = Path(entry["folder"])
            guard(root, out, source, source.parent, source / branch)
            dg, _ = sep.load(source, sid, branch, clock, entry["pin"])
            actual, opposite = sep.face_check(dg[:, 8], geo, phase.SHAPES[sid], branch)
            x = dg[..., 0] / np.sqrt(8)
            error = check_initial(x[0], archived[..., 0] / np.sqrt(8))
            yield (
                arm,
                clock,
                grid,
                geo,
                x,
                {
                    "arm": arm,
                    "moment_origin": max(error[:8]),
                    "phi_origin": error[8],
                    "face_max": actual.max(),
                    "opposite_min": opposite.min(),
                    "dt_min_us": 1e6 * np.diff(clock).min(),
                    "dt_max_us": 1e6 * np.diff(clock).max(),
                    **{
                        f"nonpositive_{label}": int((x[:, k] <= 0).sum())
                        for k, label in zip((0, 1, 6, 7), ("ne", "ni", "pe", "pi"), strict=True)
                    },
                    "min_mean_density": x[:, :2].mean(3).min(),
                    "bad_mean_pressure": int((x[:, 6:8].mean(3) <= 0).sum()),
                },
            )


def products(z, steps):
    c = theory.cross(z[:-1], z[1:])
    v = steps[:, [1, 4, 5]]
    a, b = np.triu_indices(16, 1)
    changes = identify.contrast(c, a, b)
    return theory.mode_errors(changes[:, None], (v[b] - v[a])[..., None])[:, 0]


def reference(z, steps):
    """Independent angle differences on positive modes of analytic density."""
    # The direct synthesis uses Fourier-series coefficients; scores use a unitary DFT.
    freq = np.sqrt(24) * z[..., :5]
    angle = np.angle(freq[1:]) - np.angle(freq[:-1])
    weight = abs(freq[1:]) * abs(freq[:-1])
    levels = weight[:, None] * (1 - np.cos(angle[:, None] + steps[..., None] * fit.WAVE))
    i, j = np.triu_indices(len(angle), 1)
    v = steps[:, [1, 4, 5]]
    contrasts = np.sqrt(weight[i] * weight[j])[:, None] * (
        1 - np.cos((angle[j] - angle[i])[:, None] + (v[j] - v[i])[..., None] * fit.WAVE)
    )
    return levels, contrasts


def analyze(x, grid, geo, clock, params):
    profiles = np.stack([d.profiles(f, grid)[0] for f in x[:-1]])
    z = np.stack([d.density24(d.native_density(f)) for f in x])
    speed = r.steps(profiles, params)
    v, direct = check.direct(x[:, src.COLS], geo)
    err = np.max(abs(v[:-1] - profiles))
    require(err < 1e-10, "Velocity mismatch")
    metrics, residuals = {}, []
    for timing, scale in zip(CLOCKS, (np.ones(16), np.diff(clock) / 2e-6), strict=True):
        moves = speed * scale[:, None, None, None]
        modal = theory.mode_errors(theory.cross(z[:-1], z[1:])[:, None], moves[..., None])[:, 0]
        changes = products(z, moves)
        independent = np.moveaxis(r.steps(v[:-1], params) * scale[:, None, None, None], 1, 0)
        levels, differences = reference(direct, np.moveaxis(independent, 0, 1))
        residuals.extend(check.compare(changes.sum((0, 2, 3)), differences.sum((0, 2, 3))))
        for area, zs in SUPPORT.items():
            spatial, _ = r.errors(z[:-1, ..., zs], z[1:, ..., zs], moves[..., zs])
            for name, sl in WINDOWS.items():
                loss = spatial[sl].sum(0)
                truth = check.spatial(
                    direct[:-1][sl, :, zs], direct[1:][sl, :, zs], independent[:, sl, :, zs]
                )
                residuals.extend(check.compare(loss, truth))
                for region, xs in ph.REGIONS.items():
                    mode = modal[sl, :, xs, zs].sum((0, 2, 3))
                    residuals.extend(check.compare(mode, levels[sl, :, xs, zs].sum((0, 2, 3))))
                    metrics[timing, area, name, region] = (
                        loss[:, xs].sum(1),
                        mode,
                        changes[:, :, xs, zs].sum((0, 2, 3, 4)),
                    )
    require(max(residuals) < 1e-9, "Independent phase check failed")
    return metrics, {"profile_error": err, "sums": len(residuals), "max_relative": max(residuals)}


def gain(a, b):
    require(b > 0, "Empty loss denominator")
    return 1 - a / b


def contrasts(a0, a1, b):
    shift = b - 0.5 * (a0 + a1)
    gap = abs(a0 - a1)
    return {
        "A0": a0,
        "A1": a1,
        "B": b,
        "shift": shift,
        "repeat_gap": gap,
        "beyond": int(abs(shift) > gap + 1e-6),
    }


def tables(results):
    scores, changes, comparisons, sweep = [], [], [], []
    for side in SIGNS:
        for key in results[side + "-d0"]:
            timing, area, window, region = key
            label = {"side": side, "clock": timing, "z": area, "window": window, "region": region}
            data = []
            for branch in sep.SCENARIOS:
                x, modes, delta = results[side + "-" + branch][key]
                support = {**label, "arm": branch}
                values = {"spatial": gain(x[4], x[1]), "legacy": gain(x[4], x[2])}
                for k, err in enumerate([x, *modes.T]):
                    name = f"k{k}" if k else "spatial"
                    row = {
                        **support,
                        "metric": name,
                        **{r.RULES[j]: gain(err[j], err[0]) for j in IX},
                        "half_vs_E": gain(err[4], err[1]),
                        "half_vs_legacy": gain(err[4], err[2]),
                        "half_vs_map": gain(err[4], err[6]),
                    }
                    scores.append(row)
                    values[name] = row["half_vs_E"]
                values["odd_minus_4"] = (values["k3"] + values["k5"]) / 2 - values["k4"]
                data.append(values)
                if window == "all":
                    for sample, loss in (("levels", modes[[1, 4, 5]].sum(-1)), ("changes", delta)):
                        changes.append(
                            {
                                **support,
                                "sample": sample,
                                "half_vs_E": gain(loss[1], loss[0]),
                                "ion_vs_E": gain(loss[2], loss[0]),
                                "half_vs_ion": gain(loss[1], loss[2]),
                            }
                        )
                if timing == "nominal" and area == "full":
                    for a, j in zip(r.ALPHAS, r.SWEEP, strict=True):
                        sweep.append({**support, "alpha": a, "skill": gain(x[j], x[0])})
            for k in data[0]:
                comparisons.append({**label, "measure": k, **contrasts(*(m[k] for m in data))})
    return {"scores": scores, "changes": changes, "contrasts": comparisons, "sweep": sweep}


def run(root, folder, out):
    guard(root, folder, out)
    params = r.controls(folder)
    results, audit = {}, []
    for key, clock, grid, geo, x, support in branches(root, folder):
        results[key], stats = analyze(x, grid, geo, clock, params)
        audit.append({**support, **stats})
        print(key, "verified", flush=True)
    require(len(audit) == 6, "Incomplete panel")
    rows = tables(results)
    primary = [
        a
        for a in rows["scores"]
        if (a["clock"], a["z"], a["window"], a["region"], a["metric"])
        == ("nominal", "full", "late", "closed", "spatial")
    ]
    require(len(primary) == 6, "Incomplete test")
    guard(root, folder, out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, panel in {**rows, "audit": audit}.items():
        dump(out, name, panel)
    src.write_json(
        out,
        "summary.json",
        {
            "transfer": all(min(a["half_vs_E"], a["half_vs_legacy"]) > 0 for a in primary),
            "trajectories": 6,
            "intervals": 96,
            "observations": 102,
            "independent_sums": sum(a["sums"] for a in audit),
            "max_relative": float(max(a["max_relative"] for a in audit)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
