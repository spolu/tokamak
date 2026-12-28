"""E10-SEP-B and shared diagnostics for C: verified branches on their exact clocks."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import exports

from e0 import moment9
from e0.physics import MASS
from e9.score import write

from . import sep_parity as parity
from . import sep_phase as phase
from . import sep_trace as trace
from .replica import axisymmetric
from .sep import LY, guard, lag_weight, smooth
from .surface import drift, geometry
from .surface_check import SHELLS

SCENARIOS = ("d0", "d1", "phase")
REGIONS = {"closed": slice(11), "open": slice(11, None), "x11": slice(10, 11), "x12": slice(11, 12)}
WINDOWS = {"origin": slice(1), "early": slice(1, 9), "late": slice(9, 17), "all": slice(1, 17)}
TOL = {"phi": 1e-6, "ni": 1e-6, "rate": 1e-4}


def load(folder, sid, branch, clock, pin):
    marker = folder / "complete.json"
    if exports.digest(marker) != pin:
        raise ValueError("Changed branch marker")
    receipt = json.loads(marker.read_bytes())
    key = ("nt-" if sid == phase.NT else "pt-") + branch
    if sid == phase.NT and branch in ("d0", "d1"):
        key = "high-" + branch
    if (
        branch not in (*SCENARIOS, "turn")
        or sid not in phase.SHAPES
        or (receipt["status"], receipt["frames"], receipt["count"], receipt["job"])
        != ("complete", 17, 37, key)
    ):
        raise ValueError("Unfinished or incorrect branch")
    expected = {
        "report.json",
        "runtime.json",
        branch + "/solver.log",
        *(f"{branch}/{i:02}.{ext}" for i in range(17) for ext in ("npz", "log")),
    }
    if set(receipt["files"]) != expected:
        raise ValueError("Unexpected branch inventory")
    for name in sorted(expected):
        info = receipt["files"][name]
        exports.verify_file(folder / name, {"sha256": info["sha256"], "bytes": info["size"]})
    report = json.loads((folder / "report.json").read_bytes())
    if (
        report["sid"] != sid
        or report["branch"] != branch
        or report["job"] != key
        or report["status"] != "complete"
        or len(report["records"]) != 17
    ):
        raise ValueError("Mislabeled trajectory")
    np.testing.assert_array_equal(report["times_s"], clock)
    frames = []
    for i, record in enumerate(report["records"]):
        with np.load(folder / branch / f"{i:02}.npz", allow_pickle=False) as rec:
            if (
                str(rec["sid"]) != sid
                or str(rec["branch"]) != branch
                or json.loads(str(rec["info"])) != record
                or record["lead"] != i
                or record["time_s"] != clock[i]
                or record["frame"] != phase.ORIGIN + i
            ):
                raise ValueError("Frame or clock mismatch")
            frames.append(rec["dg"])
    data = np.stack(frames)
    if data.shape != (17, 9, 36, 24, 16, 8) or not np.isfinite(data).all():
        raise ValueError("Bad branch payload")
    return data, report["records"]


def face_check(phi, geo, delta, branch):
    # Fit nothing: use signed deck values at radial edges, projected through the P1 trace.
    if branch not in (*SCENARIOS, "turn"):
        raise ValueError("Unknown connection")
    s = trace.deck_winding(1.8, delta, geo["x"][:13], geo["z"])[:, -1] / (2 * np.pi / 3)
    lower = trace.face(phi[:, :12, :, 0], -1)
    upper = trace.face(phi[:, :12, :, -1], 1)

    def residual(shifts):
        diff = trace.fluctuation(lower - trace.project(upper, shifts))

        def norm(y):
            return np.linalg.norm(y.reshape(len(y), -1), axis=1)

        return norm(diff) / norm(trace.fluctuation(lower))

    a, b = residual(s), residual(s + 0.5)
    if branch == "turn":
        actual, alternative = residual(2 * s), np.minimum(a, b)
    else:
        actual, alternative = (b, a) if branch == "phase" else (a, b)
    if not np.all((actual < 1e-6) & (alternative > actual)):
        raise ValueError("Inspect boundary mismatch before scoring")
    return actual, alternative


def inventory(dg, geo):
    # Diagnostic quadrature with E0 cell-mean geometry. M1 at the two open ends
    # is a parallel streaming proxy, not the numerical sheath flux.
    state = dg[..., 0] / np.sqrt(8)
    dx, dy, dz = (np.diff(geo[k])[0] for k in "xyz")
    jac = geo["jacobgeo"].astype(float)
    measure = 3 * dx * dy * dz * jac
    out = {}
    for j, key in enumerate(("elc", "ion")):
        out[key + "_particles"] = (state[:, j] * measure).sum((1, 2, 3))
        kinetic = 0.5 * MASS[key] * (state[:, 4 + j] + state[:, 6 + j])
        out[key + "_kinetic_J"] = (kinetic * measure).sum((1, 2, 3))
        for k, sign, end in ((0, -1, "lower"), (-1, 1, "upper")):
            flux = trace.face(dg[:, 2 + j, 12:, :, k], sign)[..., 0]
            projected = jac[12:, :, k] * geo["B3"][12:, :, k] / geo["bmag"][12:, :, k]
            out[key + "_" + end + "_parallel"] = sign * 3 * dx * dy * (flux * projected).sum((1, 2))
    bad = moment9.nonpositive(state).sum((2, 3, 4))
    for i, name in enumerate(("ne", "ni", "Te_par", "Ti_par", "Te_perp", "Ti_perp")):
        out["bad_" + name] = bad[:, i]
    return out


def reduce_case(dg, geo, sid, branch):
    delta = phase.SHAPES[sid]
    actual, other = face_check(dg[:, 8], geo, delta, branch)
    health = {"face": actual, "opposite_face": other, **inventory(dg, geo)}
    avg = axisymmetric(geo)[0]
    g = geometry(avg, SHELLS)
    # Only the closed z-end derivative knows about a branch. No shift is
    # applied to the interior fields or coherence statistic.
    st = g if branch != "phase" else {**g, "q": g["q"] + 1 / 3}
    n, phi = np.take(dg[..., 0], [1, 8], axis=1)[:, :, 1:-1].transpose(1, 0, 2, 4, 3) / np.sqrt(8)
    n /= 1e20

    def modes(a):
        return np.fft.rfft(a, norm="forward")[..., 1:]

    velocity = drift(phi, st, mode="turn" if branch == "turn" else "deck")[0]
    den, voltage, speed = map(modes, (n, phi, velocity))
    rate = (den.conj() * speed).real * g["measure"][..., None]
    rate[..., :-1] *= 2
    flux = ((n - n.mean(-1, keepdims=True)) * velocity).mean(-1) * g["measure"]
    np.testing.assert_allclose(rate.sum(-1), flux, atol=1e-9, rtol=1e-10)
    length = (
        LY
        * g["j"][..., 0]
        * np.sqrt(geo["gij"][0, 1:-1].mean(1, dtype=float))
        / abs(g["bz"][..., 0])
    )
    direct = {
        "G": flux,
        "low": rate[..., :2].sum(-1),
        "mid": rate[..., 2:5].sum(-1),
        "lag": (rate * lag_weight(length)).sum(-1),
        "smooth": (rate * smooth(length, 80)).sum(-1),
    }
    direct["D"] = direct["low"] - direct["mid"]
    scores, profiles = {}, {}
    for key, sl in WINDOWS.items():
        for metric, arr in (("phi", voltage), ("ni", den), ("rate", rate)):
            sub = arr[sl, :, 2:14, 2:5]
            value = sub.mean(0).sum(-2) if metric == "rate" else parity.fraction(sub)
            for region, span in parity.SECTIONS.items():
                k3, k4, k5, _ = parity.diagnostic(value, span)
                odd = (k3 + k5) / 2
                scores[key, metric, region] = {
                    "k3": k3,
                    "k4": k4,
                    "k5": k5,
                    "odd": odd,
                    "U": odd - k4,
                }
        for part, z in (("shell", slice(None)), ("interior", slice(2, 14))):
            for label, series in direct.items():
                profiles[key, part, label] = series[sl, :, z].sum(-1).mean(0)
    return scores, profiles, health


def odd_change(a, r, b, tol):
    center = (a + r) / 2
    return {
        "d0": a,
        "d1": r,
        "control": center,
        "phase": b,
        "repeat_gap": abs(a - r),
        "change": b - center,
        "decline": int(center - b > abs(a - r) + tol),
        "reversed": int(center > 0 > b),
    }


def contrasts(arms):
    # The four combinations reuse controls and are not independent replicates.
    diffs = [arms["nt", i] - arms["pt", j] for i in SCENARIOS[:2] for j in SCENARIOS[:2]]
    changed = arms["nt", "phase"] - arms["pt", "phase"]
    if any(v.shape != (34,) or not np.isfinite(v).all() for v in [*diffs, changed]):
        raise ValueError("Invalid profile support")
    for region, sl in REGIONS.items():
        controls = np.array([v[sl].mean() for v in diffs])
        y = changed[sl].mean()
        yield {
            "region": region,
            "A_min": controls.min(),
            "A_mean": controls.mean(),
            "A_max": controls.max(),
            "B": y,
            "change": y - controls.mean(),
            "outside": int(y < controls.min() or y > controls.max()),
            "A_positive": int((controls > 0).sum()),
            "A_negative": int((controls < 0).sum()),
        }


def main(root, receipts, dest):
    guard(receipts / "panel.json", root, dest)
    if Path("results/E10/sep/phase/HOLD").exists() or (root / "STOP").exists():
        raise RuntimeError("Hold")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    records, parities, steps, radial, shaping = [], [], [], [], []
    origins = json.loads((root / "origins.json").read_bytes())
    evidence = json.loads((root / "verified.json").read_bytes())
    all_profiles = {}
    for side, sid in [("nt", phase.NT), ("pt", phase.PT)]:
        (case,) = [c for c in exports.cohort("validation") if c.sid == sid]
        f = receipts / case.prefix / exports.MARKER
        if exports.digest(f) != origins[sid]["marker"]:
            raise ValueError("Changed E0 receipt")
        obj = json.loads(f.read_bytes())["objects"]["core/geometry.npz"]
        path = f.parent / "core/geometry.npz"
        exports.verify_file(path, obj)
        with np.load(path, allow_pickle=False) as data:
            geo = dict(data)
        clocks = phase.clocks(sid, origins[sid])
        by_branch = {}
        for branch in SCENARIOS:
            guard(receipts / "panel.json", root, dest)
            key = side + "-" + branch
            ref = evidence[key]
            dg, history = load(Path(ref["folder"]), sid, branch, clocks, ref["pin"])
            scores, profiles, health = reduce_case(dg, geo, sid, branch)
            by_branch[branch] = scores
            all_profiles[side, branch] = profiles
            for i, r in enumerate(history):
                steps.append(
                    {
                        "arm": key,
                        "lead": i,
                        "time_s": r["time_s"],
                        "steps": r["steps"],
                        "rhs": r["rhs"],
                        "caps": r["limited"],
                        "wall_s": r["wall_s"],
                        **{k: v[i] for k, v in health.items()},
                    }
                )
            for (window, metric, region), terms in scores.items():
                records.append(
                    {"arm": key, "window": window, "metric": metric, "region": region, **terms}
                )
            for (window, part, metric), values in profiles.items():
                radial.extend(
                    {
                        "arm": key,
                        "window": window,
                        "support": part,
                        "metric": metric,
                        "x": j,
                        "rate": value,
                    }
                    for j, value in enumerate(values, 1)
                )
        for obs in by_branch["d0"]:
            window, metric, region = obs
            for term in by_branch["d0"][obs]:
                change = odd_change(*(by_branch[a][obs][term] for a in SCENARIOS), TOL[metric])
                parities.append(
                    {
                        "side": side,
                        "window": window,
                        "metric": metric,
                        "region": region,
                        "term": term,
                        **change,
                    }
                )
    for window, part, label in all_profiles["nt", "d0"]:
        samples = {k: v[window, part, label] for k, v in all_profiles.items()}
        for values in contrasts(samples):
            shaping.append({"window": window, "support": part, "metric": label, **values})
    for name, rows in [
        ("records", records),
        ("contrasts", parities),
        ("radial", radial),
        ("shaping", shaping),
        ("checks", steps),
    ]:
        write(dest / (name + ".csv"), rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "receipts", "dest"):
        cli.add_argument(name, type=Path)
    main(**vars(cli.parse_args()))
