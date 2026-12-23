"""Independent archived-field audit, drift split and post-hoc check across the two central z cells."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from freerun import inputs, radial, setup

from e0 import moment9
from e9.score import write

from .align_age import match
from .align_check import repeated
from .channels import CASES, LOCATIONS, SITES, UNIT, check, pairs, read_case, verify, windows
from .transport import cases


def by_drift(n, temp, v, drift, w):
    """Split particle and thermal flux using *identical* velocities; n in 10^20 m^-3."""

    def terms(density):
        x, y = np.sum(density * w, axis=2), np.sum(v * w, axis=2)
        adv = (x * y).mean(0)
        exb = (density * v * w).sum(2).mean(0)
        gb = (density * drift * w).sum(2).mean(0)
        return {"turbulent": exb - adv, "flow": adv, "gradB": gb, "exb": exb, "full": exb + gb}

    return {
        f"{label}_{k}": value
        for label, field in [("N", n), ("F", UNIT * n * temp)]
        for k, value in terms(field).items()
    }


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def audit(panel, dest):
    check(panel.parent, dest)
    index, clocks, ends = verify(panel)
    results = {(r["run"], r["window"], r["site"]): r for r in table(dest / "runs.csv")}
    profiles = {(r["run"], r["window"]): r for r in table(dest / "profiles.csv")}
    prior = {
        r["positive"]: r
        for r in table(Path(__file__).resolve().parents[1] / "results/E10/alignment/bands.csv")
        if r["period"] == "full"
    }
    selected = {c for pair in pairs() for c in pair}
    rows = []
    worst = {}
    for c in CASES:
        if c not in selected:
            continue
        check(panel.parent, dest)
        item = read_case(c, index[c.sid], clocks[c])
        q = windows(ends[c.group], len(item["exb_x"]))
        pieces = {}
        for period, sl in q.items():
            v, w = item["exb_x"][sl], item["weight"]
            for s, sign in [("i", 1), ("e", -1)]:
                n = item["n" + s][sl] / 1e20
                temp = item["T" + s][sl]
                gamma = item["Gamma" + s][sl] / 1e20
                thermal = item["thermal" + s][sl] / 1e3
                if period == "common":
                    terms = by_drift(n, temp, v, sign * item["Tperp" + s][sl] * item["grad_b_x"], w)
                    pieces.update({k + s: z for k, z in terms.items()})
                    if s == "i":
                        low = repeated(n[:, 1] * 1e20, v[:, 1], w[1])
                        profile = profiles[c.sid, period]
                        np.testing.assert_allclose(
                            [low["low_G"].mean(), low["low_rho"].mean()],
                            [float(profile[k]) for k in ("G_low", "rho_low")],
                            rtol=1e-8,
                            atol=1e-8,
                        )
                for i, site in enumerate(LOCATIONS):
                    r = results[c.sid, period, site]
                    weights = np.tile(w[i], len(n))
                    nt, velocity, gt, tt, ft = [
                        a[:, i].ravel() for a in (n, v, gamma, temp, thermal)
                    ]
                    cv = np.cov([nt, velocity, gt, tt], aweights=weights, ddof=0)
                    archive = {
                        "Gamma": np.average(gt, weights=weights),
                        "F": np.average(ft, weights=weights),
                        "Q": UNIT * cv[2, 3],
                        "joint_G": cv[0, 1],
                    }
                    for key, value in archive.items():
                        error = abs(value - float(r[key + s]))
                        worst[key + s] = max(worst.get(key + s, 0.0), float(error))
                        # Stored field and reconstructed drift differ at export roundoff scale.
                        if not np.isfinite(error) or error > (
                            0.01 if key in ("F", "Q") else 0.0001
                        ):
                            raise ValueError(f"Archived {key} mismatch")
                    if period == "common":
                        pieces.setdefault("stored_Gamma" + s, np.zeros(3))[i] = archive["Gamma"]
                        pieces.setdefault("stored_F" + s, np.zeros(3))[i] = archive["F"]
                        pieces.setdefault("stored_Q" + s, np.zeros(3))[i] = archive["Q"]
                        for k, ref in [
                            ("N_full", "Gamma"),
                            ("F_full", "F"),
                            ("N_turbulent", "G"),
                            ("N_gradB", "gradB"),
                        ]:
                            np.testing.assert_allclose(
                                pieces[k + s][i], float(r[ref + s]), atol=2e-8, rtol=1e-8
                            )
        for i, site in enumerate(LOCATIONS):
            rows.append({"run": c.sid, "site": site, **{k: v[i] for k, v in pieces.items()}})
    for nt, pt in pairs():
        if pt.sid not in prior:
            continue
        row = prior[pt.sid]
        if nt.sid != row["negative"]:
            raise ValueError("Changed original pair")
        for source, label in [("G_low", "low_G"), ("rho_low", "low_rho"), ("rho_snapshot", "rho")]:
            diff = float(profiles[pt.sid, "terminal"][source]) - float(
                profiles[nt.sid, "terminal"][source]
            )
            np.testing.assert_allclose(diff, float(row[label]), atol=2e-7)
    write(dest / "drifts.csv", rows)
    with (dest / "audit.json").open("x") as f:
        json.dump(
            {
                "windows_checked": len(results),
                "original_pairs": len(prior),
                "worst_absolute_difference": worst,
            },
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


def cut(fields, geo, k):
    """Apply exactly the same centered z and one-sided endpoint y stencil at k=7 and 8."""

    def at(a, i=k):
        return np.take(a[..., i], SITES, axis=-2).astype(float)

    j, b = at(geo["jacobgeo"]), at(geo["bmag"])
    _, by, bz = at(geo["b_i"])

    def cross(a):
        dz = (at(a, k + 1) - at(a, k - 1)) / (geo["z"][k + 1] - geo["z"][k - 1])
        dy = np.gradient(at(a), geo["y"][1] - geo["y"][0], axis=-1)
        return (by * dz - bz * dy) / (j * b)

    v, gb = cross(fields[:, 8]), cross(geo["bmag"]) / b
    w = j.copy()
    w[:, [0, -1]] *= 0.5
    w /= w.sum(-1, keepdims=True)
    return radial.Plane(at(fields), v, gb, w)


def rings(root, dest):
    check(root, dest)
    setup.frozen()
    panel = inputs.prepare(root / "h1/receipts")
    results = {
        (r["run"], r["site"]): r for r in table(dest / "runs.csv") if r["window"] == "terminal"
    }
    cached = {}
    for group in ("pilot", "validation"):
        for run, geo in cases(root, panel, group):
            check(root, dest)
            fields = run.fields[-200:]
            np.testing.assert_allclose(geo["z"][7:10], [-np.pi / 8, 0, np.pi / 8], atol=1e-10)
            sides = [cut(fields, geo, k) for k in (7, 8)]
            ref = radial.midplane(fields, geo, SITES)
            for k in ("exb", "grad_b", "weight"):
                np.testing.assert_allclose(getattr(sides[1], k), getattr(ref, k), atol=1e-10)
            np.testing.assert_allclose(sides[0].grad_b, -sides[1].grad_b, atol=1e-6)
            cached[run.case] = (run.time_s[-200:] * 1e6, sides)
    rows = []
    for nt, pt in pairs():
        if nt not in cached:
            continue
        common = match(np.stack([cached[c][0] for c in (nt, pt)]))
        for kind, both in [("terminal", [np.arange(200)] * 2), ("overlap", common)]:
            for c, ix in zip((nt, pt), both, strict=True):
                for z, plane in zip((7, 8), cached[c][1], strict=True):
                    d = moment9.diagnostics(plane.fields[ix], plane.exb[ix], plane.grad_b)
                    out = {}
                    for s, sign in [("i", 1), ("e", -1)]:
                        terms = by_drift(
                            d["n" + s] / 1e20,
                            d["T" + s],
                            plane.exb[ix],
                            sign * d["Tperp" + s] * plane.grad_b,
                            plane.weight,
                        )
                        out.update({k + s: v for k, v in terms.items()})
                    for j, site in enumerate(LOCATIONS):
                        if kind == "terminal" and z == 8:
                            ref = results[c.sid, site]
                            for key, source in [
                                ("N_fulli", "m9_Gammai"),
                                ("F_fulli", "m9_Fi"),
                                ("F_fulle", "m9_Fe"),
                                ("N_turbulenti", "Gi"),
                            ]:
                                np.testing.assert_allclose(
                                    out[key][j], float(ref[source]), atol=1e-8, rtol=1e-8
                                )
                        rows.append(
                            {
                                "run": c.sid,
                                "site": site,
                                "window": kind,
                                "frames": len(ix),
                                "z": z,
                                **{k: v[j] for k, v in out.items()},
                            }
                        )
    if len(rows) != 24 * 2 * 2 * 3:
        raise ValueError("Missing paired fields")
    write(dest / "mirror.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    audit(args.panel, args.dest)
    rings(args.root, args.dest)
