"""Post-hoc E10 checks: direct projection, geometry, invalid-cell leverage and radial context."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from forecast import exports
from freerun import inputs, setup
from scipy.optimize import brentq

from e0 import moment9, physics
from e9.dataset import ROSTER
from e9.score import write

from . import channels as prior
from .surface import RADII, attribution, drift, geometry, modal
from .surface_panel import contrast, effects, guard, header, periods
from .transport import cases

SHELLS = np.arange(1, 35)
K = np.arange(1, 13)
BASIS = np.exp(-2j * np.pi * np.arange(24)[:, None] * K / 24) / 24
BANDS = {"G": slice(None), "low": slice(0, 2), "mid": slice(2, 5), "rest": slice(5, None)}


def area(kappa, delta, x):
    """Independent Miller d(volume)/dx from the poloidal map, integrated over 2π in φ."""
    axis = 0.8727315068
    a = brentq(lambda r: axis - 0.1 * r * r / axis + r - 1.0968432365089495, 0, 0.4)
    r = (a + x - 0.04)[:, None]
    t = np.linspace(-np.pi, np.pi, 1024, endpoint=False)
    u = t + np.arcsin(delta) * np.sin(t)
    R = axis - 0.1 * r**2 / axis + r * np.cos(u)
    dr = np.cos(u) - 0.2 * r / axis
    dt = -r * np.sin(u) * (1 + np.arcsin(delta) * np.cos(t))
    return 4 * np.pi**2 * (R * kappa * (dr * r * np.cos(t) - dt * np.sin(t))).mean(
        -1
    ), 1.2 + 1.4 * (r / a) ** 2


def outside(delta, z):
    limit = brentq(lambda t: t + np.arcsin(delta) * np.sin(t) - np.pi / 2, 0, np.pi)
    return np.maximum(0, np.minimum(z[1:], limit) - np.maximum(z[:-1], -limit)) / np.diff(z)


def project(run, g):
    return project_fields(run.case, run.fields[-200:, 1], run.fields[-200:, 8], g)


def project_fields(case, density, potential, g):
    """DFT density and potential, differentiate the coefficients, cancel J analytically."""
    y, z = g["y"], g["z"]
    ly = y[-1] - y[0]
    dz = z[1] - z[0]
    x = (g["x"][1:-2] + g["x"][2:-1]) / 2
    np.testing.assert_array_equal(x < 0.04, SHELLS < 12)
    for key in ("jacobgeo", "bmag", "b_i"):
        np.testing.assert_array_equal(np.ptp(g[key], axis=-2), 0)
    extent = 3 * ly * dz
    measure = extent * g["jacobgeo"][1:-1, 0, :].astype(float)
    exact, q = area(case.kappa, case.delta, x)
    area_error = np.max(abs(measure.sum(1) / exact - 1))
    if area_error > 0.05:
        raise ValueError(f"Check angular quadrature: {area_error}")

    def dft(field):
        a = field[:, 1:-1].astype(float).swapaxes(-1, -2)
        return a @ BASIS

    n = dft(density) / 1e20
    phi = dft(potential)
    n[..., :-1] *= 2
    # Same donor convention, evaluated on complex modes. x=12 and beyond never wrap.
    deriv = np.gradient(phi, dz, axis=2)
    phase = np.exp(3j * np.pi * q[:11] * K)
    phase[:, -1] = phase[:, -1].real
    deriv[:, :11, 0] = (phi[:, :11, 1] - phi[:, :11, -1] * phase) / (2 * dz)
    deriv[:, :11, -1] = (phi[:, :11, 0] * phase.conj() - phi[:, :11, -2]) / (2 * dz)
    angular = extent * g["b_i"][:, 1:-1, 0, :].astype(float) / g["bmag"][1:-1, 0, :]
    ky = 2 * np.pi * K / ly
    ky[-1] = 0
    symbol = np.sin(ky * (ly / 24)) / (ly / 24)
    cross = -(n.conj() * phi).imag
    parallel = (n.conj() * deriv).real * angular[1, ..., None]
    factor = -angular[2, ..., None]
    return {
        "potential": cross * symbol,
        "spectral": factor * cross * ky + parallel,
        "rate": factor * cross * symbol + parallel,
        "factor": factor,
        "error": area_error,
    }


def projected(values, indices):
    return {k: values[k][indices].mean(0) for k in ("rate", "potential", "spectral")} | {
        "factor": values["factor"]
    }


def comparison(a, b):
    n, p = a["factor"], b["factor"]
    u, v = a["potential"], b["potential"]
    total = a["rate"] - b["rate"]
    via_geom = (n - p) * (u + v) / 2
    via_fields = (n + p) * (u - v) / 2
    np.testing.assert_allclose(via_geom + via_fields, n * u - p * v, atol=1e-10)
    return {
        "delta": total,
        "geom": via_geom,
        "fields": via_fields,
        "parallel": total - (n * u - p * v),
        "spectral": a["spectral"] - b["spectral"],
    }


def participation(m, v):
    """Additive per-cell accounting only; no altered means or filtered time series."""
    n = m[:, 1] / 1e20
    dn = n - n.mean(-1, keepdims=True)
    dv = v - v.mean(-1, keepdims=True)

    def low(a):
        return 2 * ((a @ BASIS[:, :2]) @ (BASIS[:, :2].conj().T * 24)).real

    return {"G": dn * dv, "low": (low(dn) * dv + dn * low(dv)) / 2}


def leverage(data, invalid, weight):
    signed = data * weight[None, :, :, None] / (len(data) * 24)
    result = []
    for j, x in enumerate(RADII):
        vals = signed[:, j]
        flag = invalid[:, j]
        largest = np.abs(vals).argmax()
        loc = np.unravel_index(largest, vals.shape)
        result.append(
            {
                "x": x,
                "total": vals.sum(),
                "abs_sum": abs(vals).sum(),
                "bad_count": int(flag.sum()),
                "bad_signed": (flag * vals).sum(),
                "bad_abs": (flag * abs(vals)).sum(),
                "largest": vals[loc],
                "largest_flagged": int(flag[loc]),
                "largest_z": loc[1],
            }
        )
    return result


def defects(run, geo, root, idx):
    folder = root / "inputs" / run.case.prefix
    g = geometry(geo)
    m = np.take(run.fields[-200:][idx], RADII, axis=2).astype(float).swapaxes(-1, -2)
    bad = moment9.nonpositive(m)[:, [1, 3, 5]].any(1)
    v, gb = drift(m[:, 8], g)
    rows = []

    def record(name, values, flags):
        for r in leverage(values, flags, g["measure"]):
            rows.append({"run": run.case.sid, "term": name, **r})

    for name, value in participation(m, v).items():
        record(name, value, bad)
    worst = {}
    if run.case in exports.cohort("pilot"):
        raw = np.load(folder / "core/fields.npy", mmap_mode="r", allow_pickle=False)
        extended = np.load(folder / "extended/fields.npy", mmap_mode="r", allow_pickle=False)
        labels = json.loads((folder / "extended/index.json").read_bytes())["fields_component_units"]
        core = np.take(raw[-200:], RADII, axis=2)[idx].astype(float)
        # Re-evaluate the independent archive stencil and compare the unmodified fields.
        expected = physics.drift(
            core,
            geo["b_i"][:, RADII].astype(float),
            geo["bmag"][list(RADII)].astype(float),
            geo["jacobgeo"][list(RADII)].astype(float),
            np.diff(geo["y"])[0],
            np.diff(geo["z"])[0],
        )
        for species in ("elc", "ion"):
            for variable in ("Gamma", "thermal"):
                k = species + "_" + variable
                (col,) = [i for i, label in enumerate(labels) if label[0] == k]
                ref = np.take(extended[-200:, col], RADII, axis=1)[idx].astype(float)
                err = np.sqrt(np.sum((ref - expected[k]) ** 2) / np.sum(ref**2))
                if not np.isfinite(err) or err > 1e-4:
                    raise ValueError("Pilot archive mismatch " + k)
                worst[k] = float(err)
        core = core.swapaxes(-1, -2)
        invalid = (core[:, [1, 5, 7]] <= 0).any(1)
        energy = physics.EV * core[:, 1] * (core[:, 5] + 2 * core[:, 7]) / 2000
        record("Fi", energy * (v + core[:, 7] * gb), invalid)
        record("Fi_gradB", energy * core[:, 7] * gb, invalid)
        record("Fi_exb", energy * v, invalid)
    return rows, worst


def local_edges(panel, dest):
    index, clocks, ends = prior.verify(panel)
    rows = []
    for a, b in prior.pairs():
        guard(panel.parent, dest)
        items = [prior.read_case(c, index[c.sid], clocks[c]) for c in (a, b)]
        for win in ("common", "early", "late", "terminal"):
            ys, factors = [], []
            for item in items:
                sl = prior.windows(ends[a.group], len(item["ni"]))[win]
                lev, f = modal(item["ni"][sl] / 1e20, item["exb_x"][sl], item["weight"], audit=True)
                ys.append(lev)
                factors.append(f)
            for i, x in enumerate(prior.SITES):
                rows.append(
                    {
                        **header(a, b),
                        "x": x,
                        "window": win,
                        "panel": "original" if a in prior.ORIGINAL else "new",
                        **{k: v[i] for k, v in contrast(*ys).items()},
                        **effects(attribution(factors[0][i], factors[1][i]), modes=False),
                    }
                )
    write(dest / "local-radii.csv", rows)


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main(root, panel, dest):
    guard(root, dest)
    setup.frozen()
    receipts = inputs.prepare(root / "h1/receipts")
    index, clocks, _ = prior.verify(panel)
    baseline = {(r["nt"], r["window"], int(r["x"])): r for r in load_csv(dest / "surface.csv")}
    energy = {
        (r["run"], int(r["x"])): float(r["total"])
        for r in load_csv(dest / "energy.csv")
        if r["window"] == "overlap" and r["channel"] == "Fi"
    }
    spans = {}
    for a, b in prior.pairs():
        if a in ROSTER:
            slots = periods(*[{"time": clocks[c][1][-200:] * 1e6} for c in (a, b)])
            for j, c in enumerate((a, b)):
                spans[c] = {k: v[j] for k, v in slots.items()}
    defects_rows, profiles, halves = [], [], []
    folded = {}
    errors = {}
    for group in ("pilot", "validation"):
        for run, geo in cases(root, receipts, group):
            guard(root, dest)
            c = run.case
            if c not in spans or run.marker_sha256 != index[c.sid]["pin"]:
                raise ValueError("Changed support")
            out = project(run, geo)
            folded[c] = {k: projected(out, sl) for k, sl in spans[c].items()}
            rows, err = defects(run, geo, root, spans[c]["overlap"])
            err["miller_measure"] = float(out["error"])
            for key, val in err.items():
                errors[key] = max(errors.get(key, 0.0), val)
            for row in rows:
                x, k = row["x"], row["term"]
                if k in ("G", "low"):
                    expected = folded[c]["overlap"]["rate"][x - 1, :, BANDS[k]].sum()
                elif k == "Fi":
                    expected = energy[c.sid, x]
                else:
                    continue
                np.testing.assert_allclose(row["total"], expected, rtol=2e-8, atol=2e-7)
            defects_rows.extend(rows)
    for a, b in prior.pairs():
        if a not in folded:
            continue
        for win in spans[a]:
            nt, pt = folded[a][win], folded[b][win]
            diff = comparison(nt, pt)
            for x in SHELLS:
                row = {**header(a, b), "x": x, "window": win}
                for name, band in BANDS.items():
                    for key, values in [("nt", nt), ("pt", pt)]:
                        row[name + "_" + key] = values["rate"][x - 1, :, band].sum()
                    for key, v in diff.items():
                        row[name + "_" + key] = v[x - 1, :, band].sum()
                    if x in RADII:
                        old = baseline[a.sid, win, x]
                        goal = (
                            float(old[name])
                            if name != "rest"
                            else float(old["high"]) + float(old["ends"])
                        )
                        error = abs(row[name + "_delta"] - goal)
                        errors["independent_band_abs"] = max(
                            errors.get("independent_band_abs", 0.0), error
                        )
                        np.testing.assert_allclose(row[name + "_delta"], goal, rtol=3e-8, atol=2e-7)
                profiles.append(row)
                if x not in RADII:
                    continue
                z = np.linspace(-np.pi, np.pi, 17)
                for how in ("coordinate", "radius"):
                    result = {**header(a, b), "window": win, "x": x, "division": how}
                    for name, band in BANDS.items():
                        outer, inner = [], []
                        for c, values in ((a, nt), (b, pt)):
                            weights = outside(c.delta if how == "radius" else 0.0, z)
                            parts = values["rate"][x - 1, :, band].sum(-1)
                            outer.append(np.dot(parts, weights))
                            inner.append(np.dot(parts, 1 - weights))
                        result[name + "_out"] = outer[0] - outer[1]
                        result[name + "_in"] = inner[0] - inner[1]
                        np.testing.assert_allclose(
                            result[name + "_out"] + result[name + "_in"],
                            row[name + "_delta"],
                            atol=1e-10,
                        )
                    halves.append(result)
    write(dest / "radial.csv", profiles)
    write(dest / "halves.csv", halves)
    write(dest / "leverage.csv", defects_rows)
    local_edges(panel, dest)
    with (dest / "audit.json").open("x") as stream:
        json.dump(errors, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "panel", "dest"):
        cli.add_argument(k, type=Path)
    main(**vars(cli.parse_args()))
