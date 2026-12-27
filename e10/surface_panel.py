"""Offline E10 panel: 116 matched local contrasts, 12 with full poloidal coverage."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from freerun import inputs, setup

from e0 import moment9, physics, reference
from e9.dataset import ROSTER
from e9.score import write

from . import channels as prior
from .align_age import match
from .surface import CHECKS, FACTOR, RADII, attribution, channels, drift, geometry, integrate, modal
from .transport import cases

ROOT = Path(__file__).resolve().parents[1]
LAST = ROOT / "results/E10/channels"


def guard(root, dest):
    prior.check(root, dest)
    if (ROOT / "results/E10/surface/HOLD").exists():
        raise RuntimeError("Hold")


def table(name):
    with (LAST / name).open() as f:
        return list(csv.DictReader(f))


def header(a, b):
    return {"nt": a.sid, "pt": b.sid, "kappa": a.kappa, "abs_delta": -a.delta, "MW": a.power}


def contrast(left, right):
    return {
        k + suffix: v
        for k, x in left.items()
        for suffix, v in [("_nt", x), ("_pt", right[k]), ("", x - right[k])]
    }


def effects(parts, *, modes=True):
    row = {}
    for tag, q in zip(("", "order_"), parts, strict=True):
        by_mode = q.reshape(-1, 2, len(FACTOR)).sum(0)
        row.update(zip([tag + k for k in FACTOR], by_mode.sum(0), strict=True))
        if modes and not tag:
            for i, arr in enumerate(by_mode, 1):
                row.update(zip([f"k{i}_{k}" for k in FACTOR], arr, strict=True))
    return row


def local(panel, dest):
    index, clocks, ends = prior.verify(panel)
    profiles = {(r["run"], r["window"]): r for r in table("profiles.csv")}
    runs = {(r["run"], r["window"]): r for r in table("runs.csv") if r["site"] == "sep"}
    rows = []
    for a, b in prior.pairs():
        guard(panel.parent, dest)
        items = [prior.read_case(c, index[c.sid], clocks[c]) for c in (a, b)]
        windows = prior.windows(ends[a.group], len(clocks[a][0]))
        for period in ("common", "early", "late", "uniform"):
            sl = windows["common" if period == "uniform" else period]
            results = []
            for c, item in zip((a, b), items, strict=True):
                n = item["ni"][sl, 1] / 1e20
                v = item["exb_x"][sl, 1]
                w = item["weight"][1] if period != "uniform" else None
                lev, f = modal(n, v, w, audit=True)
                if w is not None:
                    np.testing.assert_allclose(
                        [lev["G"], lev["low"]],
                        [float(runs[c.sid, period]["Gi"]), float(profiles[c.sid, period]["G_low"])],
                        rtol=1e-8,
                        atol=1e-8,
                    )
                results.append((lev, f))
            (nt, u), (pt, v) = results
            row = {
                **header(a, b),
                "panel": "original" if a in prior.ORIGINAL else "new",
                "window": period,
                **contrast(nt, pt),
                **effects(attribution(u, v)),
            }
            for suffix, data in [("nt", u), ("pt", v)]:
                for i, values in enumerate(data, 1):
                    row.update(
                        {f"k{i}_{k}_{suffix}": x for k, x in zip(FACTOR[:4], values, strict=True)}
                    )
            rows.append(row)
    write(dest / "local.csv", rows)


def load(root, panel, dest):
    """Use only the last 200 authenticated frames, even on the pilots."""
    setup.frozen()
    receipts = inputs.prepare(root / "h1/receipts")
    idx, clocks, _ = prior.verify(panel)
    records = {}
    for group in ("pilot", "validation"):
        for run, geo in cases(root, receipts, group):
            guard(root, dest)
            c = run.case
            if c not in ROSTER or c in records or run.marker_sha256 != idx[c.sid]["pin"]:
                raise ValueError("Wrong poloidal input")
            for values, clock in zip((run.frame, run.time_s, run.revision), clocks[c], strict=True):
                np.testing.assert_array_equal(values[-200:], clock[-200:])
            # Keep full precision for arithmetic but not full histories in memory.
            fields = np.take(run.fields[-200:], RADII, axis=2).astype(float)
            bad = moment9.nonpositive(fields)
            core = None
            if group == "pilot":
                path = root / "inputs" / c.prefix / "core"
                # data.load already verified both source files against the pinned marker.
                if tuple(json.loads((path / "index.json").read_bytes())["fields"]) != physics.CORE:
                    raise ValueError("Unexpected primitive order")
                raw = np.load(path / "fields.npy", mmap_mode="r", allow_pickle=False)
                core = np.take(raw[-200:], RADII, axis=2).astype(float).swapaxes(-1, -2)
            records[c] = {
                "m": fields.swapaxes(-1, -2),
                "bad": bad,
                "core": core,
                "g": geometry(geo),
                "time": run.time_s[-200:] * 1e6,
            }
    if set(records) != set(ROSTER):
        raise ValueError("Incomplete poloidal panel")
    return records


def periods(left, right):
    both = match(np.stack([left["time"], right["time"]]))
    split = len(both[0]) // 2
    return {
        "overlap": both,
        "early": [q[:split] for q in both],
        "late": [q[split:] for q in both],
        "terminal": [np.arange(200), np.arange(200)],
    }


def potential(phi, g, v_factors):
    # Velocity amplitude for the isolated binormal derivative, V=multiplier * Phi.
    coef = np.fft.rfft(phi, norm="forward")[..., 1:3]
    amp = np.sqrt(2 * np.mean(abs(coef) ** 2, axis=0))
    scale = (
        abs(g["bz"] / (g["j"] * g["b"])) * np.sin(2 * np.pi * np.array([1.0, 2.0]) / 24) / g["dy"]
    )
    np.testing.assert_allclose(amp * scale, v_factors[..., 1], rtol=2e-11, atol=1e-11)
    return amp, scale


def sample(rec, ix, mode):
    m, g = rec["m"][ix], rec["g"]
    phi = m[:, 8]
    v, gb = drift(phi, g, mode)
    n = m[:, 1] / 1e20
    levels, factors = modal(n, v, audit=mode == "deck")
    out = {"levels": levels, "factors": factors, "measure": g["measure"]}
    if mode == "y_only":
        out["potential"] = potential(phi, g, factors)
    if mode == "archive":
        w = np.ones(24)
        w[[0, -1]] = 0.5
        out["legacy"] = modal(n[:, :, 8], v[:, :, 8], w / w.sum(), audit=True)[0]
    if mode == "deck":
        core = None if rec["core"] is None else rec["core"][ix]
        ch = channels(m, v, gb, core)
        np.testing.assert_allclose(ch["Ni"]["turb"], levels["G"], atol=1e-11)
        out["flux"] = ch
        out["bad"] = rec["bad"][ix].sum((0, 3))
        if core is not None:
            out["native_bad"] = (core[:, :8][:, [0, 1, 4, 5, 6, 7]] <= 0).sum((0, 4))
    return out


def slices(sample, i):
    return (
        {k: v[i] for k, v in sample["levels"].items()},
        sample["factors"][i],
        sample["measure"][i],
    )


def rate_terms(left, right, i):
    lev, a, w = slices(left, i)
    other, b, z = slices(right, i)
    parts = attribution(a, b, w, z)
    row = contrast(integrate(lev, w), integrate(other, z))
    np.testing.assert_allclose(parts[0].sum(), row["low"], atol=2e-10)
    row.update(effects(parts))
    row.update(M_nt=w.sum(), M_pt=z.sum())
    return row, parts


def by_position(tag, rows, nt, pt, i, parts):
    left, _, w = slices(nt, i)
    right, _, v = slices(pt, i)
    for j in range(16):
        levels = contrast(
            {k: x[j] * w[j] for k, x in left.items()}, {k: x[j] * v[j] for k, x in right.items()}
        )
        terms = dict(zip(FACTOR, parts[0][j].sum(0), strict=True))
        rows.append({**tag, "z": j, "M_nt": w[j], "M_pt": v[j], **levels, **terms})


def separate_velocity(nt, pt, i):
    _, a, w = slices(nt, i)
    _, b, z = slices(pt, i)
    p, s = (q[i] for q in nt["potential"])
    r, t = (q[i] for q in pt["potential"])
    rest = ((w + z) / 2)[:, None] * ((a + b) / 2)[..., [0, 2, 3]].prod(-1)
    phi = (rest * (p - r) * (s + t) / 2).sum()
    geometry_term = (rest * (s - t) * (p + r) / 2).sum()
    return {"potential": phi, "conversion": geometry_term}


def collect(panel, root, dest):
    records = load(root, panel, dest)
    prior_ring = {
        (r["run"], r["window"], r["site"]): r for r in table("mirror.csv") if r["z"] == "8"
    }
    rows = {
        name: []
        for name in ("surface", "angles", "energy", "validity", "controls", "bridge", "potential")
    }
    for a, b in prior.pairs():
        if a not in records:
            continue
        guard(root, dest)
        windows = periods(records[a], records[b])
        for period, indices in windows.items():
            tag = {**header(a, b), "window": period, "frames": len(indices[0])}
            methods = (
                CHECKS
                if period == "overlap"
                else ("deck", "archive")
                if period == "terminal"
                else ("deck",)
            )
            for mode in methods:
                nt, pt = [
                    sample(records[c], ix, mode) for c, ix in zip((a, b), indices, strict=True)
                ]
                for i, x in enumerate(RADII):
                    key = {**tag, "x": x}
                    row, parts = rate_terms(nt, pt, i)
                    if period == "overlap":
                        attrs = {
                            k: row[k]
                            for k in ("G", "low", "k1", "k2", "mid", "high", "ends", *FACTOR)
                        }
                        rows["controls"].append({**key, "method": mode, **attrs})
                        if mode == "y_only":
                            split = separate_velocity(nt, pt, i)
                            np.testing.assert_allclose(sum(split.values()), row["V"], atol=1e-10)
                            rows["potential"].append({**key, **attrs, **split})
                    if mode == "archive":
                        left, right = [{k: v[i] for k, v in q["legacy"].items()} for q in (nt, pt)]
                        rows["bridge"].append({**key, **contrast(left, right)})
                        if x in prior.SITES:
                            site = prior.LOCATIONS[prior.SITES.index(x)]
                            for c, obs in ((a, left), (b, right)):
                                ref = prior_ring[c.sid, period, site]
                                np.testing.assert_allclose(
                                    obs["G"], float(ref["N_turbulenti"]), atol=1e-8, rtol=2e-8
                                )
                    if mode != "deck":
                        continue
                    if period == "overlap":
                        by_position(key, rows["angles"], nt, pt, i, parts)
                    for k in ("G", "low"):
                        row["normalized_" + k] = (
                            row[k + "_nt"] / row["M_nt"] - row[k + "_pt"] / row["M_pt"]
                        )
                        row["ring8_" + k] = nt["levels"][k][i, 8] - pt["levels"][k][i, 8]
                    rows["surface"].append({**key, **row})
                    for c, value in [(a, nt), (b, pt)]:
                        for source, k in [("moment9", "bad"), ("native", "native_bad")]:
                            if k in value:
                                counts = value[k][:, i].sum(1)
                                rows["validity"].append(
                                    {
                                        "run": c.sid,
                                        "window": period,
                                        "x": x,
                                        "source": source,
                                        "samples": len(indices[0]) * 16 * 24,
                                        **dict(zip(reference.POSITIVE, counts, strict=True)),
                                    }
                                )
                        for channel, pieces in value["flux"].items():
                            fields = {k: v[i] for k, v in pieces.items()}
                            vals = integrate(fields, value["measure"][i])
                            rows["energy"].append(
                                {
                                    "run": c.sid,
                                    "window": period,
                                    "x": x,
                                    "channel": channel,
                                    "turb": vals["turb"],
                                    "flow": vals["flow"],
                                    "gradB": vals.get("gradB", ""),
                                    "total": vals["total"],
                                }
                            )
        print("checked surface pair", a.group, a.power, flush=True)
    for name, values in rows.items():
        write(dest / (name + ".csv"), values)


def main(panel, root, dest):
    guard(panel.parent, dest)
    guard(root, dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    local(panel, dest)
    collect(panel, root, dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "root", "dest"):
        cli.add_argument(k, type=Path)
    main(**vars(cli.parse_args()))
