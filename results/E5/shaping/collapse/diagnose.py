"""E5: the inner electron-density collapse. Read signed predictions, not rendered colors."""

import json
from pathlib import Path

import numpy as np
from freerun import radial

from e0 import moment9
from e0.physics import EV, MASS

from ..stripe.diagnose import POWERS, first, save, sweep

IDS = ("d0072", "d0073", "d0074", "d0075")
ORIGINS = (636, 510, 636, 510)
BAND = slice(4, 12)
BASELINE = slice(399, 499)  # G400–499 inclusive


def trace(z, scale, grid, clip):
    """Use arithmetic averages over y,z. Check all six full-volume failure counts."""
    if z.shape != (1000, 9, 36, 24, 16) or grid.shape != (1000, 6):
        raise ValueError("Wrong trajectory dimensions")
    std, mean = (np.array(scale[k])[:, None, None, None] for k in ("std", "mean"))
    fields, closed = [], []
    for t in range(0, 1000, 25):
        v = z[t : t + 25] * std + mean
        if not np.isfinite(v).all():
            raise ValueError("Incomplete trajectory")
        failures = moment9.nonpositive(v)
        np.testing.assert_array_equal(failures.sum((2, 3, 4)), grid[t : t + 25])
        closed.append(failures[:, :, :12].sum((2, 3, 4)))
        fields.append(v[:, (0, 1, 8)].mean((3, 4)))
        if t >= 900:
            mid = v[:, :, :, :, 8].astype("<f4").transpose(1, 0, 3, 2)
            np.testing.assert_array_equal(mid, clip[:, t - 900 : t - 875])
    profiles = np.concatenate(fields)
    profiles[:, :2] /= 1e18
    return profiles, np.concatenate(closed)


def relative(ne):
    """Per-radius ratios to a pre-event window of the same forecast, not ground truth."""
    if ne.shape != (1000, 36) or not np.isfinite(ne).all():
        raise ValueError("Expected full radial history")
    baseline = ne[BASELINE].mean(0)
    if not (baseline > 0).all():
        raise ValueError("Nonpositive baseline")
    return ne / baseline


def onset(power, profiles, bad):
    ne = profiles[:, 0]
    h = ne[:, :12].mean(1)
    ratios = relative(ne)
    return {
        "MW": power,
        "early_closed_ne": h[BASELINE].mean(),
        "late_closed_ne": h[900:].mean(),
        **{f"G_half_x{x}": first((ratios[:, x] < 0.5) & (np.arange(1000) >= 499)) for x in range(12)},
        "G_nonpositive_Tpare": first(bad[:, 2]),
        "G_nonpositive_Tperpe": first(bad[:, 4]),
        "G_nonpositive_ne": first(bad[:, 0]),
        "G_closed_below_5": first(h < 5),
        "bad_ne_G938": bad[937, 0],
    }


def edge_rms(delta):
    """Spatial jump in a one-step change; x=4..11, four within vs three across edges."""
    if delta.ndim != 4 or delta.shape[1] != 8 or not np.isfinite(delta).all():
        raise ValueError("Expected a time series on eight radii and y,z")
    difference = np.diff(delta, axis=1)
    return [np.sqrt(np.mean(difference[:, parity::2] ** 2)) for parity in (0, 1)]


def edges(j, z, scale):
    t = ORIGINS[j]
    for first_frame, last_frame in ((401, 499), (t - 17, t), (t + 1, t + 18), (t + 1, t + 36)):
        for k, name in ((0, "ne"), (1, "ni"), (8, "phi")):
            unit = 1 if k == 8 else 1e18
            x = z[first_frame - 2 : last_frame, k, BAND].astype(float)
            delta = np.diff(x, axis=0) * (scale["std"][k] / unit)
            for kind, field in (("profile", delta.mean((2, 3), keepdims=True)), ("native", delta)):
                within, across = edge_rms(field)
                yield {
                    "MW": POWERS[j],
                    "first_change_to_G": first_frame,
                    "last_change_to_G": last_frame,
                    "field": name,
                    "method": kind,
                    "within": within,
                    "across": across,
                    "ratio": across / within,
                }


def temperature(v):
    """Native electron temperature in eV; no ratios after density support fails."""
    n = v[:, 0]
    if not np.all(n > 0):
        raise ValueError("Missing electron density support")
    return (MASS["elc"] / (3 * EV)) * ((v[:, 4] + v[:, 6]) / n - (v[:, 2] / n) ** 2)


def history(j, z, scale, geometry):
    """Check for broad changes before the first local density loss."""
    t = ORIGINS[j]
    std, mean = (np.array(scale[k])[:, None, None, None] for k in ("std", "mean"))
    for lo, hi in ((400, 499), (t - 10, t - 10), (t, t), (901, 1000)):
        v = z[lo - 1 : hi] * std + mean
        inner = v[:, :, :12]
        state = {"MW": POWERS[j], "first": lo, "last": hi}
        state["closed_ne"] = inner[:, 0].mean() / 1e18
        state["closed_phi"] = inner[:, 8].mean()
        if hi <= t:
            te = temperature(inner).mean((0, 2, 3))
            if lo == 400:
                baseline = te
            state["closed_Te"] = te.mean()
            state["cooler_radii"] = (te < baseline).sum()
            state["cooler_10pct"] = (te < 0.9 * baseline).sum()
        else:
            state.update(closed_Te=None, cooler_radii=None, cooler_10pct=None)
        plane = radial.midplane(v, geometry, [12])
        if np.any(plane.fields[:, :2] <= 0):
            raise ValueError("Missing separatrix support")
        if hi - lo == 99:
            w = plane.weight
            sep, dn, sn, _ = radial.moments(plane.fields[:, 0], w)
            _, dv, sv, _ = radial.moments(plane.exb, w)
            flux = np.mean(np.sum(dn * dv * w, axis=-1))
            state.update(sep_ne=sep[0] / 1e18, gamma=flux / 1e20, correlation=flux / (sn[0] * sv[0]))
        else:
            state.update(sep_ne=None, gamma=None, correlation=None)
        yield state


def census(groups, atlas):
    """Define depletion without checking the minimum's location, the flux or ion density."""
    for name, window in (
        ("dense", "B"),
        ("matched", "M"),
        ("Gkeyll matched", "G"),
        ("Gkeyll archive", "B"),
    ):
        q = groups[name]
        panel = atlas["dense"] if name == "dense" else atlas
        flux = np.array([c[window]["12"][2][3][0] for c in panel["cases"]])
        ne, ni = q[:, :2].mean(2).transpose(1, 0, 2)
        if flux.shape != (len(ne),) or not np.isfinite(flux).all():
            raise ValueError("Missing separatrix flux")
        closed = ne[:, :12].mean(1)
        ion, _ = sweep(ni)
        bad = q[:, 3, :, 1:35].sum((1, 2)).astype(int)
        inner = ne[:, :12]
        if ((inner == inner.min(axis=1, keepdims=True)).sum(1) != 1).any():
            raise ValueError("Ambiguous minimum")
        minima = inner.argmin(1)
        for cutoff in (2, 5, 10):
            hit = closed < cutoff
            x = minima[hit]
            yield {
                "panel": name,
                "cutoff": cutoff,
                "runs": len(ne),
                "depleted": hit.sum(),
                "even_min": (x % 2 == 0).sum(),
                "even_min_others": (minima[~hit] % 2 == 0).sum(),
                **{
                    f"MW_{p:g}": sum(
                        bool(flag) and row["p"] == p
                        for flag, row in zip(hit, panel["cases"], strict=True)
                    )
                    for p in POWERS
                },
                "min6": (x == 6).sum(),
                "min8": (x == 8).sum(),
                "min10": (x == 10).sum(),
                "also_ion_dip": (ion[hit] < 0.5).sum(),
                "also_inward": (flux[hit] < 0).sum(),
                "inward_total": (flux < 0).sum(),
                "bad_ne_depleted": bad[hit].sum(),
                "bad_ne_total": bad.sum(),
                "min_closed_ne": closed.min(),
            }


def pulses(folder):
    for sid, power, t in zip(IDS, POWERS, ORIGINS, strict=True):
        for phase in (0, 1):
            with np.load(folder / f"{sid}-{phase}.npz") as f:
                d = f["d"]
                if (
                    str(f["sid"]) != sid
                    or int(f["t"]) != t
                    or d.shape != (6, 3, 36, 24, 16)
                    or not np.isfinite(d).all()
                ):
                    raise ValueError("Wrong pulse evidence")
            for k, row in enumerate(d, start=1):
                ne, ni, phi = np.sqrt(np.mean(row[:, BAND] ** 2, axis=(1, 2, 3)))
                yield {
                    "MW": power,
                    "history_end": t,
                    "phase": phase,
                    "lead_us": 2 * k,
                    "ne_rms_per_V": ne,
                    "ni_rms_per_V": ni,
                    "phi_rms_per_V": phi,
                }


def branches(folder, traces):
    for j in (2, 3):
        sid, t = IDS[j], ORIGINS[j]
        volts = []
        for method in ("original", "centers", "contrasts"):
            q = json.loads((folder / f"{sid}-{method}.json").read_bytes())
            if (q["sid"], q["op"], q["t"], len(q["rows"])) != (sid, method, t, 18):
                raise ValueError("Wrong branch")
            volts.append(q["volts"])
            for k, row in enumerate(q["rows"], start=1):
                ne = np.array(row["ne"])
                if row["frame"] != t + k or not np.isfinite(ne).all():
                    raise ValueError("Incomplete branch")
                if method == "original":
                    if row["rms"] > 2e-4:
                        raise ValueError("Frozen control diverged")
                    np.testing.assert_allclose(ne, traces[j][0][t + k - 1, 0], atol=0.005)
                yield {
                    "MW": POWERS[j],
                    "history_end": t,
                    "method": method,
                    "V_rms": q["volts"],
                    "lead_us": 2 * k,
                    "mean_ne_6_7": ne[6:8].mean(),
                    "mean_ne_8_9": ne[8:10].mean(),
                    "mean_ne_closed": ne[:12].mean(),
                    "bad_ne_closed": row["closed"][0],
                    "bad_ne_grid": row["grid"][0],
                    "bad_Tpare_closed": row["closed"][2],
                    "standardized_rms_change": row["rms"],
                }
        if volts[0] != 0 or volts[1] <= 0 or not np.isclose(*volts[1:], rtol=1e-6):
            raise ValueError("Unmatched interventions")


def export(folder, traces, groups, atlas, context, jumps, evidence):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    events = [onset(p, *q) for p, q in zip(POWERS, traces, strict=True)]
    gains = list(pulses(evidence / "pulses"))
    checks = list(branches(evidence / "branches", traces))
    save(folder, "onset", events)
    save(folder, "history", context)
    save(folder, "edges", jumps)
    save(folder, "census", census(groups, atlas))
    save(folder, "phase", gains)
    save(folder, "branches", checks)
    from .figure import draw

    shot = groups["dense"][75, :2, 37]  # 38th frame of G901–1000
    draw(traces, shot, gains, checks, folder / "collapse.png")
