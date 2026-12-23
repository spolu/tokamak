"""E10: read-only, signed particle and thermal transport on all available paired E0 cuts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from forecast import data, e5_panel, exports

from e0 import floor, moment9, reference
from e0.physics import EV
from e9.score import write

from .alignment import check, spectrum

CASES = (*e5_panel.training(), *exports.cohort("validation"))
ORIGINAL = frozenset((*exports.cohort("train32"), *exports.cohort("validation")))
WINDOWS = ("common", "early", "late", "terminal", "paper")
SITES = (5, 12, 26)
LOCATIONS = ("edge", "sep", "SOL")
UNIT = 1.5 * EV * 1e20 / 1000  # T in eV, Gamma in 10^20 m^-2 s^-1, F in kW/m^2
R0 = 0.8727315068


def pairs():
    by_key = {(c.kappa, c.delta, c.power): c for c in CASES}
    if len(by_key) != 236:
        raise ValueError("Wrong case roster")
    selected = []
    for c in CASES:
        other = by_key.get((c.kappa, -c.delta, c.power))
        if c.delta < 0 and other is not None:
            if c.group != other.group or (c in ORIGINAL) != (other in ORIGINAL):
                raise ValueError("Split pair")
            selected.append((c, other))
    if Counter(a in ORIGINAL for a, _ in selected) != {True: 24, False: 92}:
        raise ValueError("Wrong matched support")
    return selected


def verify(path):
    """The caller supplies a trusted mapping of verified E0 receipts, never URLs or archives."""
    index = json.loads(path.read_bytes())
    if set(index) != {c.sid for c in CASES}:
        raise ValueError("Unexpected identities")
    clocks = {}
    groups = {}
    ends = {}
    for c in CASES:
        r = index[c.sid]
        if set(r) != {
            "marker",
            "pin",
            "core/index.json",
            "extended/index.json",
            "stability.npz",
            "reference.npz",
        }:
            raise ValueError("Incorrect offline receipt")
        for k, f in r.items():
            if k == "pin":
                continue
            if (
                not Path(f).is_file()
                or Path(f).is_symlink()
                or any((p / "HOLD").exists() for p in Path(f).resolve().parents)
            ):
                raise ValueError("Held or missing input")
        marker, core, extra = [
            Path(r[k]).read_bytes() for k in ("marker", "core/index.json", "extended/index.json")
        ]
        e5_panel.inspect(c, marker, r["pin"], core, extra)
        frame, t, rev = data.clock(json.loads(core), json.loads(extra))
        reference.last_pair(frame, t)
        if not np.array_equal(frame, np.arange(len(t))) or np.max(abs(t * 1e6 - 2 * frame)) >= 0.05:
            raise ValueError("Broken nominal clock")
        clocks[c] = (frame, t, rev)
        groups.setdefault(c.group, []).append(c)
    if len(groups) != 30:
        raise ValueError("Wrong geometry panel")
    terminal = set()
    for group, roster in groups.items():
        stop = min(len(clocks[c][0]) for c in roster)
        ends[group] = stop
        for c in roster:
            frame, _, rev = clocks[c]
            for end in (stop, len(frame)):
                terminal.add(reference.reference_revision(rev[:end], frame[:end]))
    if len(terminal) != 1:
        raise ValueError("Incompatible terminal solver revisions")
    return index, clocks, ends


def read_case(case, receipt, clock):
    marker = json.loads(Path(receipt["marker"]).read_bytes())
    if exports.digest(Path(receipt["marker"])) != receipt["pin"]:
        raise ValueError("Changed receipt")
    for key in ("reference.npz", "stability.npz"):
        exports.verify_file(Path(receipt[key]), marker["objects"][key])
    with (
        np.load(receipt["stability.npz"], allow_pickle=False) as rec,
        np.load(receipt["reference.npz"], allow_pickle=False) as ref,
    ):
        if (
            str(rec["id"]) != case.sid
            or str(ref["id"]) != case.sid
            or str(ref["manifest"]) != exports.PIN
            or tuple(ref["moment9_fields"]) != moment9.FIELDS
            or tuple(ref["ix"]) != SITES
            or int(ref["iz"]) != 8
            or str(ref["reference_revision"]) != clock[2][-1]
        ):
            raise ValueError("Cut identity")
        for key, expected in zip(("frame", "time_s", "revision"), clock, strict=True):
            np.testing.assert_array_equal(rec[key], expected)
        np.testing.assert_array_equal(ref["frame"], clock[0][-200:])
        np.testing.assert_array_equal(ref["time_s"], clock[1][-200:])
        row = {}
        for key in (
            "weight",
            "x_m",
            "grad_b_x",
            "exb_x",
            "moment9",
            "ne",
            "ni",
            "Te",
            "Ti",
            "Tperpe",
            "Tperpi",
            "Gammae",
            "Gammai",
            "thermale",
            "thermali",
        ):
            x = rec[key]
            want = x if key in ("weight", "x_m", "grad_b_x") else x[-200:]
            np.testing.assert_array_equal(ref[key], want)
            if not np.isfinite(x).all():
                raise ValueError("Invalid native diagnostic")
            row[key] = x
    if row["moment9"].shape != (len(clock[0]), 9, 3, 24) or np.any(row["weight"] <= 0):
        raise ValueError("Cut support")
    np.testing.assert_allclose(row["weight"].sum(-1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(row["x_m"], np.array(SITES) * (0.12 / 36), atol=1e-12, rtol=0)
    return row


def windows(stop, length):
    if not 200 <= stop <= length:
        raise ValueError("Inadequate common history")
    return dict(
        zip(
            WINDOWS,
            [
                slice(stop - 200, stop),
                slice(stop - 200, stop - 100),
                slice(stop - 100, stop),
                slice(length - 200, length),
                slice(length - 100, length),
            ],
            strict=True,
        )
    )


def stats(n, temp, gamma, v, bdrift, w):
    """All inputs are (t,x,y), except the binormal weights (x,y). No signed flux ratios."""

    def avg(a):
        return np.sum(a * w, axis=2).mean(0)

    def zero(a):
        return a - avg(a)[None, :, None]

    def corr(a, b):
        cov = avg(zero(a) * zero(b))
        return cov / np.sqrt(avg(zero(a) ** 2) * avg(zero(b) ** 2))

    nbar, tbar = avg(n), avg(temp)
    mean_n, mean_v = [np.sum(q * w, axis=-1) for q in (n, v)]
    dn = n - mean_n[..., None]
    dv = v - mean_v[..., None]
    g = avg(dn * dv)
    flow = (mean_n * mean_v).mean(0)
    drift = avg(n * bdrift)
    particles = avg(gamma)
    thermal = UNIT * avg(temp * gamma)
    carried = UNIT * tbar * particles
    heat = UNIT * avg(zero(temp) * zero(gamma))
    pressure = avg(n * temp)
    if np.any(pressure <= 0) or np.any(nbar <= 0):
        raise ValueError("Invalid window pressure or density")
    np.testing.assert_allclose(g + flow + drift, particles, rtol=5e-12, atol=1e-11)
    np.testing.assert_allclose(carried + heat, thermal, rtol=5e-12, atol=1e-10)
    return {
        "n": nbar,
        "T": tbar,
        "G": g,
        "flow": flow,
        "gradB": drift,
        "joint_G": avg(zero(n) * zero(v)),
        "Gamma": particles,
        "C": carried,
        "Q": heat,
        "F": thermal,
        "U": UNIT * pressure,
        "uN": particles / nbar,
        "uF": thermal / (UNIT * pressure),
        "rho_nv": corr(n, v),
        "rho_TGamma": corr(temp, gamma),
    }


def gradient(values, dx):
    n, t = values["n"], values["T"]
    dn = (n[1] - n[0]) / dx
    dt = (t[1] - t[0]) / dx
    if dn == 0 or dt == 0:
        raise ValueError("Undefined diffusivity; retain and inspect before reporting")
    return {
        "Tedge_sep": t[0] / t[1],
        "Tsol_sep": t[2] / t[1],
        "dn_dx": dn,
        "dT_dx": dt,
        "R_Ln": -R0 * dn / n[0],
        "R_LT": -R0 * dt / t[0],
        "D": -values["Gamma"][1] / dn,
        "chi": -values["Q"][1] / (EV * 1e20 / 1000 * n[1] * dt),
    }


def reduce(row, sl):
    x = row["moment9"][sl]
    v, w = row["exb_x"][sl], row["weight"]
    d = moment9.diagnostics(x, v, row["grad_b_x"])
    metrics, profiles, checks = {}, {}, {}
    for s, sign in [("i", 1), ("e", -1)]:
        # The solver's weak division and ratios of cell averages are distinct diagnostics.
        n = row["n" + s][sl] / 1e20
        np.testing.assert_array_equal(n, d["n" + s] / 1e20)
        temp = row["T" + s][sl]
        bdrift = sign * row["Tperp" + s][sl] * row["grad_b_x"]
        gamma = n * (v + bdrift)
        values = stats(n, temp, gamma, v, bdrift, w)
        other = stats(
            n, d["T" + s], d["Gamma" + s] / 1e20, v, sign * d["Tperp" + s] * row["grad_b_x"], w
        )
        for k in ("Gamma", "F", "Q"):
            metrics["m9_" + k + s] = other[k]
        for key, q in [
            ("Gamma", gamma * 1e20),
            ("thermal", UNIT * temp * gamma * 1000),
            ("T", temp),
        ]:
            ref = row[key + s][sl]
            err = np.sqrt(np.sum((ref - q) ** 2) / np.sum(ref**2))
            if not np.isfinite(err) or err >= 1e-3:
                raise ValueError("Failed primitive field check: " + key + s)
            if key != "T":
                checks["rebuild_" + key + s] = float(err)
            checks["m9_" + key + s] = float(
                np.sqrt(np.sum((ref - d[key + s]) ** 2) / np.sum(ref**2))
            )
        metrics.update({k + s: a for k, a in values.items()})
        profiles.update({k + s: a for k, a in gradient(values, np.diff(row["x_m"])[0]).items()})
        # Track drift and finite sample limitations, never remove an observation.
        for key, z in [("Gamma", gamma), ("F", temp * gamma)]:
            signal = (z * w).sum(-1)
            flags = [floor.block_check(a) for a in signal.T]
            for flag in ("under_sampled", "drift_flag"):
                metrics[key + s + "_" + flag] = np.array([int(f[flag]) for f in flags])
        if s == "i":
            spec = spectrum(d["ni"][:, 1], v[:, 1], d["phi"][:, 1], w[1])
            low = spec["c"][:, 0]
            profiles.update(
                G_low=np.mean(spec["H"] * low), rho_low=low.mean(), rho_snapshot=spec["rho"].mean()
            )
            np.testing.assert_allclose(values["G"][1], spec["G"].mean(), atol=1e-10)
    metrics["Fsum"] = metrics["Fi"] + metrics["Fe"]
    metrics["Qsum"] = metrics["Qi"] + metrics["Qe"]
    metrics["uFsum"] = metrics["Fsum"] / (metrics["Ui"] + metrics["Ue"])
    if not np.isfinite(list(profiles.values())).all() or not all(
        np.isfinite(a).all() for a in metrics.values()
    ):
        raise ValueError("Undefined diagnostic")
    return metrics, profiles, checks


def run(panel, out):
    check(panel.parent, out)
    guard = Path("results/E10/channels/HOLD")
    if guard.exists():
        raise RuntimeError("Hold")
    idx, clocks, ends = verify(panel)
    matched = {c for pair in pairs() for c in pair}
    rows, profiles, coverage = [], [], []
    errors = {}
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for i, case in enumerate(CASES):
        check(panel.parent, out)
        if guard.exists():
            raise RuntimeError("Hold")
        item = read_case(case, idx[case.sid], clocks[case])
        header = {
            "run": case.sid,
            "panel": "original" if case in ORIGINAL else "new",
            "kappa": case.kappa,
            "delta": case.delta,
            "MW": case.power,
        }
        slices = windows(ends[case.group], len(item["exb_x"]))
        bad = moment9.nonpositive(item["moment9"][slices["common"]]).sum((0, 2, 3))
        coverage.append(
            {
                **header,
                "matched": case in matched,
                **dict(zip(reference.POSITIVE, bad, strict=True)),
            }
        )
        if case in matched:
            for key, sl in slices.items():
                values, geometry, errs = reduce(item, sl)
                for name, err in errs.items():
                    errors[name] = max(errors.get(name, 0.0), err)
                for j, site in enumerate(LOCATIONS):
                    rows.append(
                        {
                            **header,
                            "window": key,
                            "site": site,
                            **{k: v[j] for k, v in values.items()},
                        }
                    )
                profiles.append({**header, "window": key, **geometry})
        if (i + 1) % 20 == 0 or i + 1 == len(CASES):
            print("verified", i + 1, "of", len(CASES), flush=True)
    for name, arr in [("coverage", coverage), ("runs", rows), ("profiles", profiles)]:
        write(out / (name + ".csv"), arr)
    with (out / "checks.json").open("x") as f:
        json.dump(
            {
                "max_relative_rms": errors,
                "records": len(coverage),
                "pairs": len(matched) // 2,
                "windows": len(profiles),
                "max_jitter_us": float(
                    max(abs(t * 1e6 - 2 * frame).max() for frame, t, _ in clocks.values())
                ),
            },
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
