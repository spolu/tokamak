"""E10-C8-X0: reopen MPI overlays, evaluate native kernels and check future test contrasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from forecast import exports
from freerun import twins

from e0 import physics

from . import c8_x0 as x
from . import c8_x0_build as build
from .c8 import require

REGION = (slice(2, 4), slice(1, 7))


def energy(a, jac):
    return (a * jac).sum((0, 1, 3)) / 8


def grad(a):
    return np.gradient(a, axis=0)


def check_pressure(p, base, current, expected, amp):
    p0, p1 = (a[3] * (p.mass / 2) for a in (base, current))
    m0, m1 = (v[..., 0] / x.SQ8 for v in (p0, p1))
    delta = m1 - m0
    bg = m0.mean(1)
    goal = amp * grad(bg)[x.TARGET]
    achieved = grad(m1.mean(1))[x.TARGET] - grad(bg)[x.TARGET]
    relative = x.rel(achieved - goal, goal)
    target = x.rel(delta - expected, expected)
    inventory = energy(p1 - p0, p.origin.jac)
    fraction = np.max(abs(inventory) / abs(energy(p0, p.origin.jac)))
    require(max(relative, target) < 1e-8 and fraction < 1e-11, "Pressure or inventory mismatch")
    result = {
        "gradient_change": float(np.sum(achieved * goal) / np.sum(goal**2) * amp),
        "gradient_error": relative,
        "profile_error": target,
        "energy_fraction": fraction,
        "pressure_change": x.rel(delta, m0),
        "fluctuation_fraction": x.rel(delta - delta.mean(1, keepdims=True), delta),
        "outside_gradient": x.rel(grad(delta.mean(1))[np.r_[:4, 8:36]], goal),
        "negative_pressure_changes": int(np.count_nonzero((m0 > 0) & (m1 <= 0))),
    }
    require(not result["negative_pressure_changes"], "New nonpositive pressure")
    return result


def reconstruction(p, overlay, entry, mode, increment, kernels, original):
    raw = build.apply(overlay, p.raw, entry, mode)
    header, f = twins.decode(raw)
    require(header == p.header, "Header change")
    ids = np.flatnonzero(f[..., mode].ravel() != p.f[..., mode].ravel()).astype("<u4")
    require(
        len(ids) == entry["count"]
        and build.replace(raw, mode, ids, p.f[..., mode].ravel()[ids]) == p.raw,
        "Outside changed coefficient",
    )
    change = f[..., mode] - p.f[..., mode]
    require(x.rel(change - increment, increment) < 1e-10, "Reconstruction mismatch")
    inside = x.WEIGHT[:, None, :, None, None] != 0
    require(not ((change != 0) & ~inside).any(), "Changed non-target domain")
    low = kernels.minimum(f)
    hit = change != 0
    require(
        np.array_equal(original[~hit], low[~hit])
        and np.all(original[hit] > 0)
        and np.all(low[hit] >= 0.1999999 * original[hit]),
        "Negative polynomial change",
    )
    other = x.minimum(f[hit])
    require((abs(other - low[hit]) < 1e-12 * abs(f[hit]).sum(1)).all(), "Polynomial cross-check")
    movement = np.abs(change) * np.sqrt((1 if mode == 0 else 3) / 32)
    require(np.all(movement[hit] <= 0.8000001 * original[hit]), "Symmetric allowance")
    parallel = np.max(abs(change.sum(-1))) if mode == 0 else 0.0
    result = {
        "edited": len(ids),
        "negative_before": int((original < 0).sum()),
        "negative_after": int((low < 0).sum()),
        "min_fraction": float(np.min(low[hit] / original[hit])),
        "max_allowance_used": float(np.max(movement[hit] / original[hit])),
        "relative_f": x.rel(change, p.f),
        "marginal_error": float(parallel / abs(p.f[..., 0]).max()),
        "new_nonpositive_means": int(((f[..., 0] <= 0) & (p.f[..., 0] > 0)).sum()),
    }
    require(
        result["marginal_error"] < 1e-12 and not result["new_nonpositive_means"],
        "Parallel marginal",
    )
    return f, result


def drift(pressure, density, grid, charge):
    factor = grid.factor.mean(1)
    v = factor * grad(pressure.mean(1)) / (grid.dx * charge * density.mean(1))
    return v.reshape(18, 2, 8, 2).mean((1, 3))


def repeats(root, folder, side):
    sid = x.b.SIGNS[side]
    base = root / "sepphase"
    info = x.b.pinned(base / "verified.json", x.b.VERIFIED)
    clock = x.b.phase.clocks(sid, x.b.pinned(base / "origins.json", x.b.ORIGIN)[sid])
    waves = []
    for key in (side + "-d0", side + "-d1"):
        src = Path(info[key]["folder"])
        x.guard(root, folder, src, src.parent)
        a, _ = x.b.sep.load(src, sid, key[-2:], clock, info[key]["pin"])
        z = [x.b.d.density24(x.b.d.native_density(f[..., 0] / x.SQ8)) for f in a[:2]]
        spectrum = x.b.theory.cross(*z)
        waves.append(spectrum[REGION][:, :, 0])
        del a
    return (
        np.sqrt(abs(waves[0]) * abs(waves[1])),
        np.angle(waves[0] * waves[1].conj()),
        clock[1] - clock[0],
    )


def forecast(side, sp, grid, delta, control, beta):
    weights, gap, dt = control
    gain = 0.5 if sp == "elc" else beta
    output = []
    for k in (3, 4, 5):
        w = weights[..., k - 1]
        phase = -2 * np.pi * k * dt / (24 * grid.dy) * gain * delta[REGION]
        angle = np.angle(np.exp(1j * phase))
        rms = float(np.sqrt(np.average(angle**2, weights=w)))
        repeat = float(np.sqrt(np.average(gap[..., k - 1] ** 2, weights=w)))
        require(w.sum() > 0 and repeat > 0, "Insufficient repeat support")
        output.append(
            {
                "side": side,
                "species": sp,
                "mode": k,
                "mean_deg": np.degrees(np.mean(angle)),
                "weighted_rms_deg": np.degrees(rms),
                "repeat_rms_deg": np.degrees(repeat),
                "ratio": rms / repeat,
                "positive": int((angle > 0).sum()),
                "patches": angle.size,
            }
        )
    return output


def original(p, kernels):
    initial = p.moment(p.f)
    raw, physical = kernels.moments(p, p.f)
    for j in range(4):
        require(
            x.rel(initial[j] - p.archive[j], p.archive[j]) < 1e-6
            and x.rel(initial[j] - physical[j], physical[j]) < 1e-11,
            "Wrong original",
        )
    return initial, raw, physical


def audit(root, folder, manifest, side, origin, kernels, choice):
    rows, separation, profiles = [], [], []
    base = {}
    for sp in x.SPECIES:
        p = origin.species(folder, sp)
        base[sp] = original(p, kernels)
        del p
    raw_charge = physics.EV * (base["ion"][1][0] - base["elc"][1][0])
    control = repeats(root, folder, side)
    beta = x.b.r.controls(folder)[1]
    for sp in x.SPECIES:
        p = origin.species(folder, sp)
        untouched = next(k for k in x.SPECIES if k != sp)
        ref = origin.state["info"][untouched]
        require(
            exports.digest(folder / "inputs" / side / (untouched + ".gkyl")) == ref["sha256"],
            "Other species changed",
        )
        initial, raw0, physical = base[sp]
        original_min = kernels.minimum(p.f)
        delta, target = build.expected(p, kernels, choice)
        mode = x.METHODS[choice["method"]]
        increments = {}
        plus_minus = []
        for arm, (species, sign) in build.ARMS.items():
            if species != sp:
                continue
            x.guard(root, folder)
            tag = side + "-" + arm
            key = tag + ".npz"
            entry = manifest["files"][key]
            require(
                (entry["arm"], entry["side"], entry["source"])
                == (arm, side, hashlib.sha256(p.raw).hexdigest()),
                "Mislabeled arm",
            )
            f, health = reconstruction(
                p, folder / "seeds" / key, entry, mode, sign * delta, kernels, original_min
            )
            current = p.moment(f)
            raw, measured = kernels.moments(p, f)
            plus_minus.append(f[..., mode] - p.f[..., mode])
            del f
            errs = [x.rel(a - b, b) for a, b in zip(current, measured[:4], strict=True)]
            require(max(errs) < 1e-11, "Independent moment mismatch")
            conserved = [x.rel(measured[j] - physical[j], physical[j]) for j in (0, 1, 2, 4)]
            number = x.rel(
                energy(measured[0] - physical[0], origin.jac), energy(physical[0], origin.jac)
            )
            rho = physics.CHARGE[sp] * (raw[0] - raw0[0])
            require(max(conserved + [number]) < 1e-11, "Collateral moments")
            if mode == 5:
                require(np.array_equal(raw[:3], raw0[:3]), "Density or parallel moment changed")
            stats = check_pressure(p, initial, current, sign * target, sign * choice["amplitude"])
            other = check_pressure(p, physical, measured, sign * target, sign * choice["amplitude"])
            pres = (measured[3, ..., 0] - physical[3, ..., 0]) * (p.mass / (2 * x.SQ8))
            increments[sign] = drift(
                pres, physical[0, ..., 0] / x.SQ8, origin.grid, physics.CHARGE[sp]
            )
            base_gradient = grad(p.pressure.mean(1)) / origin.grid.dx
            changed_gradient = grad(pres.mean(1)) / origin.grid.dx
            for j in range(36):
                profiles.append(
                    {
                        "arm": tag,
                        "x": j,
                        "base_Pa_m": base_gradient[j, 2:14].mean(),
                        "change_Pa_m": changed_gradient[j, 2:14].mean(),
                        "change_rms_Pa_m": np.sqrt(np.mean(changed_gradient[j] ** 2)),
                    }
                )
            rows.append(
                {
                    "arm": tag,
                    **health,
                    **stats,
                    "native_gradient_error": other["gradient_error"],
                    "native_energy_fraction": other["energy_fraction"],
                    "max_evaluator_difference": max(errs),
                    "density": conserved[0],
                    "M1": conserved[1],
                    "M2par": conserved[2],
                    "M3par": conserved[3],
                    "M3perp": x.rel(measured[5] - physical[5], physical[5]),
                    "number": number,
                    "raw_charge": x.rel(rho, raw_charge),
                    "raw_charge_exact": int(not np.any(rho)),
                    "charge_abs_max": float(abs(rho).max()),
                    "target_delta_m_s": float(np.sqrt(np.mean(increments[sign][REGION] ** 2))),
                }
            )
        require(x.rel(plus_minus[0] + plus_minus[1], delta) < 1e-10, "Asymmetric seeds")
        require(x.rel(increments[1] + increments[-1], increments[1]) < 1e-8, "Asymmetric gradient")
        separation.extend(
            forecast(side, sp, origin.grid, increments[1] - increments[-1], control, beta)
        )
        del p
    return rows, profiles, separation


def run(root, folder, out):
    x.guard(root, folder, out)
    choice = x.read_choice(folder / "capacity")
    manifest = json.loads((folder / "seeds/overlays.json").read_bytes())
    require(
        manifest["choice"] == choice
        and manifest["origins"] == x.b.STATES
        and manifest["revision"] == twins.REVISION
        and manifest["frame"] == 505
        and len(manifest["files"]) == 8,
        "Wrong seed manifest",
    )
    kernels = x.Kernels(folder / "build/native.dylib")
    tables = {"audit": [], "radial": [], "predictions": []}
    for side in x.b.SIGNS:
        origin = x.Origin.load(root, folder, side)
        for k, r in zip(
            tables, audit(root, folder, manifest, side, origin, kernels, choice), strict=True
        ):
            tables[k].extend(r)
        print(side, "verified", flush=True)
    x.guard(root, folder, out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, rows in tables.items():
        x.b.dump(out, name, rows)
    x.b.src.write_json(
        out,
        "summary.json",
        {
            **choice,
            "branches": len(tables["audit"]),
            "all_exact_charge": all(row["raw_charge_exact"] for row in tables["audit"]),
            "field_solved": False,
            "timesteps": 0,
            "overlay_bytes": sum(v["bytes"] for v in manifest["files"].values()),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
