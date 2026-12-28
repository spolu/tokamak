"""X1 signed response. Only verified, complete panels. No calibration on the new trajectories."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from forecast.exports import digest

from e0 import physics

from . import c8_boundary as b
from . import c8_x0_audit as zero
from . import c8_x1 as x
from . import c8_x1_check as audit
from . import c8_x1_parallel as parallel
from . import c8_x1_prepare as prep
from . import c8_x1_run as run
from .c8 import require

MODES = np.arange(3, 6)
COEF = {"elc": 0.5, "ion": -0.6854928432463464}
SOURCE = "7064a65117ec1d7d32562157a3e421876505ff31"
PLAN = "830e595602fce2bbde42f3b0de852d7f4af84d78e5890efdd3a113c7ff4f83fc"
PREDICTIONS = "6057bb21417cf3c9a637f30ea877e4d055fbfb230d8be1ab9c98dd1b7f5b9c6e"


def load(folder, refs):
    """Verify the complete object chain and every native clock before opening a contrast."""
    receipt = json.loads((folder / "results.json").read_bytes())
    marker = b.pinned(folder / "complete.json", receipt["sha256"])
    files = marker["files"]
    require(
        marker["job"] == "panel"
        and marker["revision"] == SOURCE
        and marker["status"] == receipt["status"] == "complete"
        and marker["frames"] == receipt["frames"] == 24
        and receipt["branches"] == 8
        and receipt["objects"] == 53
        and marker["count"] == len(files) == 51
        and set(files) == run.outputs()
        and digest(folder / "worker.log") == marker["log_sha256"],
        "Unverified X1 panel",
    )
    for key, spec in files.items():
        path = folder / key
        require(
            not path.is_symlink()
            and path.stat().st_size == spec["size"]
            and digest(path) == spec["sha256"],
            "Changed panel payload",
        )
    runtime = json.loads((folder / "runtime.json").read_bytes())
    devices = runtime["devices"]
    report = json.loads((folder / "report.json").read_bytes())
    parallel.verify_placement(devices, report["placement"])
    models = {89: ("NVIDIA L4", "NVIDIA L40S"), 90: ("NVIDIA H100",)}[runtime["arch"]]
    for i, (device, raw) in enumerate(zip(devices, runtime["gpus"], strict=True)):
        idx, name, cap, _, uid, _ = (f.strip() for f in raw.split(","))
        require(
            int(idx) == i
            and name.startswith(models)
            and uid == device
            and cap == {89: "8.9", 90: "9.0"}[runtime["arch"]],
            "GPU identity",
        )
    require(
        runtime["sources"]["plan.json"] == PLAN
        and runtime["deck"] == prep.DRIVER
        and runtime["assignment"] == parallel.placement(devices)
        and runtime["proof"]["revision"] == SOURCE
        and runtime["proof"]["solver"] == x.twins.REVISION,
        "Wrong experiment",
    )
    return audit.verify(folder, refs)


def wave(frames, direct=False):
    """Positive signed k. Double positive modes as in X0's analytic signal."""
    require(frames.shape == (2, 9, 36, 24, 16), "Missing physical observations")
    if direct:
        n = frames[:, :2, 4:8, :, 2:14].reshape(2, 2, 2, 2, 24, 6, 2).mean((1, 3, 6))
        radians = 2 * np.pi * np.outer(np.arange(24), MODES) / 24
        basis = np.cos(radians) - 1j * np.sin(radians)
        z = np.einsum("txyz,yk->txzk", n, basis) * (2e-19 / np.sqrt(24))
        return z[1] * z[0].conj()
    z = [b.d.density24(b.d.native_density(f)) for f in frames]
    return b.theory.cross(*z)[zero.REGION][..., 0, 2:5]


def checked_wave(frames):
    c = wave(frames)
    require(c.shape == (2, 6, 3) and np.isfinite(c).all() and (abs(c) > 0).all(), "Undefined phase")
    np.testing.assert_allclose(wave(frames, True), c, rtol=2e-10, atol=1e-14)
    return c


def prediction(side, species, ref, control, grid, archive, public):
    i = zero.x.SPECIES.index(species)
    delta = ref["expected_" + "ei"[i] + "p"][6 + i] - ref["expected_" + "ei"[i] + "m"][6 + i]
    pressure = delta * (physics.MASS[species] / 2)
    density = archive[i, ..., 0] / zero.x.SQ8
    dv = zero.drift(pressure, density, grid, physics.CHARGE[species])
    interval = ref["times"][1] - ref["times"][0]
    angle = (
        -2 * np.pi * interval * COEF[species] * dv[zero.REGION][..., None] * MODES / (24 * grid.dy)
    )
    c0, c1 = (checked_wave(control[name]) for name in ("d0", "d1"))
    weight = np.sqrt(abs(c0) * abs(c1))
    gap = np.angle(c0 * c1.conj())
    require((angle < 0).all() and (angle > -np.pi).all(), "Unexpected X0 direction")
    for j, k in enumerate(MODES):
        row = public[side, species, k]
        expected = [float(row[s]) for s in ("mean_deg", "weighted_rms_deg", "repeat_rms_deg")]
        actual = [
            np.degrees(angle[..., j].mean()),
            degrees_rms(angle[..., j], weight[..., j]),
            degrees_rms(gap[..., j], weight[..., j]),
        ]
        np.testing.assert_allclose(actual, expected, rtol=5e-10, atol=2e-12)
    return angle, weight, gap


def degrees_rms(angle, w):
    return float(np.degrees(np.sqrt(np.average(angle**2, weights=w))))


def score(phase, pred, w, repeat):
    require(
        phase.shape == pred.shape == w.shape == repeat.shape
        and (w > 0).all()
        and np.isfinite([phase, pred, w, repeat]).all()
        and (abs(phase) <= np.pi).all()
        and (pred != 0).any(),
        "Invalid angle or weight",
    )

    def loss(a):
        return float(np.sum(w * 2 * np.sin((phase - a) / 2) ** 2))

    null, rule, reverse = loss(0), loss(pred), loss(-pred)
    require(reverse > 0 or null > 0, "Degenerate predictions")
    projection = float(np.sum(w * phase * pred) / np.sum(w * pred**2))
    observed = degrees_rms(phase, w)
    noise = degrees_rms(repeat, w)
    detected = observed > 5 * noise
    return {
        "terms": phase.size,
        "weight": float(w.sum()),
        "predicted_deg": degrees_rms(pred, w),
        "observed_deg": observed,
        "repeat_deg": noise,
        "mean_deg": np.degrees(np.average(phase, weights=w)),
        "predicted_mean_deg": np.degrees(np.average(pred, weights=w)),
        "projection": projection,
        "same_sign": int(np.count_nonzero(phase * pred > 0)),
        "loss_zero": null,
        "loss_rule": rule,
        "loss_reverse": reverse,
        "gain_vs_zero": 1 - rule / null if null else "undefined",
        "gain_vs_reverse": 1 - rule / reverse if reverse else "undefined",
        "above_repeat": int(detected),
        "amplitude": int(detected and rule < min(null, reverse)),
        "direction": int(detected and projection > 0 and rule < reverse),
    }


def contrast(side, species, plus, minus, frozen):
    pred, weights, gap = frozen
    a, b0 = checked_wave(plus), checked_wave(minus)
    phase = np.angle(a * b0.conj())
    # Separate angle difference, wrap, then evaluate the direct trigonometric loss.
    raw = np.angle(wave(plus, True)) - np.angle(wave(minus, True))
    other = (raw + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(other, phase, atol=1e-10, rtol=1e-10)
    rows = []
    for mode, sl in [("pooled", slice(None)), ("3", 0), ("4", 1), ("5", 2)]:
        r = score(phase[..., sl], pred[..., sl], weights[..., sl], gap[..., sl])
        for name, f in [("zero", 0), ("rule", 1), ("reverse", -1)]:
            loss = np.sum((weights * (1 - np.cos(other - f * pred)))[..., sl])
            np.testing.assert_allclose(loss, r["loss_" + name], atol=1e-14 * r["weight"], rtol=1e-9)
        rows.append({"side": side, "species": species, "mode": mode, **r})
    return rows


def decision(rows):
    out = {}
    for sp in COEF:
        pair = [r for r in rows if r["species"] == sp and r["mode"] == "pooled"]
        require(
            len(pair) == 2
            and {r["side"] for r in pair} == set(x.SID)
            and all(r["terms"] == 36 for r in pair),
            "Partial panel",
        )
        out[sp] = {key: all(r[key] for r in pair) for key in ("direction", "amplitude")}
    return out


def observations(folder, key):
    data = [run.read_observation(folder / key / (tag + ".npz")) for tag in ("origin", "target")]
    return np.stack([d[..., 0] for d, _, _ in data]) / zero.x.SQ8, np.stack([s for _, s, _ in data])


def gates(checks, results):
    rows = []
    for key in x.KEYS:
        for record in (checks[key], *results[key]):
            m = record["metrics"]
            r = {
                k: record[k]
                for k in (
                    "key",
                    "tag",
                    "time_s",
                    "steps",
                    "caps",
                    "rhs",
                    "stage2",
                    "stage3",
                    "wall_s",
                )
            }
            r.update({k: m[k] for k in ("face", "opposite", "minimum_density")})
            r.update(
                dict(
                    zip(
                        ("ne_invalid", "ni_invalid", "pe_invalid", "pi_invalid"),
                        m["nonpositive"],
                        strict=True,
                    )
                )
            )
            for k in ("expected", "source_difference"):
                r[k] = m.get(k, "n/a")
            for k in ("gradient", "other", "phi", "vx", "vy", "mean_y_rms"):
                r[k] = max(m[n][k] for n in ("d0", "d1")) if record["tag"] != "target" else "n/a"
            rows.append(r)
    return rows


def field_summary(side, species, control, plus, minus, ref):
    """Signed pair, repeat spread and deviation from the A midpoint. Native SI means."""

    def fields(frames):
        n = frames[:, :2].mean(1)
        v = np.stack([x.drift(f[8], ref) for f in frames])
        g = [
            np.gradient(frames[:, 6 + i].mean(2) * physics.MASS[s] / 2, ref["step"][0], axis=1)
            for i, s in enumerate(zero.x.SPECIES)
        ]
        return {
            "density": n,
            "phi": frames[:, 8],
            "vx": v[:, 0],
            "vy": v[:, 1],
            "mean_vy": v[:, 1].mean(2),
            "grad_pe": g[0],
            "grad_pi": g[1],
        }

    a0, a1, p, m = map(fields, (control["d0"], control["d1"], plus, minus))
    rows = []
    for k in p:
        for t in (0, 1):
            for name, sl in [
                ("target", x.PANEL),
                ("shoulders", (np.r_[:4, 8:36], slice(None))),
                ("whole", (slice(None), slice(None))),
            ]:

                def select(arr, sl=sl, t=t, k=k):
                    y = arr[k][t]
                    return y[sl] if y.ndim == 2 else y[sl[0], :, sl[1]]

                v0, v1, u, d = map(select, (a0, a1, p, m))
                mid = (v0 + v1) / 2

                def rms(z):
                    return float(np.sqrt(np.mean(z**2)))

                rows.append(
                    {
                        "side": side,
                        "species": species,
                        "frame": 505 + t,
                        "region": name,
                        "field": k,
                        "A_rms": rms(mid),
                        "pair_mean": float((u - d).mean()),
                        "pair_rms": rms(u - d),
                        "repeat_rms": rms(v0 - v1),
                        "midpoint_rms": rms((u + d) / 2 - mid),
                        "pair_relative": zero.x.rel(u - d, mid),
                    }
                )
    return rows


def sources(side, species, p, m):
    rows = []
    for i, sp in enumerate(zero.x.SPECIES):
        for j, k in enumerate(("density", "parallel_momentum", "hamiltonian")):
            base = p[0, i, j]
            scale = (
                x.norm(base)
                if j != 1
                else x.norm(p[0, i, 0]) * physics.MASS[sp] * (1e6 if i == 0 else 1e4)
            )
            require(scale > 0, "Source scale")
            rows.append(
                {
                    "side": side,
                    "species": species,
                    "source": sp,
                    "quantity": k,
                    "initial_difference": x.norm(base - m[0, i, j]) / scale,
                    "plus_evolution": x.norm(p[1, i, j] - base) / scale,
                    "minus_evolution": x.norm(m[1, i, j] - m[0, i, j]) / scale,
                    "final_difference": x.norm(p[1, i, j] - m[1, i, j]) / scale,
                }
            )
    return rows


def forecasts():
    path = Path(__file__).resolve().parents[1] / "results/E10/c8/x0/predictions.csv"
    require(digest(path) == PREDICTIONS, "Changed X0 predictions")
    with path.open() as f:
        return {(r["side"], r["species"], int(r["mode"])): r for r in csv.DictReader(f)}


def frozen(root, refs, side):
    old, panels = prep.controls(root, side)
    for name, value in old.items():
        np.testing.assert_array_equal(value, refs[side][name])
    control = {k: a[..., 0] / zero.x.SQ8 for k, a in panels.items()}
    _, _, grid, _, archive = b.materials(root, side)
    public = forecasts()
    return control, {
        s: prediction(side, s, refs[side], control, grid, archive, public) for s in COEF
    }


def main(root, folder, out):
    store = folder / "w01"

    def guard():
        zero.x.guard(
            root,
            root / "inspect-c8/x0",
            folder,
            store,
            out,
            root / "inspect-c8/x1",
            Path(__file__).resolve().parents[1] / "results/E10/c8/x1",
        )

    guard()
    refs = audit.references(folder, b.pinned(folder / "plan.json", PLAN))
    checks, records = load(store, refs)
    tables = {"audit": gates(checks, records), "response": [], "fields": [], "sources": []}
    for side in x.SID:
        guard()
        control, pred = frozen(root, refs, side)
        for sp in COEF:
            key = side + "-" + sp[0]
            plus, p = observations(store, key + "p")
            minus, m = observations(store, key + "m")
            tables["response"].extend(contrast(side, sp, plus, minus, pred[sp]))
            tables["fields"].extend(field_summary(side, sp, control, plus, minus, refs[side]))
            tables["sources"].extend(sources(side, sp, p, m))
    summary = decision(tables["response"])
    guard()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for key, rows in tables.items():
        b.dump(out, key, rows)
    b.src.write_json(out, "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
